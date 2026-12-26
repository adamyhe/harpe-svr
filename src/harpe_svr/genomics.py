"""Genomic coordinate workflows: strand-aware FASTA, TSS BED, VCF variants, and composite promoter scanning."""

from __future__ import annotations

import bisect
import gzip
import os
import struct
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self, TextIO

import numpy as np

from harpe_svr.encoding import reverse_complement, tss_slice_bounds
from harpe_svr.model import BackendName, HarpeSVR

Strand = Literal["+", "-"]
IndelAnchor = Literal["window_5p", "tss"]


def _is_bgzf(path: Path) -> bool:
    """Return True if ``path`` starts with a valid BGZF (RFC 1952 FEXTRA ``BC``) block header."""
    try:
        with path.open("rb") as fh:
            hdr = fh.read(18)
    except OSError:
        return False
    if len(hdr) < 18 or hdr[:2] != b"\x1f\x8b":
        return False
    flg = hdr[3]
    if not (flg & 0x04):  # FEXTRA flag required for BGZF
        return False
    xlen = struct.unpack_from("<H", hdr, 10)[0]
    return xlen >= 6 and hdr[12:14] == b"BC" and struct.unpack_from("<H", hdr, 14)[0] == 2


def _open_text_auto(path: Path) -> TextIO:
    with path.open("rb") as probe:
        magic = probe.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def _normalize_models(
    models: Mapping[str, HarpeSVR] | Sequence[HarpeSVR],
) -> dict[str, HarpeSVR]:
    if isinstance(models, Mapping):
        model_map = dict(models)
    else:
        model_map = {}
        for m in models:
            if m.name in model_map:
                raise ValueError(
                    f"Duplicate model name {m.name!r} in models sequence; "
                    "pass a mapping {label: model} instead."
                )
            model_map[m.name] = m
    if not model_map:
        raise ValueError("At least one model must be provided.")
    for label, m in model_map.items():
        if m.tss_start is None or m.tss_end is None:
            raise ValueError(
                f"Model {label!r} does not define tss_start/tss_end coordinates."
            )
    return model_map


class GenomeFasta:
    """Random-access strand-aware DNA FASTA reader (uses ``pyfaidx`` when available, else pure Python)."""

    def __init__(self, source: str | Path | Mapping[str, str]) -> None:
        self._faidx = None
        self._seqs: dict[str, str] | None = None
        self._lengths: dict[str, int] = {}

        if isinstance(source, Mapping):
            self._seqs = {str(k): str(v).upper() for k, v in source.items()}
            self._lengths = {k: len(v) for k, v in self._seqs.items()}
            return

        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"FASTA file not found: {path}")

        with path.open("rb") as probe:
            is_gz = probe.read(2) == b"\x1f\x8b"

        if not is_gz or _is_bgzf(path):
            fai_path = Path(f"{path}.fai")
            can_use_faidx = fai_path.is_file() or os.access(path.parent, os.W_OK)
            if can_use_faidx:
                try:
                    import pyfaidx

                    self._faidx = pyfaidx.Fasta(
                        str(path),
                        as_raw=True,
                        sequence_always_upper=True,
                        rebuild=False,
                    )
                    self._lengths = {k: len(v) for k, v in self._faidx.items()}
                    return
                except Exception:  # noqa: BLE001
                    self._faidx = None

        # Pure-Python fallback (plain or gzipped FASTA)
        seqs: dict[str, str] = {}
        cur_name: str | None = None
        chunks: list[str] = []
        with _open_text_auto(path) as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if cur_name is not None:
                        seqs[cur_name] = "".join(chunks).upper()
                    header = line[1:].strip()
                    cur_name = header.split()[0] if header else "unnamed"
                    chunks = []
                else:
                    chunks.append(line)
            if cur_name is not None:
                seqs[cur_name] = "".join(chunks).upper()
        self._seqs = seqs
        self._lengths = {k: len(v) for k, v in seqs.items()}

    def close(self) -> None:
        if self._faidx is not None:
            self._faidx.close()
            self._faidx = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __contains__(self, chrom: object) -> bool:
        return isinstance(chrom, str) and chrom in self._lengths

    @property
    def chrom_lengths(self) -> dict[str, int]:
        return dict(self._lengths)

    def fetch(
        self,
        chrom: str,
        start: int,
        end: int,
        strand: Strand = "+",
        *,
        allow_oob: bool = False,
    ) -> str:
        """Fetch 0-based half-open ``[start, end)`` DNA sequence, reverse-complemented if ``strand='-'``."""
        if strand not in ("+", "-"):
            raise ValueError(f"strand must be '+' or '-', got {strand!r}.")
        if start > end:
            raise ValueError(f"start ({start}) must be <= end ({end}).")
        if chrom not in self._lengths:
            if allow_oob:
                return "N" * (end - start)
            raise KeyError(f"Chromosome {chrom!r} not found in FASTA.")

        chrom_len = self._lengths[chrom]
        if start == end:
            return ""
        if start < 0 or end > chrom_len:
            if not allow_oob:
                raise ValueError(
                    f"Interval {chrom}:{start}-{end} is out of bounds for length {chrom_len}."
                )
            clip_s = max(0, start)
            clip_e = min(chrom_len, end)
            if clip_s >= clip_e:
                return "N" * (end - start)
            left_pad = "N" * (clip_s - start)
            right_pad = "N" * (end - clip_e)
            if self._faidx is not None:
                mid = str(self._faidx[chrom][clip_s:clip_e]).upper()
            else:
                assert self._seqs is not None
                mid = self._seqs[chrom][clip_s:clip_e]
            seq = left_pad + mid + right_pad
            return reverse_complement(seq) if strand == "-" else seq

        if self._faidx is not None:
            seq = str(self._faidx[chrom][start:end]).upper()
        else:
            assert self._seqs is not None
            seq = self._seqs[chrom][start:end]

        return reverse_complement(seq) if strand == "-" else seq


def genomic_tss_window(
    tss: int, tss_start: int, tss_end: int, strand: Strand = "+"
) -> tuple[int, int]:
    """Convert a 0-based genomic ``+1`` TSS position and biological window to 0-based ``[start, end)``.

    On the ``"+"`` strand, downstream positions increase in genomic coordinate.
    On the ``"-"`` strand, downstream positions decrease in genomic coordinate, so
    fetching ``[start, end)`` and taking ``reverse_complement()`` places biological
    position ``+1`` at the exact TSS nucleotide.
    """
    if strand not in ("+", "-"):
        raise ValueError(f"strand must be '+' or '-', got {strand!r}.")
    rel_start, rel_stop = tss_slice_bounds(tss_start, tss_end, tss_offset=0)
    if strand == "+":
        return tss + rel_start, tss + rel_stop
    return tss - rel_stop + 1, tss - rel_start + 1


@dataclass(frozen=True)
class BedRecord:
    """Parsed BED interval representing an anchored transcription start site (TSS)."""

    chrom: str
    start: int
    end: int
    name: str
    score: str
    strand: Strand
    extra: tuple[str, ...] = ()

    @property
    def tss(self) -> int:
        """0-based genomic coordinate of the ``+1`` TSS nucleotide."""
        return self.start if self.strand == "+" else self.end - 1


def read_tss_bed(path: str | Path) -> list[BedRecord]:
    """Read a plain or gzipped BED3/BED4/BED6+ file of TSS annotations."""
    bed_path = Path(path)
    records: list[BedRecord] = []
    with _open_text_auto(bed_path) as fh:
        for idx, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line or line.startswith(("#", "track ", "browser ")):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                parts = line.split()
            if len(parts) < 3:
                raise ValueError(f"Invalid BED line {idx} in {bed_path}: {line!r}")
            chrom = parts[0]
            start = int(parts[1])
            end = int(parts[2])
            if end <= start:
                raise ValueError(f"BED line {idx} has end ({end}) <= start ({start}).")
            name = parts[3] if len(parts) >= 4 and parts[3] else f"{chrom}:{start}-{end}"
            score = parts[4] if len(parts) >= 5 else "."
            raw_strand = parts[5] if len(parts) >= 6 else "+"
            if raw_strand not in ("+", "-", "."):
                raise ValueError(f"Invalid strand {raw_strand!r} on BED line {idx}.")
            strand: Strand = "-" if raw_strand == "-" else "+"
            extra = tuple(parts[6:]) if len(parts) > 6 else ()
            records.append(
                BedRecord(
                    chrom=chrom,
                    start=start,
                    end=end,
                    name=name,
                    score=score,
                    strand=strand,
                    extra=extra,
                )
            )
    return records


def score_tss_bed(
    bed: str | Path | Sequence[BedRecord],
    fasta: str | Path | GenomeFasta | Mapping[str, str],
    models: Mapping[str, HarpeSVR] | Sequence[HarpeSVR],
    *,
    backend: BackendName = "auto",
    dtype: str | np.dtype | type = np.float64,
    allow_ambiguous: bool = True,
    round_digits: int | None = None,
) -> tuple[list[BedRecord], dict[str, np.ndarray]]:
    """Score TSS BED annotations across one or more core promoter models using a reference FASTA.

    Extracts each model's strand-aware biological window ``[tss_start, tss_end]`` around
    each BED record's ``+1`` TSS (``start`` on ``'+'`` strand, ``end - 1`` on ``'-'`` strand;
    both equal ``start`` for 1-bp TSS BED entries).
    """
    records = read_tss_bed(bed) if isinstance(bed, (str, Path)) else list(bed)
    model_map = _normalize_models(models)

    own_fa = not isinstance(fasta, GenomeFasta)
    fa = fasta if isinstance(fasta, GenomeFasta) else GenomeFasta(fasta)
    try:
        results: dict[str, np.ndarray] = {}
        for label, model in model_map.items():
            assert model.tss_start is not None and model.tss_end is not None
            windows = []
            for rec in records:
                w_start, w_end = genomic_tss_window(
                    rec.tss, model.tss_start, model.tss_end, rec.strand
                )
                windows.append(
                    fa.fetch(
                        rec.chrom, w_start, w_end, rec.strand, allow_oob=allow_ambiguous
                    )
                )
            results[label] = model.predict(
                windows,
                backend=backend,
                dtype=dtype,
                allow_ambiguous=allow_ambiguous,
                round_digits=round_digits,
            )
        return records, results
    finally:
        if own_fa:
            fa.close()


@dataclass(frozen=True)
class VcfVariantResult:
    """Scored variant overlapping an anchored core promoter element."""

    chrom: str
    pos: int  # 1-based VCF position
    var_id: str
    ref: str
    alt: str
    tss_name: str
    tss_pos: int  # 0-based genomic TSS coordinate
    strand: Strand
    rel_pos: int  # 1-based biological position relative to +1 TSS (no position 0)
    wt_seq: str
    alt_seq: str
    wt_score: float
    alt_score: float
    delta_score: float


def _genomic_to_tss_rel(genomic_pos: int, tss: int, strand: Strand) -> int:
    """Convert a 0-based genomic position to a 1-based biological TSS coordinate (no 0)."""
    offset = (genomic_pos - tss) if strand == "+" else (tss - genomic_pos)
    return offset + 1 if offset >= 0 else offset


def _mutate_window_seq(
    fa: GenomeFasta,
    chrom: str,
    w_start: int,
    w_end: int,
    var_start: int,
    var_end: int,
    ref: str,
    alt: str,
    rec: BedRecord,
    seq_len: int,
    *,
    allow_ambiguous: bool,
    indel_anchor: IndelAnchor,
) -> tuple[str, str]:
    """Build strand-oriented ``(wt_seq, alt_seq)`` of exact length ``seq_len`` for an overlapping variant."""
    wt_plus = fa.fetch(chrom, w_start, w_end, "+", allow_oob=allow_ambiguous)
    if len(ref) == len(alt):
        ov_s = max(w_start, var_start)
        ov_e = min(w_end, var_end)
        alt_plus = (
            wt_plus[: ov_s - w_start]
            + alt[ov_s - var_start : ov_e - var_start]
            + wt_plus[ov_e - w_start :]
        )
    else:
        delta = len(alt) - len(ref)
        pad = abs(delta) + seq_len
        buf_s = min(w_start, var_start) - pad
        buf_e = max(w_end, var_end) + pad
        buf_seq = fa.fetch(chrom, buf_s, buf_e, "+", allow_oob=allow_ambiguous)
        mut_buf = buf_seq[: var_start - buf_s] + alt + buf_seq[var_end - buf_s :]

        if indel_anchor == "window_5p":
            if rec.strand == "+":
                s_idx = w_start - buf_s
                alt_plus = mut_buf[s_idx : s_idx + seq_len]
            else:
                # 5' end on '-' strand is w_end
                end_shift = delta if var_end <= w_end else max(0, (var_start + len(alt)) - w_end)
                e_idx = (w_end - buf_s) + end_shift
                alt_plus = mut_buf[e_idx - seq_len : e_idx]
        elif indel_anchor == "tss":
            # Anchor fixed +1 TSS coordinate: positions downstream of the variant shift by delta
            shift = delta if rec.tss >= var_end else 0
            s_idx = (w_start - buf_s) + shift
            alt_plus = mut_buf[s_idx : s_idx + seq_len]
        else:
            raise ValueError(
                f"indel_anchor must be 'window_5p' or 'tss', got {indel_anchor!r}."
            )

    wt_seq = reverse_complement(wt_plus) if rec.strand == "-" else wt_plus
    alt_seq = reverse_complement(alt_plus) if rec.strand == "-" else alt_plus
    return wt_seq, alt_seq


def score_vcf(
    vcf: str | Path,
    bed: str | Path | Sequence[BedRecord],
    fasta: str | Path | GenomeFasta | Mapping[str, str],
    model: HarpeSVR | Mapping[str, HarpeSVR] | Sequence[HarpeSVR],
    *,
    backend: BackendName = "auto",
    dtype: str | np.dtype | type = np.float64,
    explain: bool = False,
    explain_mode: Literal["importance", "hypothetical", "both"] = "importance",
    space: Literal["output", "linear"] = "output",
    allow_ambiguous: bool = True,
    round_digits: int | None = None,
    check_ref: bool = True,
    indel_anchor: IndelAnchor = "window_5p",
) -> (
    tuple[list[VcfVariantResult], np.ndarray | tuple[np.ndarray, np.ndarray] | None]
    | dict[str, tuple[list[VcfVariantResult], np.ndarray | tuple[np.ndarray, np.ndarray] | None]]
):
    """Score (and optionally attribute) VCF variants overlapping TSS-anchored promoter elements.

    Supports SNVs, MNVs, and indels (including boundary-overlapping indels) on both ``+``
    and ``-`` strands. Pass a single :class:`HarpeSVR` to receive ``(results, attr)``, or a
    mapping/sequence of models to scan the VCF once and receive ``{label: (results, attr)}``.

    Parameters
    ----------
    indel_anchor : {"window_5p", "tss"}
        How indel-shifted element windows are re-framed to ``seq_length``:
        - ``"window_5p"`` (default): anchors the 5' start of the oriented element window and
          pads/truncates at the 3' end.
        - ``"tss"``: anchors strictly to the ``+1`` TSS coordinate (for upstream elements like
          TATA, pads/truncates on the 5' upstream side; for downstream elements like DPR,
          pads/truncates on the 3' downstream side).
    """
    if indel_anchor not in ("window_5p", "tss"):
        raise ValueError(f"indel_anchor must be 'window_5p' or 'tss', got {indel_anchor!r}.")

    single_mode = isinstance(model, HarpeSVR)
    if single_mode:
        if model.tss_start is None or model.tss_end is None:
            raise ValueError(
                f"Model {model.name!r} does not define tss_start/tss_end coordinates required for score_vcf."
            )
        model_map = {model.name: model}
    else:
        model_map = _normalize_models(model)

    records = read_tss_bed(bed) if isinstance(bed, (str, Path)) else list(bed)

    # Build per-model, per-chromosome interval indices sorted by window start
    per_model_intervals: dict[str, dict[str, list[tuple[int, int, BedRecord]]]] = {}
    per_model_starts: dict[str, dict[str, list[int]]] = {}
    all_chroms: set[str] = set()
    for label, m in model_map.items():
        assert m.tss_start is not None and m.tss_end is not None
        chrom_ivs: dict[str, list[tuple[int, int, BedRecord]]] = {}
        for rec in records:
            w_start, w_end = genomic_tss_window(rec.tss, m.tss_start, m.tss_end, rec.strand)
            chrom_ivs.setdefault(rec.chrom, []).append((w_start, w_end, rec))
            all_chroms.add(rec.chrom)
        chrom_st: dict[str, list[int]] = {}
        for chrom, ivs in chrom_ivs.items():
            ivs.sort(key=lambda x: x[0])
            chrom_st[chrom] = [x[0] for x in ivs]
        per_model_intervals[label] = chrom_ivs
        per_model_starts[label] = chrom_st

    own_fa = not isinstance(fasta, GenomeFasta)
    fa = fasta if isinstance(fasta, GenomeFasta) else GenomeFasta(fasta)

    pending_by_model: dict[
        str, list[tuple[str, int, str, str, str, BedRecord, int, str, str]]
    ] = {label: [] for label in model_map}

    try:
        vcf_path = Path(vcf)
        with _open_text_auto(vcf_path) as fh:
            for line_no, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) < 5:
                    raise ValueError(f"Invalid VCF line {line_no} in {vcf_path}: {line!r}")
                chrom = parts[0]
                if chrom not in all_chroms:
                    continue
                pos_1based = int(parts[1])
                if pos_1based < 1:
                    raise ValueError(
                        f"Invalid VCF 1-based position {pos_1based} on line {line_no} in {vcf_path}."
                    )
                var_id = parts[2]
                ref = parts[3].upper()
                alts = [a.upper() for a in parts[4].split(",")]
                var_start = pos_1based - 1
                var_end = var_start + len(ref)

                # Collect overlapping element windows across all requested models
                hits_by_model: dict[str, list[tuple[int, int, BedRecord]]] = {}
                for label, m in model_map.items():
                    ivs = per_model_intervals[label].get(chrom)
                    if not ivs:
                        continue
                    starts = per_model_starts[label][chrom]
                    seq_len = m.seq_length
                    lo = bisect.bisect_right(starts, var_start - seq_len)
                    hi = bisect.bisect_left(starts, var_end)
                    if lo < hi:
                        matched = [
                            (ws, we, rec)
                            for ws, we, rec in ivs[lo:hi]
                            if we > var_start and ws < var_end
                        ]
                        if matched:
                            hits_by_model[label] = matched

                if not hits_by_model:
                    continue

                if check_ref:
                    genome_ref = fa.fetch(chrom, var_start, var_end, "+", allow_oob=True)
                    if genome_ref != ref:
                        raise ValueError(
                            f"VCF REF mismatch at {chrom}:{pos_1based}: "
                            f"VCF has {ref!r}, FASTA has {genome_ref!r}."
                        )

                for alt in alts:
                    if not alt or alt == "." or alt == "*" or alt.startswith("<"):
                        continue
                    for label, matched_ivs in hits_by_model.items():
                        seq_len = model_map[label].seq_length
                        pend = pending_by_model[label]
                        for w_start, w_end, rec in matched_ivs:
                            wt_seq, alt_seq = _mutate_window_seq(
                                fa,
                                chrom,
                                w_start,
                                w_end,
                                var_start,
                                var_end,
                                ref,
                                alt,
                                rec,
                                seq_len,
                                allow_ambiguous=allow_ambiguous,
                                indel_anchor=indel_anchor,
                            )
                            anchor_pos = var_start if rec.strand == "+" else var_end - 1
                            rel_pos = _genomic_to_tss_rel(anchor_pos, rec.tss, rec.strand)
                            pend.append(
                                (
                                    chrom,
                                    pos_1based,
                                    var_id,
                                    ref,
                                    alt,
                                    rec,
                                    rel_pos,
                                    wt_seq,
                                    alt_seq,
                                )
                            )
    finally:
        if own_fa:
            fa.close()

    out_dtype = np.dtype(dtype)
    all_outputs: dict[
        str, tuple[list[VcfVariantResult], np.ndarray | tuple[np.ndarray, np.ndarray] | None]
    ] = {}
    for label, m in model_map.items():
        pending = pending_by_model[label]
        if not pending:
            empty_attr: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None
            if explain:
                empty = np.empty((0, 4, m.seq_length), dtype=out_dtype)
                empty_attr = (empty, empty.copy()) if explain_mode == "both" else empty
            all_outputs[label] = ([], empty_attr)
            continue

        wt_seqs = [p[7] for p in pending]
        alt_seqs = [p[8] for p in pending]
        scored = m.score_variants(
            wt_seqs,
            alt_seqs,
            backend=backend,
            dtype=dtype,
            allow_ambiguous=allow_ambiguous,
            round_digits=round_digits,
        )

        attr_out: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None
        if explain:
            attr_out = m.explain_variants(
                wt_seqs,
                alt_seqs,
                mode=explain_mode,
                backend=backend,
                space=space,
                dtype=dtype,
                allow_ambiguous=allow_ambiguous,
            )

        out_records = [
            VcfVariantResult(
                chrom=p[0],
                pos=p[1],
                var_id=p[2],
                ref=p[3],
                alt=p[4],
                tss_name=p[5].name,
                tss_pos=p[5].tss,
                strand=p[5].strand,
                rel_pos=p[6],
                wt_seq=p[7],
                alt_seq=p[8],
                wt_score=float(wt_s),
                alt_score=float(alt_s),
                delta_score=float(d_s),
            )
            for p, wt_s, alt_s, d_s in zip(pending, scored["wt"], scored["alt"], scored["delta"])
        ]
        all_outputs[label] = (out_records, attr_out)

    if single_mode:
        return next(iter(all_outputs.values()))
    return all_outputs


def _sliding_max_1d(arr: np.ndarray, radius: int) -> np.ndarray:
    """NaN-safe sliding maximum over ``[i - radius, i + radius]`` (returns ``NaN`` if all ``NaN``)."""
    if radius <= 0 or arr.size == 0:
        return arr
    n = arr.shape[0]
    out = arr.copy()
    for shift in range(1, radius + 1):
        if shift < n:
            out[shift:] = np.fmax(out[shift:], arr[:-shift])
            out[:-shift] = np.fmax(out[:-shift], arr[shift:])
    return out


def _validate_promoter_scan_params(
    model_map: dict[str, HarpeSVR],
    weights: Mapping[str, float] | None,
    flexibility: Mapping[str, int] | None,
) -> tuple[dict[str, float], dict[str, int]]:
    valid_labels = set(model_map.keys())
    if weights is not None:
        unknown_w = set(weights.keys()) - valid_labels
        if unknown_w:
            raise ValueError(
                f"Unknown model label(s) in weights: {sorted(unknown_w)}; "
                f"expected subset of {sorted(valid_labels)}."
            )
    if flexibility is not None:
        unknown_f = set(flexibility.keys()) - valid_labels
        if unknown_f:
            raise ValueError(
                f"Unknown model label(s) in flexibility: {sorted(unknown_f)}; "
                f"expected subset of {sorted(valid_labels)}."
            )
    weight_map = {
        label: float(weights[label]) if (weights and label in weights) else 1.0
        for label in model_map
    }
    flex_map: dict[str, int] = {}
    for label in model_map:
        f_val = int(flexibility[label]) if (flexibility and label in flexibility) else 0
        if f_val < 0:
            raise ValueError(f"flexibility for {label!r} must be >= 0, got {f_val}.")
        flex_map[label] = f_val
    return weight_map, flex_map


def iter_scan_promoters(
    sequence: str,
    models: Mapping[str, HarpeSVR] | Sequence[HarpeSVR],
    *,
    weights: Mapping[str, float] | None = None,
    flexibility: Mapping[str, int] | None = None,
    stride: int = 1,
    strand: Literal["+", "-", "both"] = "+",
    backend: BackendName = "auto",
    dtype: str | np.dtype | type = np.float32,
    chunk_size: int = 500_000,
) -> Iterator[tuple[Strand, np.ndarray, np.ndarray, dict[str, np.ndarray]]]:
    """Stream composite multi-element promoter scans in bounded-memory chunks.

    Yields ``(strand_label, tss_positions, composite_scores, elements_dict)`` for chunks of
    up to ``chunk_size`` candidate ``+1`` TSS positions so whole-chromosome scans remain
    bounded in host RAM even across multiple models and strands.
    """
    if strand not in ("+", "-", "both"):
        raise ValueError(f"strand must be '+', '-', or 'both', got {strand!r}.")
    if stride <= 0:
        raise ValueError("stride must be a positive integer.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    model_map = _normalize_models(models)
    weight_map, flex_map = _validate_promoter_scan_params(model_map, weights, flexibility)

    n = len(sequence)
    out_dtype = np.dtype(dtype)
    rel_bounds = {
        label: tss_slice_bounds(m.tss_start, m.tss_end, 0)  # type: ignore[arg-type]
        for label, m in model_map.items()
    }
    strands: tuple[Strand, ...] = ("+", "-") if strand == "both" else (strand,)

    for st in strands:
        if st == "+":
            tss_min = max(0, max(-rel_start for rel_start, _ in rel_bounds.values()))
            tss_max = min(n - 1, min(n - rel_stop for _, rel_stop in rel_bounds.values()))
        else:
            tss_min = max(0, max(rel_stop - 1 for _, rel_stop in rel_bounds.values()))
            tss_max = min(n - 1, min(n + rel_start - 1 for rel_start, _ in rel_bounds.values()))

        if tss_min > tss_max:
            continue

        total_tss = (tss_max - tss_min) // stride + 1
        for c_start in range(0, total_tss, chunk_size):
            c_end = min(c_start + chunk_size, total_tss)
            t0 = tss_min + c_start * stride
            t1 = tss_min + (c_end - 1) * stride
            tss_pos = np.arange(t0, t1 + 1, stride, dtype=np.int64)

            elements: dict[str, np.ndarray] = {}
            composite = np.zeros(tss_pos.shape[0], dtype=np.float64)
            for label, m in model_map.items():
                rel_start, rel_stop = rel_bounds[label]
                f_val = flex_map[label]
                idx_min = (t0 + rel_start) if st == "+" else (t0 - rel_stop + 1)
                idx_max = (t1 + rel_start) if st == "+" else (t1 - rel_stop + 1)
                w_lo = max(0, idx_min - f_val)
                w_hi = min(n - m.seq_length, idx_max + f_val)
                sub_seq = sequence[w_lo : w_hi + m.seq_length]
                _, sub_scores = m.scan(  # type: ignore[misc]
                    sub_seq,
                    stride=1,
                    strand=st,
                    backend=backend,
                    dtype=out_dtype,
                    chunk_size=chunk_size,
                )
                if f_val > 0:
                    sub_scores = _sliding_max_1d(sub_scores, f_val)
                local_idx = ((tss_pos + rel_start) if st == "+" else (tss_pos - rel_stop + 1)) - w_lo
                aligned = sub_scores[local_idx].astype(out_dtype, copy=False)
                elements[label] = aligned
                composite += weight_map[label] * aligned.astype(np.float64)

            yield st, tss_pos, composite.astype(out_dtype, copy=False), elements


def scan_promoters(
    sequence: str,
    models: Mapping[str, HarpeSVR] | Sequence[HarpeSVR],
    *,
    weights: Mapping[str, float] | None = None,
    flexibility: Mapping[str, int] | None = None,
    stride: int = 1,
    strand: Literal["+", "-", "both"] = "+",
    backend: BackendName = "auto",
    dtype: str | np.dtype | type = np.float32,
    chunk_size: int = 500_000,
) -> dict[str, object]:
    """Scan a DNA sequence for composite core promoters aligned across multiple TSS-anchored models.

    Each model scans ``sequence`` in bounded-memory chunks (leveraging LUT / GPU / Numba),
    and element scores are aligned by each model's biological ``[tss_start, tss_end]``
    offset to every valid candidate ``+1`` TSS position. Optional ``flexibility`` allows
    element-specific spacing jitter (e.g. ``{"tata": 2}`` takes the maximum TATA score
    within ``±2 bp`` of the canonical ``-32..-21`` spacing).

    For whole-chromosome scanning with bounded host RAM, use :func:`iter_scan_promoters`.

    Returns
    -------
    dict
        For ``strand="+"`` or ``"-"``: ``{"tss_positions": int64[M], "composite": float[M],
        "elements": {label: float[M]}}``.
        For ``strand="both"``: ``{"+": {...}, "-": {...}}``.
    """
    if strand not in ("+", "-", "both"):
        raise ValueError(f"strand must be '+', '-', or 'both', got {strand!r}.")
    if stride <= 0:
        raise ValueError("stride must be a positive integer.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    model_map = _normalize_models(models)
    _validate_promoter_scan_params(model_map, weights, flexibility)
    out_dtype = np.dtype(dtype)
    strands: tuple[Strand, ...] = ("+", "-") if strand == "both" else (strand,)

    pos_parts: dict[Strand, list[np.ndarray]] = {st: [] for st in strands}
    comp_parts: dict[Strand, list[np.ndarray]] = {st: [] for st in strands}
    elem_parts: dict[Strand, dict[str, list[np.ndarray]]] = {
        st: {label: [] for label in model_map} for st in strands
    }

    for st, tss_pos, comp, elems in iter_scan_promoters(
        sequence,
        model_map,
        weights=weights,
        flexibility=flexibility,
        stride=stride,
        strand=strand,
        backend=backend,
        dtype=out_dtype,
        chunk_size=chunk_size,
    ):
        pos_parts[st].append(tss_pos)
        comp_parts[st].append(comp)
        for label in model_map:
            elem_parts[st][label].append(elems[label])

    def _finalize(st: Strand) -> dict[str, object]:
        if not pos_parts[st]:
            empty_pos = np.empty((0,), dtype=np.int64)
            empty_sc = np.empty((0,), dtype=out_dtype)
            return {
                "tss_positions": empty_pos,
                "composite": empty_sc,
                "elements": {label: empty_sc.copy() for label in model_map},
            }
        if len(pos_parts[st]) == 1:
            return {
                "tss_positions": pos_parts[st][0],
                "composite": comp_parts[st][0],
                "elements": {label: elem_parts[st][label][0] for label in model_map},
            }
        return {
            "tss_positions": np.concatenate(pos_parts[st]),
            "composite": np.concatenate(comp_parts[st]),
            "elements": {label: np.concatenate(elem_parts[st][label]) for label in model_map},
        }

    if strand == "both":
        return {"+": _finalize("+"), "-": _finalize("-")}
    return _finalize(strand)
