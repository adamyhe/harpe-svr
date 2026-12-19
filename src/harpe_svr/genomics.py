"""Genomic coordinate workflows: strand-aware FASTA, TSS BED, VCF variants, and composite promoter scanning."""

from __future__ import annotations

import bisect
import gzip
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self, TextIO

import numpy as np

from harpe_svr.encoding import reverse_complement, tss_slice_bounds
from harpe_svr.model import BackendName, HarpeSVR

Strand = Literal["+", "-"]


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

        if not is_gz:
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


def score_vcf(
    vcf: str | Path,
    bed: str | Path | Sequence[BedRecord],
    fasta: str | Path | GenomeFasta | Mapping[str, str],
    model: HarpeSVR,
    *,
    backend: BackendName = "auto",
    dtype: str | np.dtype | type = np.float64,
    explain: bool = False,
    explain_mode: Literal["importance", "hypothetical", "both"] = "importance",
    space: Literal["output", "linear"] = "output",
    allow_ambiguous: bool = True,
    round_digits: int | None = None,
    check_ref: bool = True,
) -> tuple[list[VcfVariantResult], np.ndarray | tuple[np.ndarray, np.ndarray] | None]:
    """Score (and optionally attribute) VCF variants overlapping TSS-anchored promoter elements.

    Supports SNVs, MNVs, and indels (anchored to the ``+1`` TSS) on both ``+`` and ``-``
    strands. Variants not overlapping any TSS element window are skipped.
    """
    if model.tss_start is None or model.tss_end is None:
        raise ValueError(
            f"Model {model.name!r} does not define tss_start/tss_end coordinates required for score_vcf."
        )
    records = read_tss_bed(bed) if isinstance(bed, (str, Path)) else list(bed)
    seq_len = model.seq_length

    # Build per-chromosome interval index sorted by window start
    chrom_intervals: dict[str, list[tuple[int, int, BedRecord]]] = {}
    for rec in records:
        w_start, w_end = genomic_tss_window(
            rec.tss, model.tss_start, model.tss_end, rec.strand
        )
        chrom_intervals.setdefault(rec.chrom, []).append((w_start, w_end, rec))
    chrom_starts: dict[str, list[int]] = {}
    for chrom, ivs in chrom_intervals.items():
        ivs.sort(key=lambda x: x[0])
        chrom_starts[chrom] = [x[0] for x in ivs]

    own_fa = not isinstance(fasta, GenomeFasta)
    fa = fasta if isinstance(fasta, GenomeFasta) else GenomeFasta(fasta)

    pending: list[tuple[str, int, str, str, str, BedRecord, int, str, str]] = []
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
                if chrom not in chrom_intervals:
                    continue
                pos_1based = int(parts[1])
                var_id = parts[2]
                ref = parts[3].upper()
                alts = [a.upper() for a in parts[4].split(",")]
                var_start = pos_1based - 1
                var_end = var_start + len(ref)

                ivs = chrom_intervals[chrom]
                starts = chrom_starts[chrom]
                # All element windows have identical width == seq_len, so only windows with
                # w_start in (var_start - seq_len, var_end) can overlap [var_start, var_end).
                lo = bisect.bisect_right(starts, var_start - seq_len)
                hi = bisect.bisect_left(starts, var_end)
                if lo >= hi:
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
                    for w_start, w_end, rec in ivs[lo:hi]:
                        if w_end <= var_start or w_start >= var_end:
                            continue
                        if len(ref) == len(alt):
                            wt_plus = fa.fetch(chrom, w_start, w_end, "+", allow_oob=allow_ambiguous)
                            ov_s = max(w_start, var_start)
                            ov_e = min(w_end, var_end)
                            alt_plus = (
                                wt_plus[: ov_s - w_start]
                                + alt[ov_s - var_start : ov_e - var_start]
                                + wt_plus[ov_e - w_start :]
                            )
                        else:
                            # Indel strictly within the element window; pad downstream side for deletions
                            if var_start < w_start or var_end > w_end:
                                continue
                            wt_plus = fa.fetch(chrom, w_start, w_end, "+", allow_oob=allow_ambiguous)
                            pad = max(0, len(ref) - len(alt))
                            if rec.strand == "+":
                                ext = fa.fetch(
                                    chrom, w_start, w_end + pad, "+", allow_oob=allow_ambiguous
                                )
                                rel_s = var_start - w_start
                                rel_e = var_end - w_start
                                alt_plus = (ext[:rel_s] + alt + ext[rel_e:])[:seq_len]
                            else:
                                ext = fa.fetch(
                                    chrom, w_start - pad, w_end, "+", allow_oob=allow_ambiguous
                                )
                                rel_s = var_start - (w_start - pad)
                                rel_e = var_end - (w_start - pad)
                                alt_plus = (ext[:rel_s] + alt + ext[rel_e:])[-seq_len:]

                        wt_seq = reverse_complement(wt_plus) if rec.strand == "-" else wt_plus
                        alt_seq = reverse_complement(alt_plus) if rec.strand == "-" else alt_plus
                        anchor_pos = var_start if rec.strand == "+" else var_end - 1
                        rel_pos = _genomic_to_tss_rel(anchor_pos, rec.tss, rec.strand)
                        pending.append(
                            (chrom, pos_1based, var_id, ref, alt, rec, rel_pos, wt_seq, alt_seq)
                        )
    finally:
        if own_fa:
            fa.close()

    if not pending:
        out_dtype = np.dtype(dtype)
        empty_attr: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None
        if explain:
            empty = np.empty((0, 4, seq_len), dtype=out_dtype)
            empty_attr = (empty, empty.copy()) if explain_mode == "both" else empty
        return [], empty_attr

    wt_seqs = [p[7] for p in pending]
    alt_seqs = [p[8] for p in pending]
    scored = model.score_variants(
        wt_seqs,
        alt_seqs,
        backend=backend,
        dtype=dtype,
        allow_ambiguous=allow_ambiguous,
        round_digits=round_digits,
    )

    attr_out: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None
    if explain:
        attr_out = model.explain_variants(
            wt_seqs,
            alt_seqs,
            mode=explain_mode,
            backend=backend,
            space=space,
            dtype=dtype,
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
    return out_records, attr_out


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

    Each model scans ``sequence`` once at ``stride=1`` (leveraging LUT / GPU / Numba),
    and element scores are aligned by each model's biological ``[tss_start, tss_end]``
    offset to every valid candidate ``+1`` TSS position. Optional ``flexibility`` allows
    element-specific spacing jitter (e.g. ``{"tata": 2}`` takes the maximum TATA score
    within ``±2 bp`` of the canonical ``-32..-21`` spacing).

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

    model_map = _normalize_models(models)
    weight_map: dict[str, float] = {}
    for label in model_map:
        weight_map[label] = float(weights[label]) if (weights and label in weights) else 1.0
    flex_map: dict[str, int] = {}
    for label in model_map:
        f_val = int(flexibility[label]) if (flexibility and label in flexibility) else 0
        if f_val < 0:
            raise ValueError(f"flexibility for {label!r} must be >= 0, got {f_val}.")
        flex_map[label] = f_val

    n = len(sequence)
    out_dtype = np.dtype(dtype)
    rel_bounds = {
        label: tss_slice_bounds(m.tss_start, m.tss_end, 0)  # type: ignore[arg-type]
        for label, m in model_map.items()
    }

    # Scan each element model once across the requested strand(s)
    scanned: dict[str, dict[str, np.ndarray]] = {}
    for label, model in model_map.items():
        res = model.scan(
            sequence,
            stride=1,
            strand=strand,
            backend=backend,
            dtype=out_dtype,
            chunk_size=chunk_size,
        )
        if strand == "both":
            assert isinstance(res, dict)
            scanned[label] = {"+": res["+"][1], "-": res["-"][1]}
        else:
            assert isinstance(res, tuple)
            scanned[label] = {strand: res[1]}

    def _assemble_strand(st: Strand) -> dict[str, object]:
        if st == "+":
            tss_min = max(0, max(-rel_start for rel_start, _ in rel_bounds.values()))
            tss_max = min(n - 1, min(n - rel_stop for _, rel_stop in rel_bounds.values()))
        else:
            tss_min = max(0, max(rel_stop - 1 for _, rel_stop in rel_bounds.values()))
            tss_max = min(n - 1, min(n + rel_start - 1 for rel_start, _ in rel_bounds.values()))

        if tss_min > tss_max:
            empty_pos = np.empty((0,), dtype=np.int64)
            empty_sc = np.empty((0,), dtype=out_dtype)
            return {
                "tss_positions": empty_pos,
                "composite": empty_sc,
                "elements": {label: empty_sc.copy() for label in model_map},
            }

        tss_pos = np.arange(tss_min, tss_max + 1, stride, dtype=np.int64)
        elements: dict[str, np.ndarray] = {}
        composite = np.zeros(tss_pos.shape[0], dtype=np.float64)
        for label in model_map:
            rel_start, rel_stop = rel_bounds[label]
            raw_scores = scanned[label][st]
            if flex_map[label] > 0:
                raw_scores = _sliding_max_1d(raw_scores, flex_map[label])
            idx = (tss_pos + rel_start) if st == "+" else (tss_pos - rel_stop + 1)
            aligned = raw_scores[idx].astype(out_dtype, copy=False)
            elements[label] = aligned
            composite += weight_map[label] * aligned.astype(np.float64)

        return {
            "tss_positions": tss_pos,
            "composite": composite.astype(out_dtype, copy=False),
            "elements": elements,
        }

    if strand == "both":
        return {"+": _assemble_strand("+"), "-": _assemble_strand("-")}
    return _assemble_strand(strand)
