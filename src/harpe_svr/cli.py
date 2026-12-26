"""Command-line interface for harpe-svr."""

from __future__ import annotations

import csv
import gzip
import heapq
import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TextIO

import click
import numpy as np

from harpe_svr.backends import cupy_available
from harpe_svr.encoding import encode_uint8
from harpe_svr.genomics import iter_scan_promoters, score_tss_bed, score_vcf
from harpe_svr.hub import default_cache_dir, download_all, ensure_model, load_model
from harpe_svr.io import from_r_e1071, from_sklearn_joblib, save_model
from harpe_svr.model import HarpeSVR, score_promoters
from harpe_svr.plot import save_ism, save_logo
from harpe_svr.registry import list_models
from harpe_svr.training import cuml_available, grid_search_svr, train_svr


def _open_text(path: Path) -> TextIO:
    """Open a plain or gzip-compressed text file for reading (auto-detected by magic bytes)."""
    with path.open("rb") as probe:
        magic = probe.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def _open_input(source: str) -> tuple[TextIO, bool]:
    """Open a path (plain or ``.gz``) or ``'-'`` (stdin); returns ``(fh, should_close)``."""
    if source == "-":
        return sys.stdin, False
    path = Path(source)
    if not path.is_file():
        raise click.ClickException(f"Input file not found: {source}")
    return _open_text(path), True


def _open_output(output_path: Path | None) -> tuple[TextIO, bool]:
    """Open an output path (plain or ``.gz``) or stdout; returns ``(fh, should_close)``."""
    if output_path is None or str(output_path) == "-":
        return sys.stdout, False
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".gz":
        return gzip.open(output_path, "wt", encoding="utf-8", newline=""), True
    return output_path.open("w", encoding="utf-8", newline=""), True


def _is_fasta(path: Path) -> bool:
    """Return True if the first non-empty line starts with ``>``."""
    with _open_text(path) as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                return stripped.startswith(">")
    return False


def _iter_fasta_fh(fh: TextIO, *, first_line: str | None = None) -> Iterator[tuple[str, str]]:
    """Stream ``(seq_id, seq)`` records from an open FASTA text handle."""
    name: str | None = None
    chunks: list[str] = []

    def _lines() -> Iterator[str]:
        if first_line is not None:
            yield first_line
        yield from fh

    for raw_line in _lines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                yield name, "".join(chunks)
            header = line[1:].strip()
            name = header.split()[0] if header else "unnamed"
            chunks = []
        else:
            if name is None:
                raise click.ClickException("Invalid FASTA input: sequence data precedes '>' header.")
            chunks.append(line)
    if name is not None:
        yield name, "".join(chunks)


def _iter_fasta(path: Path) -> Iterator[tuple[str, str]]:
    """Stream ``(seq_id, seq)`` records from a plain or gzipped FASTA one record at a time."""
    with _open_text(path) as fh:
        yield from _iter_fasta_fh(fh)


def _read_fasta(path: Path) -> list[tuple[str, str]]:
    return list(_iter_fasta(path))


def _read_table(
    path: Path, seq_col: str, has_header: bool
) -> tuple[list[str], list[list[str]], int]:
    """Read a TSV, single-column sequence file, or FASTA (plain or ``.gz``)."""
    if _is_fasta(path):
        records = _read_fasta(path)
        return ["seq_id", "sequence"], [[name, seq] for name, seq in records], 1
    with _open_text(path) as fh:
        reader = csv.reader(fh, delimiter="\t")
        rows = [r for r in reader if r and any(cell.strip() for cell in r)]
    if not rows:
        return ([seq_col] if has_header else ["sequence"]), [], 0
    if has_header:
        header = rows[0]
        data_rows = rows[1:]
        if seq_col not in header:
            raise click.ClickException(
                f"Column {seq_col!r} not found in {path}. Available columns: {header}"
            )
        col_idx = header.index(seq_col)
    else:
        header = ["sequence"] + [f"col{i}" for i in range(1, len(rows[0]))]
        data_rows = rows
        col_idx = 0
    return header, data_rows, col_idx


def _extract_seq_ids(header: list[str], rows: list[list[str]], col_idx: int) -> tuple[list[str], bool]:
    """Return ``(seq_ids, has_explicit_ids)`` from table header/rows."""
    for candidate in ("seq_id", "id", "name"):
        if candidate in header and header.index(candidate) != col_idx:
            id_idx = header.index(candidate)
            return [row[id_idx].strip() if id_idx < len(row) else str(i) for i, row in enumerate(rows)], True
    return [str(i) for i in range(len(rows))], False


def _extract_col(rows: list[list[str]], col_idx: int, col_name: str, *, upper: bool = False) -> list[str]:
    vals: list[str] = []
    for row_num, row in enumerate(rows, start=1):
        if col_idx >= len(row):
            raise click.ClickException(
                f"Row {row_num} has only {len(row)} column(s); expected column {col_name!r} at index {col_idx}."
            )
        val = row[col_idx].strip()
        vals.append(val.upper() if upper else val)
    return vals


def _load_model_map(model_refs: tuple[str, ...], cache_dir: Path | None) -> dict[str, HarpeSVR]:
    models: dict[str, HarpeSVR] = {}
    for ref in model_refs:
        if ref in models:
            raise click.ClickException(f"Duplicate -m/--model argument: {ref!r}.")
        models[ref] = load_model(ref, cache_dir=cache_dir)
    return models


def _stream_table_chunks(
    source: str,
    seq_col: str,
    has_header: bool,
    chunk_size: int,
) -> tuple[list[str], int, Iterator[list[list[str]]], TextIO, bool]:
    """Open input (file, ``.gz``, or ``'-'``) and prepare streaming row chunks."""
    if chunk_size <= 0:
        raise click.ClickException("chunk-size must be a positive integer.")
    fh, should_close = _open_input(source)
    first_line: str | None = None
    for raw in fh:
        if raw.strip():
            first_line = raw
            break

    if first_line is None:
        header = [seq_col] if has_header else ["sequence"]
        return header, 0, iter(()), fh, should_close

    if first_line.lstrip().startswith(">"):
        def _fasta_chunks() -> Iterator[list[list[str]]]:
            buf: list[list[str]] = []
            for name, seq in _iter_fasta_fh(fh, first_line=first_line):
                buf.append([name, seq])
                if len(buf) >= chunk_size:
                    yield buf
                    buf = []
            if buf:
                yield buf

        return ["seq_id", "sequence"], 1, _fasta_chunks(), fh, should_close

    first_row = next(csv.reader([first_line], delimiter="\t"))
    if has_header:
        header = first_row
        if seq_col not in header:
            if should_close:
                fh.close()
            raise click.ClickException(
                f"Column {seq_col!r} not found in {source}. Available columns: {header}"
            )
        col_idx = header.index(seq_col)
        seed_rows: list[list[str]] = []
    else:
        header = ["sequence"] + [f"col{i}" for i in range(1, len(first_row))]
        col_idx = 0
        seed_rows = [first_row]

    def _tsv_chunks() -> Iterator[list[list[str]]]:
        buf: list[list[str]] = list(seed_rows)
        reader = csv.reader(fh, delimiter="\t")
        for row in reader:
            if not row or not any(cell.strip() for cell in row):
                continue
            buf.append(row)
            if len(buf) >= chunk_size:
                yield buf
                buf = []
        if buf:
            yield buf

    return header, col_idx, _tsv_chunks(), fh, should_close


def _maybe_build_lut(model: HarpeSVR, use_lut: bool, dtype: str) -> None:
    if not use_lut or model.has_lut:
        return
    if model.seq_length > 12:
        raise click.ClickException(
            f"--lut requires seq_length <= 12, but {model.name} has seq_length={model.seq_length}."
        )
    model.build_lut(dtype=dtype)


def _parse_float_list(raw: str, flag_name: str) -> list[float]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise click.ClickException(f"{flag_name} must contain at least one numeric value.")
    try:
        return [float(p) for p in parts]
    except ValueError as exc:
        raise click.ClickException(f"Invalid float in {flag_name}: {raw!r}") from exc


def _onehot_3d(codes: np.ndarray) -> np.ndarray:
    """Convert ``uint8[N, L]`` codes to TF-MoDISco ``uint8[N, 4, L]`` one-hot array."""
    n, seq_len = codes.shape
    oh = np.zeros((n, 4, seq_len), dtype=np.uint8)
    if n > 0:
        oh[np.arange(n)[:, None], codes, np.arange(seq_len)[None, :]] = 1
    return oh


def _resolve_cli_reference(
    reference: str, seq_col: str, has_header: bool
) -> str | list[str]:
    """Resolve CLI ``--reference`` to 'uniform', 'dinuc_shuffle', a DNA string, or file sequences."""
    if reference in ("uniform", "dinuc_shuffle"):
        return reference
    ref_path = Path(reference)
    if ref_path.is_file():
        _, ref_rows, ref_col_idx = _read_table(ref_path, seq_col=seq_col, has_header=has_header)
        ref_seqs = [row[ref_col_idx].strip().upper() for row in ref_rows]
        if not ref_seqs:
            raise click.ClickException(f"Reference file {ref_path} contains no sequences.")
        return ref_seqs
    return reference.strip().upper()


@click.group()
@click.version_option(package_name="harpe-svr")
def main() -> None:
    """Unified, accelerated CLI for Kadonaga lab HARPE core promoter SVR models."""


@main.command("list")
@click.option("--cache-dir", type=click.Path(path_type=Path), default=None, help="Cache directory.")
def cmd_list(cache_dir: Path | None) -> None:
    """List all registered official Kadonaga lab HARPE-SVR models."""
    base = cache_dir if cache_dir is not None else default_cache_dir()
    header = (
        f"{'NAME':<24} {'ELEM':<6} {'WINDOW':<10} {'LEN':>3}  "
        f"{'ENC':<11} {'GEO':<9} {'CACHED':<6}  ALIASES"
    )
    click.echo(header)
    click.echo("-" * len(header))
    for spec in list_models():
        cached = (base / "models" / f"{spec.name}.npz").exists()
        window = f"{spec.tss_start:+d}..{spec.tss_end:+d}"
        aliases = ", ".join(spec.aliases[:3])
        click.echo(
            f"{spec.name:<24} {spec.element:<6} {window:<10} {spec.seq_length:>3}  "
            f"{spec.encoding:<11} {spec.geo_accession:<9} {'yes' if cached else 'no':<6}  {aliases}"
        )
    click.echo(
        f"\nBackends: numba=yes, "
        f"cupy={'yes' if cupy_available() else 'no'}, "
        f"cuml={'yes' if cuml_available() else 'no'}"
    )


@main.command("info")
@click.argument("model_ref")
@click.option("--cache-dir", type=click.Path(path_type=Path), default=None, help="Cache directory.")
@click.option("--json", "as_json", is_flag=True, help="Emit model metadata as JSON.")
def cmd_info(model_ref: str, cache_dir: Path | None, as_json: bool) -> None:
    """Inspect metadata, parameters, and baseline score of a HARPE-SVR model."""
    model = load_model(model_ref, cache_dir=cache_dir)
    base_out = model.baseline_score(space="output")
    base_lin = model.baseline_score(space="linear")
    info = {
        "name": model.name,
        "n_support": model.n_support,
        "seq_length": model.seq_length,
        "encoding": model.encoding,
        "gamma": model.gamma,
        "intercept": model.intercept,
        "y_center": model.y_center,
        "y_scale": model.y_scale,
        "target_transform": model.target_transform,
        "tss_start": model.tss_start,
        "tss_end": model.tss_end,
        "has_lut": model.has_lut,
        "baseline_score": base_out,
        "baseline_score_linear": base_lin,
        "metadata": model.metadata,
    }
    if as_json:
        click.echo(json.dumps(info, indent=2, sort_keys=True))
        return

    tss_str = (
        f"{model.tss_start:+d}..{model.tss_end:+d}"
        if model.tss_start is not None and model.tss_end is not None
        else "unspecified"
    )
    click.echo(f"Model:            {model.name}")
    click.echo(f"Support vectors:  {model.n_support:,}")
    click.echo(f"Sequence length:  {model.seq_length} nt")
    click.echo(f"Encoding:         {model.encoding}")
    click.echo(f"TSS window:       {tss_str}")
    click.echo(f"Target transform: {model.target_transform}")
    click.echo(f"Gamma:            {model.gamma:g}")
    click.echo(f"Intercept:        {model.intercept:.6f}")
    if model.y_scale != 1.0 or model.y_center != 0.0:
        click.echo(f"Y scaling:        center={model.y_center:.6f}, scale={model.y_scale:.6f}")
    click.echo(f"Baseline score:   {base_out:.6f}" + (f" (linear: {base_lin:.6f})" if model.target_transform != "none" else ""))
    click.echo(f"Embedded LUT:     {'yes' if model.has_lut else 'no'}")
    for key, val in model.metadata.items():
        if val is not None:
            click.echo(f"  {key}: {val}")


@main.command("download")
@click.argument("models", nargs=-1)
@click.option("--all", "all_models", is_flag=True, help="Download all 11 official GEO models.")
@click.option("--cache-dir", type=click.Path(path_type=Path), default=None, help="Cache directory.")
@click.option("--force", is_flag=True, help="Re-convert even if cached.")
def cmd_download(models: tuple[str, ...], all_models: bool, cache_dir: Path | None, force: bool) -> None:
    """Download and convert official HARPE-SVR models from NCBI GEO."""
    if all_models:
        paths = download_all(cache_dir=cache_dir, force=force)
        for name, p in paths.items():
            click.echo(f"{name}: {p}")
        return
    if not models:
        raise click.ClickException("Specify one or more model names or pass --all.")
    for name in models:
        p = ensure_model(name, cache_dir=cache_dir, force=force)
        click.echo(f"{name}: {p}")


@main.command("convert")
@click.argument("source", type=click.Path(exists=True, path_type=Path))
@click.argument("output", type=click.Path(path_type=Path))
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["auto", "r_e1071", "sklearn"]),
    default="auto",
    show_default=True,
)
@click.option("--archive-member", type=str, default=None, help="Member name inside a .tar.gz archive.")
@click.option("--name", type=str, default=None, help="Optional model name metadata.")
@click.option("--tss-start", type=int, default=None, help="Optional 1-based TSS-relative window start.")
@click.option("--tss-end", type=int, default=None, help="Optional 1-based TSS-relative window end.")
@click.option("--build-lut", is_flag=True, help="Precompute and embed exhaustive 4^L LUT (L <= 12).")
def cmd_convert(
    source: Path,
    output: Path,
    fmt: str,
    archive_member: str | None,
    name: str | None,
    tss_start: int | None,
    tss_end: int | None,
    build_lut: bool,
) -> None:
    """Convert an R e1071 (.model.gz/.rds) or scikit-learn (.SVR/.joblib) model to compact .npz."""
    if (tss_start is None) != (tss_end is None):
        raise click.ClickException("Specify both --tss-start and --tss-end together.")
    if fmt == "auto":
        lower = source.name.lower()
        if lower.endswith((".model.gz", ".rds", ".model")):
            fmt = "r_e1071"
        else:
            fmt = "sklearn"

    if fmt == "r_e1071":
        model = from_r_e1071(source, name=name)
    else:
        if source.name.lower().endswith((".tar.gz", ".tgz", ".tar")) and archive_member is None:
            raise click.ClickException(
                f"{source} is a tar archive; pass --archive-member to select the .SVR model inside."
            )
        model = from_sklearn_joblib(source, archive_member=archive_member, name=name)

    if tss_start is not None and tss_end is not None:
        model.tss_start = tss_start
        model.tss_end = tss_end

    if build_lut:
        click.echo(f"Building exhaustive 4^{model.seq_length} lookup table...")
        model.build_lut()

    out = save_model(model, output, include_lut=build_lut)
    click.echo(
        f"Saved {model.name} ({model.n_support:,} SVs, L={model.seq_length}, "
        f"encoding={model.encoding}) -> {out}"
    )


@main.command("score")
@click.option("-m", "--model", "model_ref", required=True, help="Official model name/alias or path.")
@click.option(
    "-i",
    "--input",
    "input_source",
    required=True,
    help="Input TSV, plain list, or FASTA (plain, .gz, or '-' for stdin).",
)
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Output TSV path (plain or .gz; defaults to stdout).",
)
@click.option("-s", "--seq-col", default="sequence", show_default=True, help="Sequence column name.")
@click.option("--no-header", is_flag=True, help="Input file has no header (one sequence per line).")
@click.option(
    "--backend",
    type=click.Choice(["auto", "numba", "cupy", "lut"]),
    default="auto",
    show_default=True,
)
@click.option("--dtype", type=click.Choice(["float64", "float32"]), default="float64", show_default=True)
@click.option("--lut", "use_lut", is_flag=True, help="Auto-build exhaustive 4^L LUT (L <= 12) for O(1) scoring.")
@click.option("--allow-ambiguous", is_flag=True, help="Return NaN for sequences containing N.")
@click.option("--round", "round_digits", type=int, default=None, help="Round scores to N decimals.")
@click.option("--chunk-size", type=int, default=100_000, show_default=True, help="Rows scored per streaming chunk.")
@click.option("--cache-dir", type=click.Path(path_type=Path), default=None)
def cmd_score(
    model_ref: str,
    input_source: str,
    output_path: Path | None,
    seq_col: str,
    no_header: bool,
    backend: str,
    dtype: str,
    use_lut: bool,
    allow_ambiguous: bool,
    round_digits: int | None,
    chunk_size: int,
    cache_dir: Path | None,
) -> None:
    """Score fixed-length DNA sequences in streaming chunks (TSV, plain list, FASTA, or stdin)."""
    model = load_model(model_ref, cache_dir=cache_dir)
    _maybe_build_lut(model, use_lut, dtype)
    eff_backend = "lut" if use_lut and backend == "auto" else backend

    header, col_idx, chunks, in_fh, close_in = _stream_table_chunks(
        input_source, seq_col=seq_col, has_header=not no_header, chunk_size=chunk_size
    )
    out_fh, close_out = _open_output(output_path)
    try:
        writer = csv.writer(out_fh, delimiter="\t")
        writer.writerow(header + ["SVR_score"])
        row_offset = 0
        for rows in chunks:
            seqs: list[str] = []
            for local_idx, row in enumerate(rows):
                if col_idx >= len(row):
                    raise click.ClickException(
                        f"Row {row_offset + local_idx + 1} has only {len(row)} columns "
                        f"(expected index {col_idx})."
                    )
                seqs.append(row[col_idx].strip())
            scores = model.predict(
                seqs,
                backend=eff_backend,  # type: ignore[arg-type]
                dtype=dtype,
                allow_ambiguous=allow_ambiguous,
                round_digits=round_digits,
            )
            for row, score in zip(rows, scores):
                val = (
                    "NaN"
                    if np.isnan(score)
                    else (f"{score:.{round_digits}f}" if round_digits is not None else f"{score:.6f}")
                )
                writer.writerow(row + [val])
            row_offset += len(rows)
    finally:
        if close_in:
            in_fh.close()
        if close_out:
            out_fh.close()


@main.command("promoters")
@click.option(
    "-i",
    "--input",
    "input_path",
    required=False,
    default=None,
    type=click.Path(exists=True, path_type=Path),
    help="Aligned promoter sequences (TSV or FASTA; plain or .gz). Use with --tss-offset.",
)
@click.option(
    "--bed",
    "bed_path",
    required=False,
    default=None,
    type=click.Path(exists=True, path_type=Path),
    help="TSS BED file (plain or .gz; BED3/BED6). Requires --fasta.",
)
@click.option(
    "--fasta",
    "fasta_path",
    required=False,
    default=None,
    type=click.Path(exists=True, path_type=Path),
    help="Reference genome FASTA (plain or .gz). Requires --bed.",
)
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Output TSV path (plain or .gz; defaults to stdout).",
)
@click.option(
    "--tss-offset",
    required=False,
    default=None,
    type=int,
    help="0-based index of the +1 TSS in each sequence (for -i/--input mode).",
)
@click.option("-m", "--model", "model_refs", multiple=True, required=True, help="Model(s) to score.")
@click.option("-s", "--seq-col", default="sequence", show_default=True)
@click.option("--no-header", is_flag=True)
@click.option("--backend", type=click.Choice(["auto", "numba", "cupy", "lut"]), default="auto")
@click.option("--dtype", type=click.Choice(["float64", "float32"]), default="float64")
@click.option("--lut", "use_lut", is_flag=True, help="Auto-build LUT for any model with L <= 12.")
@click.option(
    "--allow-ambiguous/--no-allow-ambiguous",
    default=None,
    help="Return NaN for non-ACGT/out-of-bounds windows (defaults to True for --bed mode, False for -i).",
)
@click.option("--round", "round_digits", type=int, default=None, help="Round scores to N decimals.")
@click.option("--cache-dir", type=click.Path(path_type=Path), default=None)
def cmd_promoters(
    input_path: Path | None,
    bed_path: Path | None,
    fasta_path: Path | None,
    output_path: Path | None,
    tss_offset: int | None,
    model_refs: tuple[str, ...],
    seq_col: str,
    no_header: bool,
    backend: str,
    dtype: str,
    use_lut: bool,
    allow_ambiguous: bool | None,
    round_digits: int | None,
    cache_dir: Path | None,
) -> None:
    """Score promoter sequences (-i + --tss-offset) or TSS BED annotations (--bed + --fasta)."""
    use_bed_mode = bed_path is not None or fasta_path is not None
    if use_bed_mode:
        if bed_path is None or fasta_path is None:
            raise click.ClickException("Genomic BED mode requires both --bed and --fasta.")
        if input_path is not None:
            raise click.ClickException("Cannot combine --bed/--fasta with -i/--input.")
    else:
        if input_path is None or tss_offset is None:
            raise click.ClickException(
                "Provide either (-i/--input and --tss-offset) or (--bed and --fasta)."
            )

    eff_allow_ambiguous = use_bed_mode if allow_ambiguous is None else allow_ambiguous
    models = _load_model_map(model_refs, cache_dir=cache_dir)
    if use_lut:
        for m in models.values():
            if m.seq_length <= 12 and not m.has_lut:
                m.build_lut(dtype=dtype)

    if use_bed_mode:
        assert bed_path is not None and fasta_path is not None
        records, scored = score_tss_bed(
            bed_path,
            fasta_path,
            models,
            backend=backend,  # type: ignore[arg-type]
            dtype=dtype,
            allow_ambiguous=eff_allow_ambiguous,
            round_digits=round_digits,
        )
        header = ["chrom", "start", "end", "name", "score", "strand"]
        rows = [
            [r.chrom, str(r.start), str(r.end), r.name, r.score, r.strand]
            for r in records
        ]
    else:
        assert input_path is not None and tss_offset is not None
        header, rows, col_idx = _read_table(input_path, seq_col=seq_col, has_header=not no_header)
        seqs = _extract_col(rows, col_idx, seq_col)
        scored = score_promoters(
            seqs,
            tss_offset=tss_offset,
            models=models,
            backend=backend,  # type: ignore[arg-type]
            dtype=dtype,
            allow_ambiguous=eff_allow_ambiguous,
            round_digits=round_digits,
        )

    out_fh, close_out = _open_output(output_path)
    try:
        writer = csv.writer(out_fh, delimiter="\t")
        writer.writerow(header + list(models.keys()))
        for idx, row in enumerate(rows):
            vals = [
                "NaN"
                if np.isnan(scored[k][idx])
                else (
                    f"{scored[k][idx]:.{round_digits}f}"
                    if round_digits is not None
                    else f"{scored[k][idx]:.6f}"
                )
                for k in models
            ]
            writer.writerow(row + vals)
    finally:
        if close_out:
            out_fh.close()


@main.command("scan")
@click.option("-m", "--model", "model_ref", required=True, help="Official model name/alias or path.")
@click.option("-i", "--input", "fasta_path", required=True, type=click.Path(exists=True, path_type=Path))
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Output path (plain or .gz; defaults to stdout).",
)
@click.option("--stride", type=int, default=1, show_default=True)
@click.option("--strand", type=click.Choice(["+", "-", "both"]), default="+", show_default=True)
@click.option("--min-score", type=float, default=None, help="Only emit windows with score >= min-score.")
@click.option(
    "--top-k",
    type=int,
    default=None,
    help="Emit only the top-K highest-scoring windows per sequence.",
)
@click.option(
    "--format",
    "out_format",
    type=click.Choice(["tsv", "bed", "bedgraph"]),
    default="tsv",
    show_default=True,
    help="Output format: headered TSV, headerless BED6, or headerless bedGraph.",
)
@click.option("--lut", "use_lut", is_flag=True, help="Auto-build exhaustive 4^L LUT (L <= 12).")
@click.option("--chunk-size", type=int, default=500_000, show_default=True)
@click.option("--backend", type=click.Choice(["auto", "numba", "cupy", "lut"]), default="auto")
@click.option("--dtype", type=click.Choice(["float64", "float32"]), default="float32", show_default=True)
@click.option("--cache-dir", type=click.Path(path_type=Path), default=None)
def cmd_scan(
    model_ref: str,
    fasta_path: Path,
    output_path: Path | None,
    stride: int,
    strand: str,
    min_score: float | None,
    top_k: int | None,
    out_format: str,
    use_lut: bool,
    chunk_size: int,
    backend: str,
    dtype: str,
    cache_dir: Path | None,
) -> None:
    """Scan FASTA sequences (plain or .gz) with sliding windows and emit TSV, BED6, or bedGraph."""
    if not _is_fasta(fasta_path):
        raise click.ClickException(
            f"{fasta_path} does not appear to be a FASTA file (expected leading '>' header)."
        )
    if out_format == "bedgraph" and strand == "both":
        raise click.ClickException(
            "--format bedgraph requires --strand '+' or '-' (bedGraph represents a single track)."
        )
    if top_k is not None and top_k <= 0:
        raise click.ClickException("--top-k must be a positive integer.")

    model = load_model(model_ref, cache_dir=cache_dir)
    _maybe_build_lut(model, use_lut, dtype)
    eff_backend = "lut" if use_lut and backend == "auto" else backend
    seq_len = model.seq_length

    def _format_row(seq_id: str, pos: int, st: str, sc: float) -> str:
        if out_format == "tsv":
            return f"{seq_id}\t{pos}\t{pos + seq_len}\t{st}\t{sc:.6f}"
        if out_format == "bed":
            return f"{seq_id}\t{pos}\t{pos + seq_len}\t{model.name}\t{sc:.6f}\t{st}"
        return f"{seq_id}\t{pos}\t{pos + seq_len}\t{sc:.6f}"

    out_fh, close_out = _open_output(output_path)
    try:
        if out_format == "tsv":
            out_fh.write("seq_id\tstart\tend\tstrand\tSVR_score\n")
        for seq_id, seq in _iter_fasta(fasta_path):
            heap: list[tuple[float, int, str]] = []
            for st, positions, scores in model.iter_scan(
                seq,
                stride=stride,
                strand=strand,  # type: ignore[arg-type]
                backend=eff_backend,  # type: ignore[arg-type]
                dtype=dtype,
                chunk_size=chunk_size,
            ):
                keep = np.isfinite(scores)
                if min_score is not None:
                    keep &= scores >= min_score
                if not np.any(keep):
                    continue
                kept_pos = positions[keep]
                kept_sc = scores[keep]
                if top_k is None:
                    if out_format == "tsv":
                        lines = [
                            f"{seq_id}\t{pos}\t{pos + seq_len}\t{st}\t{sc:.6f}"
                            for pos, sc in zip(kept_pos.tolist(), kept_sc.tolist())
                        ]
                    elif out_format == "bed":
                        m_name = model.name
                        lines = [
                            f"{seq_id}\t{pos}\t{pos + seq_len}\t{m_name}\t{sc:.6f}\t{st}"
                            for pos, sc in zip(kept_pos.tolist(), kept_sc.tolist())
                        ]
                    else:
                        lines = [
                            f"{seq_id}\t{pos}\t{pos + seq_len}\t{sc:.6f}"
                            for pos, sc in zip(kept_pos.tolist(), kept_sc.tolist())
                        ]
                    out_fh.write("\n".join(lines) + "\n")
                else:
                    if kept_sc.shape[0] > top_k:
                        top_idx = np.argpartition(kept_sc, -top_k)[-top_k:]
                        kept_pos = kept_pos[top_idx]
                        kept_sc = kept_sc[top_idx]
                    for pos, sc in zip(kept_pos.tolist(), kept_sc.tolist()):
                        item = (float(sc), int(pos), st)
                        if len(heap) < top_k:
                            heapq.heappush(heap, item)
                        elif item[0] > heap[0][0]:
                            heapq.heapreplace(heap, item)
            if top_k is not None and heap:
                lines = [
                    _format_row(seq_id, pos, st, sc)
                    for sc, pos, st in sorted(heap, key=lambda x: (-x[0], x[1], x[2]))
                ]
                out_fh.write("\n".join(lines) + "\n")
    finally:
        if close_out:
            out_fh.close()


def _parse_model_kv(
    pairs: tuple[str, ...],
    valid_labels: set[str],
    cast: type[float | int],
    opt_name: str,
) -> dict[str, float] | dict[str, int]:
    parsed: dict[str, float | int] = {}
    for raw in pairs:
        if "=" not in raw:
            raise click.ClickException(
                f"{opt_name} expects LABEL=VALUE (e.g. {opt_name} human_tata=1.5), got {raw!r}."
            )
        label, val_str = raw.split("=", 1)
        label = label.strip()
        if label not in valid_labels:
            raise click.ClickException(
                f"Unknown model label {label!r} in {opt_name}; "
                f"expected one of {sorted(valid_labels)}."
            )
        try:
            parsed[label] = cast(val_str.strip())
        except ValueError as exc:
            raise click.ClickException(
                f"Invalid value {val_str!r} for {opt_name} {label!r}: {exc}"
            ) from exc
    return parsed  # type: ignore[return-value]


@main.command("scan-promoters")
@click.option("-i", "--input", "fasta_path", required=True, type=click.Path(exists=True, path_type=Path))
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Output TSV path (plain or .gz; defaults to stdout).",
)
@click.option("-m", "--model", "model_refs", multiple=True, required=True, help="TSS-anchored model(s) to combine.")
@click.option(
    "--weight",
    "weight_pairs",
    multiple=True,
    help="Per-model composite weight as LABEL=FLOAT (defaults to 1.0).",
)
@click.option(
    "--flex",
    "flex_pairs",
    multiple=True,
    help="Per-model spacing flexibility (±bp) as LABEL=INT (defaults to 0).",
)
@click.option("--stride", type=int, default=1, show_default=True)
@click.option("--strand", type=click.Choice(["+", "-", "both"]), default="+", show_default=True)
@click.option("--min-score", type=float, default=None, help="Only emit TSSs with composite_score >= min-score.")
@click.option(
    "--top-k",
    type=int,
    default=None,
    help="Emit only the top-K highest-scoring candidate TSSs per sequence.",
)
@click.option("--lut", "use_lut", is_flag=True, help="Auto-build LUT for any model with L <= 12.")
@click.option("--chunk-size", type=int, default=500_000, show_default=True)
@click.option("--backend", type=click.Choice(["auto", "numba", "cupy", "lut"]), default="auto")
@click.option("--dtype", type=click.Choice(["float64", "float32"]), default="float32", show_default=True)
@click.option("--cache-dir", type=click.Path(path_type=Path), default=None)
def cmd_scan_promoters(
    fasta_path: Path,
    output_path: Path | None,
    model_refs: tuple[str, ...],
    weight_pairs: tuple[str, ...],
    flex_pairs: tuple[str, ...],
    stride: int,
    strand: str,
    min_score: float | None,
    top_k: int | None,
    use_lut: bool,
    chunk_size: int,
    backend: str,
    dtype: str,
    cache_dir: Path | None,
) -> None:
    """Scan FASTA sequences for composite multi-element core promoters aligned at candidate +1 TSSs."""
    if not _is_fasta(fasta_path):
        raise click.ClickException(
            f"{fasta_path} does not appear to be a FASTA file (expected leading '>' header)."
        )
    if stride <= 0:
        raise click.ClickException("--stride must be a positive integer.")
    if top_k is not None and top_k <= 0:
        raise click.ClickException("--top-k must be a positive integer.")

    models = _load_model_map(model_refs, cache_dir=cache_dir)
    for label, m in models.items():
        if m.tss_start is None or m.tss_end is None:
            raise click.ClickException(
                f"Model {label!r} does not define tss_start/tss_end coordinates required for scan-promoters."
            )
    if use_lut:
        for m in models.values():
            if m.seq_length <= 12 and not m.has_lut:
                m.build_lut(dtype=dtype)

    valid_labels = set(models.keys())
    weights = _parse_model_kv(weight_pairs, valid_labels, float, "--weight")
    flexibility = _parse_model_kv(flex_pairs, valid_labels, int, "--flex")
    for label, f_val in flexibility.items():
        if f_val < 0:
            raise click.ClickException(f"--flex for {label!r} must be >= 0, got {f_val}.")

    model_labels = list(models.keys())
    out_fh, close_out = _open_output(output_path)
    try:
        out_fh.write("\t".join(["seq_id", "tss_pos", "strand", "composite_score"] + model_labels) + "\n")
        for seq_id, seq in _iter_fasta(fasta_path):
            heap: list[tuple[float, int, str, list[float]]] = []
            for st, positions, composite, elements in iter_scan_promoters(
                seq,
                models,
                weights=weights or None,  # type: ignore[arg-type]
                flexibility=flexibility or None,  # type: ignore[arg-type]
                stride=stride,
                strand=strand,  # type: ignore[arg-type]
                backend=backend,  # type: ignore[arg-type]
                dtype=dtype,
                chunk_size=chunk_size,
            ):
                keep = np.isfinite(composite)
                if min_score is not None:
                    keep &= composite >= min_score
                if not np.any(keep):
                    continue
                kept_idx = np.flatnonzero(keep)
                if top_k is None:
                    pos_list = positions[kept_idx].tolist()
                    comp_list = composite[kept_idx].tolist()
                    elem_lists = [elements[k][kept_idx].tolist() for k in model_labels]
                    lines = [
                        f"{seq_id}\t{pos}\t{st}\t{comp:.6f}\t"
                        + "\t".join(f"{ev:.6f}" for ev in row_evs)
                        for pos, comp, row_evs in zip(pos_list, comp_list, zip(*elem_lists))
                    ]
                    out_fh.write("\n".join(lines) + "\n")
                else:
                    kept_comp = composite[kept_idx]
                    if kept_comp.shape[0] > top_k:
                        part = np.argpartition(kept_comp, -top_k)[-top_k:]
                        kept_idx = kept_idx[part]
                    for i in kept_idx.tolist():
                        elem_vals = [float(elements[k][i]) for k in model_labels]
                        item = (float(composite[i]), int(positions[i]), st, elem_vals)
                        if len(heap) < top_k:
                            heapq.heappush(heap, item)
                        elif item[0] > heap[0][0]:
                            heapq.heapreplace(heap, item)

            if top_k is not None and heap:
                lines = [
                    f"{seq_id}\t{pos}\t{st}\t{comp_sc:.6f}\t"
                    + "\t".join(f"{v:.6f}" for v in elem_vals)
                    for comp_sc, pos, st, elem_vals in sorted(
                        heap, key=lambda x: (-x[0], x[1], x[2])
                    )
                ]
                out_fh.write("\n".join(lines) + "\n")
    finally:
        if close_out:
            out_fh.close()


@main.command("variants")
@click.option(
    "-m",
    "--model",
    "model_refs",
    multiple=True,
    required=True,
    help="Official model name/alias or path (repeat -m in --vcf mode to score multiple elements).",
)
@click.option(
    "-i",
    "--input",
    "input_path",
    required=False,
    default=None,
    type=click.Path(exists=True, path_type=Path),
    help="Variant table (TSV/FASTA; plain or .gz). Alternatively use --vcf + --bed + --fasta.",
)
@click.option(
    "--vcf",
    "vcf_path",
    required=False,
    default=None,
    type=click.Path(exists=True, path_type=Path),
    help="VCF file (plain or .gz). Requires --bed and --fasta.",
)
@click.option(
    "--bed",
    "bed_path",
    required=False,
    default=None,
    type=click.Path(exists=True, path_type=Path),
    help="TSS BED file (plain or .gz). Requires --vcf and --fasta.",
)
@click.option(
    "--fasta",
    "fasta_path",
    required=False,
    default=None,
    type=click.Path(exists=True, path_type=Path),
    help="Reference genome FASTA (plain or .gz). Requires --vcf and --bed.",
)
@click.option(
    "--no-check-ref",
    is_flag=True,
    help="Skip verifying VCF REF alleles against the reference FASTA (VCF mode).",
)
@click.option(
    "--indel-anchor",
    type=click.Choice(["window_5p", "tss"]),
    default="window_5p",
    show_default=True,
    help="How indel-shifted element windows are anchored in VCF mode.",
)
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Output TSV path (plain or .gz; defaults to stdout).",
)
@click.option(
    "--wt",
    "wt_seq",
    type=str,
    default=None,
    help="Single wild-type DNA sequence broadcast against all alternate sequences.",
)
@click.option("--wt-col", default="wt", show_default=True, help="WT sequence column (when --wt is omitted).")
@click.option("--alt-col", default="alt", show_default=True, help="Alternate sequence column.")
@click.option("--no-header", is_flag=True, help="Input file has no header (alt-only with --wt, or wt\\talt).")
@click.option("--backend", type=click.Choice(["auto", "numba", "cupy", "lut"]), default="auto")
@click.option("--dtype", type=click.Choice(["float64", "float32"]), default="float64", show_default=True)
@click.option("--lut", "use_lut", is_flag=True, help="Auto-build LUT for any model with L <= 12.")
@click.option(
    "--allow-ambiguous/--no-allow-ambiguous",
    default=None,
    help="Return NaN for non-ACGT/out-of-bounds variants (defaults to True in --vcf mode, False for -i).",
)
@click.option("--round", "round_digits", type=int, default=None, help="Round scores to N decimals.")
@click.option(
    "--explain-out",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional .npz path to save exact WT-vs-Alt DeepLIFT attributions [N, 4, L].",
)
@click.option(
    "--explain-mode",
    type=click.Choice(["importance", "hypothetical", "both"]),
    default="importance",
    show_default=True,
    help="Attribution mode saved to --explain-out.",
)
@click.option("--space", type=click.Choice(["output", "linear"]), default="output", show_default=True)
@click.option("--cache-dir", type=click.Path(path_type=Path), default=None)
def cmd_variants(
    model_refs: tuple[str, ...],
    input_path: Path | None,
    vcf_path: Path | None,
    bed_path: Path | None,
    fasta_path: Path | None,
    no_check_ref: bool,
    indel_anchor: str,
    output_path: Path | None,
    wt_seq: str | None,
    wt_col: str,
    alt_col: str,
    no_header: bool,
    backend: str,
    dtype: str,
    use_lut: bool,
    allow_ambiguous: bool | None,
    round_digits: int | None,
    explain_out: Path | None,
    explain_mode: str,
    space: str,
    cache_dir: Path | None,
) -> None:
    """Score (and optionally attribute) WT vs. Alt sequence variants or genomic VCF + TSS BED."""
    use_vcf_mode = vcf_path is not None or bed_path is not None or fasta_path is not None
    if use_vcf_mode:
        if vcf_path is None or bed_path is None or fasta_path is None:
            raise click.ClickException("VCF mode requires all of --vcf, --bed, and --fasta.")
        if input_path is not None:
            raise click.ClickException("Cannot combine --vcf/--bed/--fasta with -i/--input.")
    else:
        if input_path is None:
            raise click.ClickException(
                "Provide either -i/--input or (--vcf, --bed, and --fasta)."
            )
        if len(model_refs) > 1:
            raise click.ClickException(
                "Multiple -m/--model flags are supported only in genomic --vcf mode."
            )

    eff_allow_ambiguous = use_vcf_mode if allow_ambiguous is None else allow_ambiguous
    models = _load_model_map(model_refs, cache_dir=cache_dir)
    if use_lut:
        for m in models.values():
            if m.seq_length <= 12 and not m.has_lut:
                m.build_lut(dtype=dtype)
    eff_backend = "lut" if (use_lut and backend == "auto" and all(m.has_lut for m in models.values())) else backend

    if use_vcf_mode:
        assert vcf_path is not None and bed_path is not None and fasta_path is not None
        multi_model = len(models) > 1
        if multi_model:
            vcf_out = score_vcf(
                vcf_path,
                bed_path,
                fasta_path,
                models,
                backend=eff_backend,  # type: ignore[arg-type]
                dtype=dtype,
                explain=explain_out is not None,
                explain_mode=explain_mode,  # type: ignore[arg-type]
                space=space,  # type: ignore[arg-type]
                allow_ambiguous=eff_allow_ambiguous,
                round_digits=round_digits,
                check_ref=not no_check_ref,
                indel_anchor=indel_anchor,  # type: ignore[arg-type]
            )
            assert isinstance(vcf_out, dict)
            if explain_out is not None:
                explain_out.parent.mkdir(parents=True, exist_ok=True)
                npz_payload: dict[str, np.ndarray] = {}
                for label, (m_res, m_attr) in vcf_out.items():
                    if explain_mode == "both":
                        assert isinstance(m_attr, tuple)
                        npz_payload[f"{label}__importance"] = m_attr[0]
                        npz_payload[f"{label}__hypothetical"] = m_attr[1]
                    else:
                        assert isinstance(m_attr, np.ndarray)
                        npz_payload[f"{label}__attributions"] = m_attr
                    npz_payload[f"{label}__var_id"] = np.asarray([r.var_id for r in m_res])
                    npz_payload[f"{label}__delta_scores"] = np.asarray(
                        [r.delta_score for r in m_res], dtype=np.float64
                    )
                np.savez_compressed(explain_out, **npz_payload)

            out_fh, close_out = _open_output(output_path)
            try:
                writer = csv.writer(out_fh, delimiter="\t")
                writer.writerow(
                    [
                        "model",
                        "chrom",
                        "pos",
                        "var_id",
                        "ref",
                        "alt",
                        "tss_name",
                        "tss_pos",
                        "strand",
                        "rel_pos",
                        "wt_seq",
                        "alt_seq",
                        "wt_score",
                        "alt_score",
                        "delta_score",
                    ]
                )
                for label, (m_res, _) in vcf_out.items():
                    for r in m_res:
                        vals = [
                            "NaN"
                            if np.isnan(v)
                            else (f"{v:.{round_digits}f}" if round_digits is not None else f"{v:.6f}")
                            for v in (r.wt_score, r.alt_score, r.delta_score)
                        ]
                        writer.writerow(
                            [
                                label,
                                r.chrom,
                                r.pos,
                                r.var_id,
                                r.ref,
                                r.alt,
                                r.tss_name,
                                r.tss_pos,
                                r.strand,
                                r.rel_pos,
                                r.wt_seq,
                                r.alt_seq,
                            ]
                            + vals
                        )
            finally:
                if close_out:
                    out_fh.close()
            return

        model = next(iter(models.values()))
        results, attr = score_vcf(
            vcf_path,
            bed_path,
            fasta_path,
            model,
            backend=eff_backend,  # type: ignore[arg-type]
            dtype=dtype,
            explain=explain_out is not None,
            explain_mode=explain_mode,  # type: ignore[arg-type]
            space=space,  # type: ignore[arg-type]
            allow_ambiguous=eff_allow_ambiguous,
            round_digits=round_digits,
            check_ref=not no_check_ref,
            indel_anchor=indel_anchor,  # type: ignore[arg-type]
        )
        if explain_out is not None:
            explain_out.parent.mkdir(parents=True, exist_ok=True)
            attr_fields: dict[str, np.ndarray] = {}
            if explain_mode == "both":
                assert isinstance(attr, tuple)
                attr_fields["importance"] = attr[0]
                attr_fields["hypothetical"] = attr[1]
            else:
                assert isinstance(attr, np.ndarray)
                attr_fields["attributions"] = attr
            np.savez_compressed(
                explain_out,
                **attr_fields,
                wt_sequences=np.asarray([r.wt_seq for r in results]),
                alt_sequences=np.asarray([r.alt_seq for r in results]),
                chrom=np.asarray([r.chrom for r in results]),
                pos=np.asarray([r.pos for r in results], dtype=np.int64),
                var_id=np.asarray([r.var_id for r in results]),
                tss_name=np.asarray([r.tss_name for r in results]),
                wt_scores=np.asarray([r.wt_score for r in results], dtype=np.float64),
                alt_scores=np.asarray([r.alt_score for r in results], dtype=np.float64),
                delta_scores=np.asarray([r.delta_score for r in results], dtype=np.float64),
            )
        out_fh, close_out = _open_output(output_path)
        try:
            writer = csv.writer(out_fh, delimiter="\t")
            writer.writerow(
                [
                    "chrom",
                    "pos",
                    "var_id",
                    "ref",
                    "alt",
                    "tss_name",
                    "tss_pos",
                    "strand",
                    "rel_pos",
                    "wt_seq",
                    "alt_seq",
                    "wt_score",
                    "alt_score",
                    "delta_score",
                ]
            )
            for r in results:
                vals = [
                    "NaN"
                    if np.isnan(v)
                    else (f"{v:.{round_digits}f}" if round_digits is not None else f"{v:.6f}")
                    for v in (r.wt_score, r.alt_score, r.delta_score)
                ]
                writer.writerow(
                    [
                        r.chrom,
                        r.pos,
                        r.var_id,
                        r.ref,
                        r.alt,
                        r.tss_name,
                        r.tss_pos,
                        r.strand,
                        r.rel_pos,
                        r.wt_seq,
                        r.alt_seq,
                    ]
                    + vals
                )
        finally:
            if close_out:
                out_fh.close()
        return

    assert input_path is not None
    model = next(iter(models.values()))

    if wt_seq is not None:
        header, rows, alt_idx = _read_table(input_path, seq_col=alt_col, has_header=not no_header)
        alt_seqs = _extract_col(rows, alt_idx, alt_col, upper=True)
        wt_input: str | list[str] = wt_seq.strip().upper()
        seq_ids, _ = _extract_seq_ids(header, rows, alt_idx)
    else:
        if _is_fasta(input_path):
            raise click.ClickException(
                "FASTA input for 'variants' requires --wt <WT_SEQUENCE>."
            )
        with _open_text(input_path) as fh:
            raw_rows = [r for r in csv.reader(fh, delimiter="\t") if r and any(c.strip() for c in r)]
        if not raw_rows:
            header, rows, wt_idx, alt_idx = [wt_col, alt_col], [], 0, 1
        elif not no_header:
            header = raw_rows[0]
            rows = raw_rows[1:]
            if wt_col not in header or alt_col not in header:
                raise click.ClickException(
                    f"Expected columns {wt_col!r} and {alt_col!r}; found {header}."
                )
            wt_idx = header.index(wt_col)
            alt_idx = header.index(alt_col)
        else:
            if len(raw_rows[0]) < 2:
                raise click.ClickException(
                    "Headerless variant table without --wt must have at least 2 columns (wt\\talt)."
                )
            header = ["wt", "alt"] + [f"col{i}" for i in range(2, len(raw_rows[0]))]
            rows = raw_rows
            wt_idx, alt_idx = 0, 1
        wt_input = _extract_col(rows, wt_idx, wt_col, upper=True)
        alt_seqs = _extract_col(rows, alt_idx, alt_col, upper=True)
        seq_ids, _ = _extract_seq_ids(header, rows, alt_idx)

    res = model.score_variants(
        wt_input,
        alt_seqs,
        backend=eff_backend,  # type: ignore[arg-type]
        dtype=dtype,
        allow_ambiguous=eff_allow_ambiguous,
        round_digits=round_digits,
    )

    if explain_out is not None:
        attr = model.explain_variants(
            wt_input,
            alt_seqs,
            mode=explain_mode,  # type: ignore[arg-type]
            backend=eff_backend,  # type: ignore[arg-type]
            space=space,  # type: ignore[arg-type]
            dtype=dtype,
            allow_ambiguous=eff_allow_ambiguous,
        )
        explain_out.parent.mkdir(parents=True, exist_ok=True)
        attr_fields = {}
        if explain_mode == "both":
            assert isinstance(attr, tuple)
            attr_fields["importance"] = attr[0]
            attr_fields["hypothetical"] = attr[1]
        else:
            assert isinstance(attr, np.ndarray)
            attr_fields["attributions"] = attr
        np.savez_compressed(
            explain_out,
            **attr_fields,
            wt_sequences=np.asarray([wt_input] * len(alt_seqs) if isinstance(wt_input, str) else wt_input),
            alt_sequences=np.asarray(alt_seqs),
            seq_ids=np.asarray(seq_ids),
            wt_scores=res["wt"],
            alt_scores=res["alt"],
            delta_scores=res["delta"],
        )

    out_fh, close_out = _open_output(output_path)
    try:
        writer = csv.writer(out_fh, delimiter="\t")
        writer.writerow(header + ["wt_score", "alt_score", "delta_score"])
        for row, wt_s, alt_s, d_s in zip(rows, res["wt"], res["alt"], res["delta"]):
            vals = [
                "NaN"
                if np.isnan(v)
                else (f"{v:.{round_digits}f}" if round_digits is not None else f"{v:.6f}")
                for v in (wt_s, alt_s, d_s)
            ]
            writer.writerow(row + vals)
    finally:
        if close_out:
            out_fh.close()


@main.command("train")
@click.option("-i", "--input", "input_path", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--output", "output_path", required=True, type=click.Path(path_type=Path))
@click.option("--seq-col", default="sequence", show_default=True)
@click.option("--target-col", default="score", show_default=True)
@click.option(
    "--backend",
    type=click.Choice(["auto", "sklearn", "cuml", "nystrom"]),
    default="auto",
    show_default=True,
)
@click.option("--encoding", type=click.Choice(["onehot", "r_treatment"]), default="onehot", show_default=True)
@click.option("--C", "c_val", type=float, default=10.0, show_default=True)
@click.option("--gamma", type=float, default=0.1, show_default=True)
@click.option("--epsilon", type=float, default=0.5, show_default=True)
@click.option("--scale-y", is_flag=True, help="Standardize targets before fitting sklearn/cuml SVR.")
@click.option("--cache-size", type=float, default=2000.0, show_default=True, help="Kernel cache size (MB) for SVR.")
@click.option("--n-landmarks", type=int, default=8192, show_default=True, help="Landmarks for nystrom.")
@click.option("--alpha", type=float, default=1.0, show_default=True, help="L2 regularization for nystrom.")
@click.option(
    "--landmark-strategy",
    type=click.Choice(["stratified", "random"]),
    default="stratified",
    show_default=True,
)
@click.option("--chunk-size", type=int, default=8192, show_default=True, help="Chunk size for nystrom Gram blocks.")
@click.option(
    "--target-transform",
    type=click.Choice(["none", "log1p"]),
    default="none",
    show_default=True,
    help="Target variance-stabilizing transform (log1p recommended for heavy-tailed HARPE scores).",
)
@click.option("--val-fraction", type=float, default=0.1, show_default=True)
@click.option(
    "--stratify-bins",
    type=int,
    default=None,
    help="Optional quantile-bin count for stratified train/val splitting.",
)
@click.option(
    "--use-gpu/--no-gpu",
    default=True,
    show_default=True,
    help="Use CuPy GPU for Nyström training when available.",
)
@click.option("--grid-search", is_flag=True, help="Run hyperparameter grid search over validation R².")
@click.option("--gammas", default="0.05,0.1,0.2", show_default=True, help="Comma-separated gamma grid.")
@click.option("--C-values", "c_values", default="1.0,10.0,100.0", show_default=True, help="Comma-separated C grid.")
@click.option("--epsilons", default="0.1,0.5", show_default=True, help="Comma-separated epsilon grid.")
@click.option("--alphas", default="0.1,1.0,10.0", show_default=True, help="Comma-separated alpha grid (nystrom).")
@click.option("--tss-start", type=int, default=None)
@click.option("--tss-end", type=int, default=None)
@click.option("--name", type=str, default="custom_harpe_svr", show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
def cmd_train(
    input_path: Path,
    output_path: Path,
    seq_col: str,
    target_col: str,
    backend: str,
    encoding: str,
    c_val: float,
    gamma: float,
    epsilon: float,
    scale_y: bool,
    cache_size: float,
    n_landmarks: int,
    alpha: float,
    landmark_strategy: str,
    chunk_size: int,
    target_transform: str,
    val_fraction: float,
    stratify_bins: int | None,
    use_gpu: bool,
    grid_search: bool,
    gammas: str,
    c_values: str,
    epsilons: str,
    alphas: str,
    tss_start: int | None,
    tss_end: int | None,
    name: str,
    seed: int,
) -> None:
    """Train a new HARPE RBF SVR (sklearn / cuML) or Nyström RBF model from a TSV file."""
    with _open_text(input_path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None or seq_col not in reader.fieldnames or target_col not in reader.fieldnames:
            raise click.ClickException(
                f"Expected columns {seq_col!r} and {target_col!r}; found {reader.fieldnames}."
            )
        seqs: list[str] = []
        targets: list[float] = []
        for row in reader:
            raw_seq = (row.get(seq_col) or "").strip()
            raw_tgt = (row.get(target_col) or "").strip()
            if not raw_seq and not raw_tgt:
                continue
            seqs.append(raw_seq)
            targets.append(float(raw_tgt))

    if grid_search:
        if not (0.0 < val_fraction < 1.0):
            raise click.ClickException(
                f"--grid-search requires --val-fraction in (0, 1), got {val_fraction}."
            )
        res, table = grid_search_svr(
            seqs,
            targets,
            backend=backend,  # type: ignore[arg-type]
            encoding=encoding,  # type: ignore[arg-type]
            gammas=_parse_float_list(gammas, "--gammas"),
            C_values=_parse_float_list(c_values, "--C-values"),
            epsilons=_parse_float_list(epsilons, "--epsilons"),
            alphas=_parse_float_list(alphas, "--alphas"),
            n_landmarks=n_landmarks,
            landmark_strategy=landmark_strategy,  # type: ignore[arg-type]
            chunk_size=chunk_size,
            use_gpu=use_gpu,
            scale_y=scale_y,
            target_transform=target_transform,  # type: ignore[arg-type]
            cache_size=cache_size,
            val_fraction=val_fraction,
            stratify_bins=stratify_bins,
            random_state=seed,
            tss_start=tss_start,
            tss_end=tss_end,
            name=name,
        )
        click.echo(f"Grid search evaluated {len(table)} configurations; best params={res.params}")
    else:
        res = train_svr(
            seqs,
            targets,
            backend=backend,  # type: ignore[arg-type]
            encoding=encoding,  # type: ignore[arg-type]
            C=c_val,
            gamma=gamma,
            epsilon=epsilon,
            scale_y=scale_y,
            cache_size=cache_size,
            n_landmarks=n_landmarks,
            alpha=alpha,
            landmark_strategy=landmark_strategy,  # type: ignore[arg-type]
            chunk_size=chunk_size,
            target_transform=target_transform,  # type: ignore[arg-type]
            val_fraction=val_fraction,
            stratify_bins=stratify_bins,
            use_gpu=use_gpu,
            random_state=seed,
            tss_start=tss_start,
            tss_end=tss_end,
            name=name,
        )
    out = res.model.save(output_path)
    msg = (
        f"Trained {res.model.name} with backend={res.backend} in {res.fit_seconds:.2f}s "
        f"(n_support={res.model.n_support:,}, train R^2={res.train_r2:.4f}, "
        f"r={res.train_pearson:.4f}, rho={res.train_spearman:.4f}"
    )
    if res.val_r2 is not None and res.val_pearson is not None:
        msg += f", val R^2={res.val_r2:.4f}, r={res.val_pearson:.4f}"
        if res.val_spearman is not None:
            msg += f", rho={res.val_spearman:.4f}"
    msg += f") -> {out}"
    click.echo(msg)


@main.command("benchmark")
@click.option("-m", "--model", "model_ref", required=True, help="Official model name/alias or path.")
@click.option("-n", "--n-seqs", type=int, default=10000, show_default=True)
@click.option("--dtype", type=click.Choice(["float64", "float32"]), default="float32", show_default=True)
@click.option("--lut", "bench_lut", is_flag=True, help="Also benchmark exhaustive LUT build & lookup (L <= 12).")
@click.option("--explain", "bench_explain", is_flag=True, help="Also benchmark single-pass explain() (100 seqs).")
@click.option("--ism", "bench_ism", is_flag=True, help="Also benchmark single-pass ism() (100 seqs).")
@click.option("--cache-dir", type=click.Path(path_type=Path), default=None)
def cmd_benchmark(
    model_ref: str,
    n_seqs: int,
    dtype: str,
    bench_lut: bool,
    bench_explain: bool,
    bench_ism: bool,
    cache_dir: Path | None,
) -> None:
    """Benchmark available inference (and optional LUT / explain / ISM) backends."""
    model = load_model(model_ref, cache_dir=cache_dir)
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 4, size=(n_seqs, model.seq_length), dtype=np.uint8)

    backends = ["numba"]
    if cupy_available():
        backends.append("cupy")

    click.echo(
        f"Benchmarking {model.name} (n_sv={model.n_support:,}, L={model.seq_length}, "
        f"encoding={model.encoding}, n_seqs={n_seqs:,}, dtype={dtype})"
    )
    ref_scores = None
    for b in backends:
        _ = model.predict(codes[: min(64, n_seqs)], backend=b, dtype=dtype, deduplicate=False)  # type: ignore[arg-type]
        t0 = time.perf_counter()
        scores = model.predict(codes, backend=b, dtype=dtype, deduplicate=False)  # type: ignore[arg-type]
        dt = time.perf_counter() - t0
        if ref_scores is None:
            ref_scores = scores
            diff_str = "ref"
        else:
            max_diff = float(np.max(np.abs(scores - ref_scores)))
            diff_str = f"max_diff={max_diff:.2e}"
        click.echo(f"  {b:<8}: {dt * 1000:8.2f} ms  ({n_seqs / dt:12,.0f} seqs/s)  [{diff_str}]")

    if bench_lut:
        if model.seq_length > 12:
            click.echo(f"  lut     : skipped (seq_length={model.seq_length} > 12)")
        else:
            t0 = time.perf_counter()
            model.build_lut(dtype=dtype)
            dt_build = time.perf_counter() - t0
            t0 = time.perf_counter()
            lut_scores = model.predict(codes, backend="lut", dtype=dtype, deduplicate=False)
            dt_lut = time.perf_counter() - t0
            max_diff = float(np.max(np.abs(lut_scores - ref_scores))) if ref_scores is not None else 0.0
            click.echo(
                f"  lut     : {dt_lut * 1000:8.2f} ms  ({n_seqs / dt_lut:12,.0f} seqs/s)  "
                f"[build={dt_build * 1000:.1f} ms, max_diff={max_diff:.2e}]"
            )

    n_attr = min(100, n_seqs)
    attr_codes = codes[:n_attr]
    if bench_explain:
        click.echo(f"\nExplain benchmark (n_seqs={n_attr}, reference='uniform'):")
        ref_exp = None
        for b in backends:
            _ = model.explain(attr_codes[: min(4, n_attr)], backend=b)  # type: ignore[arg-type]
            t0 = time.perf_counter()
            exp = model.explain(attr_codes, backend=b)  # type: ignore[arg-type]
            dt = time.perf_counter() - t0
            if ref_exp is None:
                ref_exp = exp
                diff_str = "ref"
            else:
                diff_str = f"max_diff={float(np.max(np.abs(exp - ref_exp))):.2e}"
            click.echo(f"  {b:<8}: {dt * 1000:8.2f} ms  ({n_attr / dt:10,.1f} seqs/s)  [{diff_str}]")

    if bench_ism:
        click.echo(f"\nISM benchmark (n_seqs={n_attr}):")
        ref_ism = None
        for b in backends:
            _ = model.ism(attr_codes[: min(4, n_attr)], backend=b)  # type: ignore[arg-type]
            t0 = time.perf_counter()
            deltas = model.ism(attr_codes, backend=b)  # type: ignore[arg-type]
            dt = time.perf_counter() - t0
            if ref_ism is None:
                ref_ism = deltas
                diff_str = "ref"
            else:
                diff_str = f"max_diff={float(np.max(np.abs(deltas - ref_ism))):.2e}"
            click.echo(f"  {b:<8}: {dt * 1000:8.2f} ms  ({n_attr / dt:10,.1f} seqs/s)  [{diff_str}]")


@main.command("explain")
@click.option("-m", "--model", "model_ref", required=True, help="Official model name/alias or path.")
@click.option("-i", "--input", "input_path", required=True, type=click.Path(exists=True, path_type=Path))
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Output path (.npz/.npy for [N, 4, L] array, or TSV/.tsv.gz; defaults to stdout TSV).",
)
@click.option("-s", "--seq-col", default="sequence", show_default=True)
@click.option("--no-header", is_flag=True)
@click.option(
    "--mode",
    type=click.Choice(["importance", "hypothetical", "both"]),
    default="importance",
    show_default=True,
    help="'importance', 'hypothetical', or 'both' (writes TF-MoDISco-ready .npz).",
)
@click.option(
    "--reference",
    default="uniform",
    show_default=True,
    help="'uniform', 'dinuc_shuffle', a DNA sequence, or a path to reference sequences (FASTA/TSV/plain).",
)
@click.option(
    "--reference-mode",
    type=click.Choice(["auto", "paired", "broadcast"]),
    default="auto",
    show_default=True,
    help="How to align a reference file against query sequences.",
)
@click.option("--n-shuffles", type=int, default=10, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--space", type=click.Choice(["output", "linear"]), default="output", show_default=True)
@click.option("--backend", type=click.Choice(["auto", "numba", "cupy"]), default="auto", show_default=True)
@click.option("--dtype", type=click.Choice(["float64", "float32"]), default="float64", show_default=True)
@click.option("--allow-ambiguous", is_flag=True, help="Return NaN attributions for non-ACGT sequences.")
@click.option("--batch-size", type=int, default=None, help="Optional batch size override for GPU/host accumulation.")
@click.option(
    "--plot",
    "plot_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional logo plot output (.svg needs no extra deps; .png/.pdf requires harpe-svr[plot]).",
)
@click.option(
    "--plot-index",
    type=int,
    default=0,
    show_default=True,
    help="0-based sequence index to plot when --plot is set.",
)
@click.option("--cache-dir", type=click.Path(path_type=Path), default=None)
def cmd_explain(
    model_ref: str,
    input_path: Path,
    output_path: Path | None,
    seq_col: str,
    no_header: bool,
    mode: str,
    reference: str,
    reference_mode: str,
    n_shuffles: int,
    seed: int,
    space: str,
    backend: str,
    dtype: str,
    allow_ambiguous: bool,
    batch_size: int | None,
    plot_path: Path | None,
    plot_index: int,
    cache_dir: Path | None,
) -> None:
    """Compute exact GkmExplain/DeepLIFT base-level attributions (TSV or FASTA; plain or .gz)."""
    if mode == "both" and (output_path is None or output_path.suffix.lower() != ".npz"):
        raise click.ClickException(
            "--mode both requires an .npz output path (-o attr.npz) to store both "
            "'importance' and 'hypothetical' arrays."
        )

    model = load_model(model_ref, cache_dir=cache_dir)
    header, rows, col_idx = _read_table(input_path, seq_col=seq_col, has_header=not no_header)
    seqs = _extract_col(rows, col_idx, seq_col, upper=True)
    seq_ids, has_ids = _extract_seq_ids(header, rows, col_idx)
    if plot_path is not None and not (0 <= plot_index < len(seqs)):
        raise click.ClickException(
            f"--plot-index {plot_index} is out of range for {len(seqs)} input sequence(s)."
        )
    resolved_ref = _resolve_cli_reference(reference, seq_col=seq_col, has_header=not no_header)

    result = model.explain(
        seqs,
        mode=mode,  # type: ignore[arg-type]
        reference=resolved_ref,
        reference_mode=reference_mode,  # type: ignore[arg-type]
        n_shuffles=n_shuffles,
        random_state=seed,
        backend=backend,  # type: ignore[arg-type]
        space=space,  # type: ignore[arg-type]
        dtype=dtype,
        allow_ambiguous=allow_ambiguous,
        batch_size=batch_size,
    )

    if plot_path is not None:
        plot_arr = result[0][plot_index] if mode == "both" else result[plot_index]  # type: ignore[index]
        try:
            save_logo(
                plot_arr,
                plot_path,
                sequence=seqs[plot_index],
                tss_start=model.tss_start,
                title=f"{model.name} ({mode}) — {seq_ids[plot_index]}",
            )
        except ImportError as exc:
            raise click.ClickException(str(exc)) from exc
        if output_path is not None:
            click.echo(f"Saved attribution logo -> {plot_path}")

    if mode == "both":
        assert output_path is not None and isinstance(result, tuple)
        imp, hyp = result
        codes, valid_m = encode_uint8(
            seqs, expected_length=model.seq_length, allow_ambiguous=allow_ambiguous
        )
        oh = np.zeros((codes.shape[0], 4, model.seq_length), dtype=np.uint8)
        if np.any(valid_m):
            oh[valid_m] = _onehot_3d(codes[valid_m])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_path,
            importance=imp,
            hypothetical=hyp,
            onehot=oh,
            sequences=np.asarray(seqs),
            seq_ids=np.asarray(seq_ids),
        )
        click.echo(f"Saved importance & hypothetical attributions {tuple(imp.shape)} -> {output_path}")
        return

    assert isinstance(result, np.ndarray)
    attr = result
    if output_path is not None and output_path.suffix.lower() == ".npz":
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_path,
            attributions=attr,
            sequences=np.asarray(seqs),
            seq_ids=np.asarray(seq_ids),
        )
        click.echo(f"Saved {mode} attributions {tuple(attr.shape)} -> {output_path}")
        return
    if output_path is not None and output_path.suffix.lower() == ".npy":
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, attr)
        click.echo(f"Saved {mode} attributions {tuple(attr.shape)} -> {output_path}")
        return

    id_col = "seq_id" if has_ids else "seq_idx"
    out_fh, close_out = _open_output(output_path)
    try:
        writer = csv.writer(out_fh, delimiter="\t")
        if mode == "importance":
            writer.writerow([id_col, "sequence", "position", "base", "importance"])
            pos_imp = attr.sum(axis=1)
            for i, (sid, seq) in enumerate(zip(seq_ids, seqs)):
                for p, ch in enumerate(seq):
                    writer.writerow([sid, seq, p, ch, f"{pos_imp[i, p]:.6f}"])
        else:
            writer.writerow([id_col, "sequence", "position", "ref_base", "A", "C", "G", "T"])
            for i, (sid, seq) in enumerate(zip(seq_ids, seqs)):
                for p, ch in enumerate(seq):
                    writer.writerow(
                        [sid, seq, p, ch] + [f"{attr[i, b, p]:.6f}" for b in range(4)]
                    )
    finally:
        if close_out:
            out_fh.close()


@main.command("ism")
@click.option("-m", "--model", "model_ref", required=True, help="Official model name/alias or path.")
@click.option("-i", "--input", "input_path", required=True, type=click.Path(exists=True, path_type=Path))
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Output path (.npz/.npy for [N, 4, L] deltas, or TSV/.tsv.gz; defaults to stdout TSV).",
)
@click.option("-s", "--seq-col", default="sequence", show_default=True)
@click.option("--no-header", is_flag=True)
@click.option("--space", type=click.Choice(["output", "linear"]), default="output", show_default=True)
@click.option("--backend", type=click.Choice(["auto", "numba", "cupy"]), default="auto", show_default=True)
@click.option("--dtype", type=click.Choice(["float64", "float32"]), default="float64", show_default=True)
@click.option("--allow-ambiguous", is_flag=True, help="Return NaN ISM deltas for non-ACGT sequences.")
@click.option("--batch-size", type=int, default=None, help="Optional batch size override for GPU/host accumulation.")
@click.option(
    "--plot",
    "plot_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional ISM heatmap output (.svg needs no extra deps; .png/.pdf requires harpe-svr[plot]).",
)
@click.option(
    "--plot-index",
    type=int,
    default=0,
    show_default=True,
    help="0-based sequence index to plot when --plot is set.",
)
@click.option("--cache-dir", type=click.Path(path_type=Path), default=None)
def cmd_ism(
    model_ref: str,
    input_path: Path,
    output_path: Path | None,
    seq_col: str,
    no_header: bool,
    space: str,
    backend: str,
    dtype: str,
    allow_ambiguous: bool,
    batch_size: int | None,
    plot_path: Path | None,
    plot_index: int,
    cache_dir: Path | None,
) -> None:
    """Compute exact single-base in silico mutagenesis (ISM) score deltas (TSV or FASTA; plain or .gz)."""
    model = load_model(model_ref, cache_dir=cache_dir)
    header, rows, col_idx = _read_table(input_path, seq_col=seq_col, has_header=not no_header)
    seqs = _extract_col(rows, col_idx, seq_col, upper=True)
    seq_ids, has_ids = _extract_seq_ids(header, rows, col_idx)
    if plot_path is not None and not (0 <= plot_index < len(seqs)):
        raise click.ClickException(
            f"--plot-index {plot_index} is out of range for {len(seqs)} input sequence(s)."
        )
    deltas = model.ism(
        seqs,
        backend=backend,  # type: ignore[arg-type]
        space=space,  # type: ignore[arg-type]
        dtype=dtype,
        allow_ambiguous=allow_ambiguous,
        batch_size=batch_size,
    )

    if plot_path is not None:
        try:
            save_ism(
                deltas[plot_index],
                seqs[plot_index],
                plot_path,
                tss_start=model.tss_start,
                title=f"{model.name} ISM — {seq_ids[plot_index]}",
            )
        except ImportError as exc:
            raise click.ClickException(str(exc)) from exc
        if output_path is not None:
            click.echo(f"Saved ISM heatmap -> {plot_path}")

    if output_path is not None and output_path.suffix.lower() == ".npz":
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_path,
            deltas=deltas,
            sequences=np.asarray(seqs),
            seq_ids=np.asarray(seq_ids),
        )
        click.echo(f"Saved ISM deltas {tuple(deltas.shape)} -> {output_path}")
        return
    if output_path is not None and output_path.suffix.lower() == ".npy":
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, deltas)
        click.echo(f"Saved ISM deltas {tuple(deltas.shape)} -> {output_path}")
        return

    id_col = "seq_id" if has_ids else "seq_idx"
    out_fh, close_out = _open_output(output_path)
    try:
        writer = csv.writer(out_fh, delimiter="\t")
        writer.writerow([id_col, "sequence", "position", "ref_base", "A", "C", "G", "T"])
        for i, (sid, seq) in enumerate(zip(seq_ids, seqs)):
            for p, ch in enumerate(seq):
                writer.writerow(
                    [sid, seq, p, ch] + [f"{deltas[i, b, p]:.6f}" for b in range(4)]
                )
    finally:
        if close_out:
            out_fh.close()
