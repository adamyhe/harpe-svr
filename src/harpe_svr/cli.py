"""Command-line interface for harpe-svr."""

from __future__ import annotations

import csv
import gzip
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TextIO

import click
import numpy as np

from harpe_svr.backends import cupy_available
from harpe_svr.hub import default_cache_dir, download_all, ensure_model, load_model
from harpe_svr.io import from_r_e1071, from_sklearn_joblib, save_model
from harpe_svr.model import score_promoters
from harpe_svr.registry import list_models
from harpe_svr.training import cuml_available, train_svr


def _open_text(path: Path) -> TextIO:
    """Open a plain or gzip-compressed text file for reading (auto-detected by magic bytes)."""
    with path.open("rb") as probe:
        magic = probe.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def _is_fasta(path: Path) -> bool:
    """Return True if the first non-empty line starts with ``>``."""
    with _open_text(path) as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                return stripped.startswith(">")
    return False


def _iter_fasta(path: Path) -> Iterator[tuple[str, str]]:
    """Stream ``(seq_id, seq)`` records from a plain or gzipped FASTA one record at a time."""
    name: str | None = None
    chunks: list[str] = []
    with _open_text(path) as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(chunks)
                name = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        if name is not None:
            yield name, "".join(chunks)


def _read_fasta(path: Path) -> list[tuple[str, str]]:
    return list(_iter_fasta(path))


def _read_table(path: Path, seq_col: str, has_header: bool) -> tuple[list[str], list[list[str]], int]:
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
@click.option("--build-lut", is_flag=True, help="Precompute and embed exhaustive 4^L LUT (L <= 12).")
def cmd_convert(
    source: Path,
    output: Path,
    fmt: str,
    archive_member: str | None,
    name: str | None,
    build_lut: bool,
) -> None:
    """Convert an R e1071 (.model.gz/.rds) or scikit-learn (.SVR/.joblib) model to compact .npz."""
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
@click.option("-i", "--input", "input_path", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--output", "output_path", type=click.Path(path_type=Path), default=None)
@click.option("-s", "--seq-col", default="sequence", show_default=True, help="Sequence column name.")
@click.option("--no-header", is_flag=True, help="Input file has no header (one sequence per line).")
@click.option(
    "--backend",
    type=click.Choice(["auto", "numba", "cupy", "lut"]),
    default="auto",
    show_default=True,
)
@click.option("--dtype", type=click.Choice(["float64", "float32"]), default="float64", show_default=True)
@click.option("--allow-ambiguous", is_flag=True, help="Return NaN for sequences containing N.")
@click.option("--round", "round_digits", type=int, default=None, help="Round scores to N decimals.")
@click.option("--cache-dir", type=click.Path(path_type=Path), default=None)
def cmd_score(
    model_ref: str,
    input_path: Path,
    output_path: Path | None,
    seq_col: str,
    no_header: bool,
    backend: str,
    dtype: str,
    allow_ambiguous: bool,
    round_digits: int | None,
    cache_dir: Path | None,
) -> None:
    """Score fixed-length DNA sequences (TSV, plain list, or FASTA; plain or .gz)."""
    model = load_model(model_ref, cache_dir=cache_dir)
    header, rows, col_idx = _read_table(input_path, seq_col=seq_col, has_header=not no_header)
    seqs = [row[col_idx].strip() for row in rows]
    scores = model.predict(
        seqs,
        backend=backend,  # type: ignore[arg-type]
        dtype=dtype,
        allow_ambiguous=allow_ambiguous,
        round_digits=round_digits,
    )

    out_fh = output_path.open("w", encoding="utf-8", newline="") if output_path else sys.stdout
    try:
        writer = csv.writer(out_fh, delimiter="\t")
        writer.writerow(header + ["SVR_score"])
        for row, score in zip(rows, scores):
            val = "NaN" if np.isnan(score) else (
                f"{score:.{round_digits}f}" if round_digits is not None else f"{score:.6f}"
            )
            writer.writerow(row + [val])
    finally:
        if output_path:
            out_fh.close()


@main.command("promoters")
@click.option("-i", "--input", "input_path", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--output", "output_path", type=click.Path(path_type=Path), default=None)
@click.option("--tss-offset", required=True, type=int, help="0-based index of the +1 TSS in each sequence.")
@click.option("-m", "--model", "model_refs", multiple=True, required=True, help="Model(s) to score.")
@click.option("-s", "--seq-col", default="sequence", show_default=True)
@click.option("--no-header", is_flag=True)
@click.option("--backend", type=click.Choice(["auto", "numba", "cupy", "lut"]), default="auto")
@click.option("--dtype", type=click.Choice(["float64", "float32"]), default="float64")
@click.option("--allow-ambiguous", is_flag=True)
@click.option("--cache-dir", type=click.Path(path_type=Path), default=None)
def cmd_promoters(
    input_path: Path,
    output_path: Path | None,
    tss_offset: int,
    model_refs: tuple[str, ...],
    seq_col: str,
    no_header: bool,
    backend: str,
    dtype: str,
    allow_ambiguous: bool,
    cache_dir: Path | None,
) -> None:
    """Score aligned promoter sequences (TSV or FASTA; plain or .gz) across TSS-anchored models."""
    models = {ref: load_model(ref, cache_dir=cache_dir) for ref in model_refs}
    header, rows, col_idx = _read_table(input_path, seq_col=seq_col, has_header=not no_header)
    seqs = [row[col_idx].strip() for row in rows]
    scored = score_promoters(
        seqs,
        tss_offset=tss_offset,
        models=models,
        backend=backend,  # type: ignore[arg-type]
        dtype=dtype,
        allow_ambiguous=allow_ambiguous,
    )

    out_fh = output_path.open("w", encoding="utf-8", newline="") if output_path else sys.stdout
    try:
        writer = csv.writer(out_fh, delimiter="\t")
        writer.writerow(header + list(models.keys()))
        for idx, row in enumerate(rows):
            vals = [
                "NaN" if np.isnan(scored[k][idx]) else f"{scored[k][idx]:.6f}"
                for k in models
            ]
            writer.writerow(row + vals)
    finally:
        if output_path:
            out_fh.close()


@main.command("scan")
@click.option("-m", "--model", "model_ref", required=True, help="Official model name/alias or path.")
@click.option("-i", "--input", "fasta_path", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--output", "output_path", type=click.Path(path_type=Path), default=None)
@click.option("--stride", type=int, default=1, show_default=True)
@click.option("--strand", type=click.Choice(["+", "-", "both"]), default="+", show_default=True)
@click.option("--min-score", type=float, default=None, help="Only emit windows with score >= min-score.")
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
    backend: str,
    dtype: str,
    cache_dir: Path | None,
) -> None:
    """Scan FASTA sequences (plain or .gz) with sliding windows and emit BED-like TSV intervals."""
    model = load_model(model_ref, cache_dir=cache_dir)
    seq_len = model.seq_length

    out_fh = output_path.open("w", encoding="utf-8", newline="") if output_path else sys.stdout
    try:
        writer = csv.writer(out_fh, delimiter="\t")
        writer.writerow(["seq_id", "start", "end", "strand", "SVR_score"])
        for seq_id, seq in _iter_fasta(fasta_path):
            for st, positions, scores in model.iter_scan(
                seq,
                stride=stride,
                strand=strand,  # type: ignore[arg-type]
                backend=backend,  # type: ignore[arg-type]
                dtype=dtype,
            ):
                keep = np.isfinite(scores)
                if min_score is not None:
                    keep &= scores >= min_score
                if not np.any(keep):
                    continue
                for pos, sc in zip(positions[keep].tolist(), scores[keep].tolist()):
                    writer.writerow([seq_id, pos, pos + seq_len, st, f"{sc:.6f}"])
    finally:
        if output_path:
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
@click.option("--n-landmarks", type=int, default=8192, show_default=True, help="Landmarks for nystrom.")
@click.option("--alpha", type=float, default=1.0, show_default=True, help="L2 regularization for nystrom.")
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
    n_landmarks: int,
    alpha: float,
    target_transform: str,
    val_fraction: float,
    stratify_bins: int | None,
    use_gpu: bool,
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
            seqs.append(row[seq_col].strip())
            targets.append(float(row[target_col]))

    res = train_svr(
        seqs,
        targets,
        backend=backend,  # type: ignore[arg-type]
        encoding=encoding,  # type: ignore[arg-type]
        C=c_val,
        gamma=gamma,
        epsilon=epsilon,
        n_landmarks=n_landmarks,
        alpha=alpha,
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
@click.option("--cache-dir", type=click.Path(path_type=Path), default=None)
def cmd_benchmark(model_ref: str, n_seqs: int, dtype: str, cache_dir: Path | None) -> None:
    """Benchmark available inference backends on random DNA sequences."""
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
        # Warmup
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


@main.command("explain")
@click.option("-m", "--model", "model_ref", required=True, help="Official model name/alias or path.")
@click.option("-i", "--input", "input_path", required=True, type=click.Path(exists=True, path_type=Path))
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Output path (.npz/.npy for [N, 4, L] array, or TSV; defaults to stdout TSV).",
)
@click.option("-s", "--seq-col", default="sequence", show_default=True)
@click.option("--no-header", is_flag=True)
@click.option(
    "--mode",
    type=click.Choice(["importance", "hypothetical"]),
    default="importance",
    show_default=True,
)
@click.option(
    "--reference",
    default="uniform",
    show_default=True,
    help="'uniform', 'dinuc_shuffle', or a fixed DNA reference sequence.",
)
@click.option("--n-shuffles", type=int, default=10, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--space", type=click.Choice(["output", "linear"]), default="output", show_default=True)
@click.option("--backend", type=click.Choice(["auto", "numba", "cupy"]), default="auto", show_default=True)
@click.option("--dtype", type=click.Choice(["float64", "float32"]), default="float64", show_default=True)
@click.option("--cache-dir", type=click.Path(path_type=Path), default=None)
def cmd_explain(
    model_ref: str,
    input_path: Path,
    output_path: Path | None,
    seq_col: str,
    no_header: bool,
    mode: str,
    reference: str,
    n_shuffles: int,
    seed: int,
    space: str,
    backend: str,
    dtype: str,
    cache_dir: Path | None,
) -> None:
    """Compute exact GkmExplain/DeepLIFT base-level attributions (TSV or FASTA; plain or .gz)."""
    model = load_model(model_ref, cache_dir=cache_dir)
    _, rows, col_idx = _read_table(input_path, seq_col=seq_col, has_header=not no_header)
    seqs = [row[col_idx].strip().upper() for row in rows]
    attr = model.explain(
        seqs,
        mode=mode,  # type: ignore[arg-type]
        reference=reference,
        n_shuffles=n_shuffles,
        random_state=seed,
        backend=backend,  # type: ignore[arg-type]
        space=space,  # type: ignore[arg-type]
        dtype=dtype,
    )

    if output_path is not None and output_path.suffix == ".npz":
        np.savez_compressed(output_path, attributions=attr, sequences=np.asarray(seqs))
        click.echo(f"Saved {mode} attributions {tuple(attr.shape)} -> {output_path}")
        return
    if output_path is not None and output_path.suffix == ".npy":
        np.save(output_path, attr)
        click.echo(f"Saved {mode} attributions {tuple(attr.shape)} -> {output_path}")
        return

    out_fh = output_path.open("w", encoding="utf-8", newline="") if output_path else sys.stdout
    try:
        writer = csv.writer(out_fh, delimiter="\t")
        if mode == "importance":
            writer.writerow(["seq_idx", "sequence", "position", "base", "importance"])
            pos_imp = attr.sum(axis=1)
            for i, seq in enumerate(seqs):
                for p, ch in enumerate(seq):
                    writer.writerow([i, seq, p, ch, f"{pos_imp[i, p]:.6f}"])
        else:
            writer.writerow(["seq_idx", "sequence", "position", "ref_base", "A", "C", "G", "T"])
            for i, seq in enumerate(seqs):
                for p, ch in enumerate(seq):
                    writer.writerow(
                        [i, seq, p, ch] + [f"{attr[i, b, p]:.6f}" for b in range(4)]
                    )
    finally:
        if output_path:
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
    help="Output path (.npz/.npy for [N, 4, L] deltas, or TSV; defaults to stdout TSV).",
)
@click.option("-s", "--seq-col", default="sequence", show_default=True)
@click.option("--no-header", is_flag=True)
@click.option("--space", type=click.Choice(["output", "linear"]), default="output", show_default=True)
@click.option("--backend", type=click.Choice(["auto", "numba", "cupy"]), default="auto", show_default=True)
@click.option("--dtype", type=click.Choice(["float64", "float32"]), default="float64", show_default=True)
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
    cache_dir: Path | None,
) -> None:
    """Compute exact single-base in silico mutagenesis (ISM) score deltas (TSV or FASTA; plain or .gz)."""
    model = load_model(model_ref, cache_dir=cache_dir)
    _, rows, col_idx = _read_table(input_path, seq_col=seq_col, has_header=not no_header)
    seqs = [row[col_idx].strip().upper() for row in rows]
    deltas = model.ism(
        seqs,
        backend=backend,  # type: ignore[arg-type]
        space=space,  # type: ignore[arg-type]
        dtype=dtype,
    )

    if output_path is not None and output_path.suffix == ".npz":
        np.savez_compressed(output_path, deltas=deltas, sequences=np.asarray(seqs))
        click.echo(f"Saved ISM deltas {tuple(deltas.shape)} -> {output_path}")
        return
    if output_path is not None and output_path.suffix == ".npy":
        np.save(output_path, deltas)
        click.echo(f"Saved ISM deltas {tuple(deltas.shape)} -> {output_path}")
        return

    out_fh = output_path.open("w", encoding="utf-8", newline="") if output_path else sys.stdout
    try:
        writer = csv.writer(out_fh, delimiter="\t")
        writer.writerow(["seq_idx", "sequence", "position", "ref_base", "A", "C", "G", "T"])
        for i, seq in enumerate(seqs):
            for p, ch in enumerate(seq):
                writer.writerow(
                    [i, seq, p, ch] + [f"{deltas[i, b, p]:.6f}" for b in range(4)]
                )
    finally:
        if output_path:
            out_fh.close()
