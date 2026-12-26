"""Download, convert, and cache official Kadonaga lab HARPE-SVR models from NCBI GEO."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pooch

from harpe_svr.io import from_r_e1071, from_sklearn_joblib, load_npz, save_model
from harpe_svr.model import HarpeSVR
from harpe_svr.registry import MODELS, ModelSpec, get_model_spec, resolve_model_name


def default_cache_dir() -> Path:
    """Return the default cache directory for downloaded GEO archives and converted models."""
    env = os.environ.get("HARPE_SVR_CACHE_DIR")
    if env:
        return Path(env).expanduser()
    return Path(pooch.os_cache("harpe-svr"))


def _download_geo_asset(spec: ModelSpec, raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    has_tqdm = importlib.util.find_spec("tqdm") is not None
    known_hash = f"sha256:{spec.sha256}" if spec.sha256 else None
    downloaded = pooch.retrieve(
        url=spec.url,
        known_hash=known_hash,
        fname=spec.filename,
        path=raw_dir,
        progressbar=has_tqdm,
    )
    return Path(downloaded)


def ensure_model(
    name: str,
    *,
    cache_dir: str | Path | None = None,
    force: bool = False,
) -> Path:
    """Download an official GEO model (if needed), convert to compact ``.npz``, and return its path."""
    canonical = resolve_model_name(name)
    spec = get_model_spec(canonical)
    base_dir = Path(cache_dir).expanduser() if cache_dir is not None else default_cache_dir()
    converted_path = base_dir / "models" / f"{spec.name}.npz"

    if converted_path.exists() and not force:
        return converted_path

    raw_path = _download_geo_asset(spec, base_dir / "raw")
    if spec.source_format == "r_e1071_gz":
        model = from_r_e1071(raw_path, spec=spec)
    elif spec.source_format == "sklearn_joblib_tar":
        model = from_sklearn_joblib(raw_path, archive_member=spec.archive_member, spec=spec)
    else:
        raise ValueError(f"Unsupported source_format: {spec.source_format!r}")

    return save_model(model, converted_path)


def download_all(
    *,
    cache_dir: str | Path | None = None,
    force: bool = False,
) -> dict[str, Path]:
    """Download and convert all 11 official Kadonaga lab HARPE-SVR models."""
    paths: dict[str, Path] = {}
    for name in MODELS:
        paths[name] = ensure_model(name, cache_dir=cache_dir, force=force)
    return paths


_MODEL_FILE_SUFFIXES = (".npz", ".rds", ".model", ".model.gz", ".svr", ".joblib", ".pkl")


def _looks_like_path(name_or_path: str | Path) -> bool:
    if isinstance(name_or_path, Path):
        return True
    s = str(name_or_path)
    if os.sep in s or "/" in s or "\\" in s:
        return True
    return s.lower().endswith(_MODEL_FILE_SUFFIXES)


def load_model(
    name_or_path: str | Path,
    *,
    cache_dir: str | Path | None = None,
    download: bool = True,
) -> HarpeSVR:
    """Load a :class:`HarpeSVR` model by local path or registered official GEO model name/alias."""
    path = Path(name_or_path)
    if path.is_file():
        suffix = path.suffix.lower()
        name_lower = path.name.lower()
        if suffix == ".npz":
            return load_npz(path)
        if name_lower.endswith(".model.gz") or suffix in (".rds", ".model"):
            return from_r_e1071(path)
        if suffix in (".svr", ".joblib", ".pkl"):
            return from_sklearn_joblib(path)
        return load_npz(path)

    if _looks_like_path(name_or_path):
        raise FileNotFoundError(f"Model file not found: {path}")

    canonical = resolve_model_name(str(name_or_path))
    base_dir = Path(cache_dir).expanduser() if cache_dir is not None else default_cache_dir()
    converted_path = base_dir / "models" / f"{canonical}.npz"
    if not converted_path.exists():
        if not download:
            raise FileNotFoundError(
                f"Model {canonical!r} is not cached at {converted_path} and download=False."
            )
        converted_path = ensure_model(canonical, cache_dir=base_dir)
    return load_npz(converted_path)
