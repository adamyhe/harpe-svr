"""harpe-svr: Unified, accelerated Python package for Kadonaga lab HARPE core promoter SVR models."""

from __future__ import annotations

from harpe_svr.backends import cupy_available, numba_available
from harpe_svr.encoding import (
    encode_features,
    encode_uint8,
    extract_tss_window,
    reverse_complement,
    tss_slice_bounds,
)
from harpe_svr.hub import default_cache_dir, download_all, ensure_model, load_model
from harpe_svr.io import from_r_e1071, from_sklearn_joblib, from_sklearn_svr, load_npz, save_model
from harpe_svr.model import HarpeSVR, score_promoters
from harpe_svr.registry import MODELS, ModelSpec, get_model_spec, list_models, resolve_model_name
from harpe_svr.training import TrainResult, cuml_available, grid_search_svr, train_svr

__version__ = "0.1.0"

__all__ = [
    "MODELS",
    "HarpeSVR",
    "ModelSpec",
    "TrainResult",
    "__version__",
    "cuml_available",
    "cupy_available",
    "default_cache_dir",
    "download_all",
    "encode_features",
    "encode_uint8",
    "ensure_model",
    "extract_tss_window",
    "from_r_e1071",
    "from_sklearn_joblib",
    "from_sklearn_svr",
    "get_model_spec",
    "grid_search_svr",
    "list_models",
    "load_model",
    "load_npz",
    "numba_available",
    "resolve_model_name",
    "reverse_complement",
    "save_model",
    "score_promoters",
    "train_svr",
    "tss_slice_bounds",
]
