"""harpe-svr: Unified, accelerated Python package for Kadonaga lab HARPE core promoter SVR models."""

from __future__ import annotations

from harpe_svr.backends import cupy_available
from harpe_svr.encoding import (
    encode_features,
    encode_uint8,
    extract_tss_window,
    reverse_complement,
    tss_slice_bounds,
)
from harpe_svr.explain import baseline_score, dinuc_shuffle, explain, explain_variants, ism
from harpe_svr.genomics import (
    BedRecord,
    GenomeFasta,
    VcfVariantResult,
    genomic_tss_window,
    iter_scan_promoters,
    read_tss_bed,
    scan_promoters,
    score_tss_bed,
    score_vcf,
)
from harpe_svr.hub import default_cache_dir, download_all, ensure_model, load_model
from harpe_svr.io import from_r_e1071, from_sklearn_joblib, from_sklearn_svr, load_npz, save_model
from harpe_svr.model import HarpeSVR, score_promoters, score_variants
from harpe_svr.plot import (
    plot_ism,
    plot_logo,
    render_ism_svg,
    render_logo_svg,
    save_ism,
    save_logo,
)
from harpe_svr.registry import MODELS, ModelSpec, get_model_spec, list_models, resolve_model_name
from harpe_svr.training import (
    TrainResult,
    cuml_available,
    grid_search_svr,
    sample_balanced_harpe,
    train_svr,
)

__version__ = "0.1.0"

__all__ = [
    "MODELS",
    "BedRecord",
    "GenomeFasta",
    "HarpeSVR",
    "ModelSpec",
    "TrainResult",
    "VcfVariantResult",
    "__version__",
    "baseline_score",
    "cuml_available",
    "cupy_available",
    "default_cache_dir",
    "dinuc_shuffle",
    "download_all",
    "encode_features",
    "encode_uint8",
    "ensure_model",
    "explain",
    "explain_variants",
    "extract_tss_window",
    "from_r_e1071",
    "from_sklearn_joblib",
    "from_sklearn_svr",
    "genomic_tss_window",
    "get_model_spec",
    "grid_search_svr",
    "ism",
    "iter_scan_promoters",
    "list_models",
    "load_model",
    "load_npz",
    "plot_ism",
    "plot_logo",
    "read_tss_bed",
    "render_ism_svg",
    "render_logo_svg",
    "resolve_model_name",
    "reverse_complement",
    "sample_balanced_harpe",
    "save_ism",
    "save_logo",
    "save_model",
    "scan_promoters",
    "score_promoters",
    "score_tss_bed",
    "score_variants",
    "score_vcf",
    "train_svr",
    "tss_slice_bounds",
]
