"""Accelerated inference backends for HARPE-SVR models."""

from __future__ import annotations

from harpe_svr.backends.cupy_backend import cupy_available, predict_cupy, rbf_gram_cupy
from harpe_svr.backends.numba_backend import predict_numba, rbf_gram_numba

__all__ = [
    "cupy_available",
    "predict_cupy",
    "predict_numba",
    "rbf_gram_cupy",
    "rbf_gram_numba",
]
