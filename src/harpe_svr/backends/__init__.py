"""Accelerated inference backends for HARPE-SVR models."""

from __future__ import annotations

from harpe_svr.backends.cupy_backend import cupy_available, predict_cupy
from harpe_svr.backends.numba_backend import numba_available, predict_numba
from harpe_svr.backends.numpy_backend import predict_numpy

__all__ = [
    "cupy_available",
    "numba_available",
    "predict_cupy",
    "predict_numba",
    "predict_numpy",
]
