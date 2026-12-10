"""GPU CuPy RawKernel inference backend using tiled shared-memory __popcll + exp LUT."""

from __future__ import annotations

import numpy as np

from harpe_svr.encoding import build_exp_lut, pack_2bit, pack_nonzero_mask
from harpe_svr.registry import EncodingType

try:
    import cupy as cp

    _HAS_CUPY = True
except ImportError:  # pragma: no cover
    cp = None
    _HAS_CUPY = False


def cupy_available() -> bool:
    """Return True if CuPy is installed and a CUDA device is accessible."""
    if not _HAS_CUPY:
        return False
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001
        return False


_TILE_SIZE = 256

# Always accumulate in double (float64) inside CUDA kernels to prevent catastrophic
# cancellation on large-C HARPE models (where sum(|dual_coef|) can exceed 1e7).
_CUDA_SOURCE = r"""
#define TILE_SIZE 256
#define MASK_EVEN 0x5555555555555555ULL

extern "C" __global__ void harpe_onehot_f64(
    const unsigned long long* __restrict__ q_packed,
    const unsigned long long* __restrict__ sv_packed,
    const double* __restrict__ dual_coef,
    const double* __restrict__ exp_lut_h,
    const int n_q,
    const int n_sv,
    const int lut_len,
    const double intercept,
    double* __restrict__ out
) {
    __shared__ unsigned long long s_sv[TILE_SIZE];
    __shared__ double s_coef[TILE_SIZE];
    __shared__ double s_lut[65];

    if (threadIdx.x < lut_len) {
        s_lut[threadIdx.x] = exp_lut_h[threadIdx.x];
    }
    __syncthreads();

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long q = (j < n_q) ? q_packed[j] : 0ULL;
    double acc = intercept;

    for (int tile = 0; tile < n_sv; tile += TILE_SIZE) {
        int idx = tile + threadIdx.x;
        if (idx < n_sv) {
            s_sv[threadIdx.x] = sv_packed[idx];
            s_coef[threadIdx.x] = dual_coef[idx];
        }
        __syncthreads();

        if (j < n_q) {
            int limit = (n_sv - tile < TILE_SIZE) ? (n_sv - tile) : TILE_SIZE;
            #pragma unroll 4
            for (int k = 0; k < limit; ++k) {
                unsigned long long diff = q ^ s_sv[k];
                unsigned long long mm = (diff | (diff >> 1)) & MASK_EVEN;
                int h = __popcll(mm);
                acc += s_coef[k] * s_lut[h];
            }
        }
        __syncthreads();
    }

    if (j < n_q) {
        out[j] = acc;
    }
}

extern "C" __global__ void harpe_rtreatment_f64(
    const unsigned long long* __restrict__ q_packed,
    const unsigned long long* __restrict__ q_nz,
    const unsigned long long* __restrict__ sv_packed,
    const unsigned long long* __restrict__ sv_nz,
    const double* __restrict__ dual_coef,
    const double* __restrict__ exp_lut,
    const int n_q,
    const int n_sv,
    const int lut_len,
    const double intercept,
    double* __restrict__ out
) {
    __shared__ unsigned long long s_sv[TILE_SIZE];
    __shared__ unsigned long long s_sv_nz[TILE_SIZE];
    __shared__ double s_coef[TILE_SIZE];
    __shared__ double s_lut[65];

    if (threadIdx.x < lut_len) {
        s_lut[threadIdx.x] = exp_lut[threadIdx.x];
    }
    __syncthreads();

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long q = (j < n_q) ? q_packed[j] : 0ULL;
    unsigned long long qn = (j < n_q) ? q_nz[j] : 0ULL;
    double acc = intercept;

    for (int tile = 0; tile < n_sv; tile += TILE_SIZE) {
        int idx = tile + threadIdx.x;
        if (idx < n_sv) {
            s_sv[threadIdx.x] = sv_packed[idx];
            s_sv_nz[threadIdx.x] = sv_nz[idx];
            s_coef[threadIdx.x] = dual_coef[idx];
        }
        __syncthreads();

        if (j < n_q) {
            int limit = (n_sv - tile < TILE_SIZE) ? (n_sv - tile) : TILE_SIZE;
            #pragma unroll 4
            for (int k = 0; k < limit; ++k) {
                unsigned long long diff = q ^ s_sv[k];
                unsigned long long mm = (diff | (diff >> 1)) & MASK_EVEN;
                int d2 = __popcll(mm) + __popcll(mm & qn & s_sv_nz[k]);
                acc += s_coef[k] * s_lut[d2];
            }
        }
        __syncthreads();
    }

    if (j < n_q) {
        out[j] = acc;
    }
}
"""

_COMPILED_KERNELS: dict[str, object] = {}


def _get_kernel(name: str):
    if name not in _COMPILED_KERNELS:
        _COMPILED_KERNELS[name] = cp.RawKernel(_CUDA_SOURCE, name)
    return _COMPILED_KERNELS[name]


def predict_cupy(
    query_codes: np.ndarray,
    sv_codes: np.ndarray,
    dual_coef: np.ndarray,
    intercept: float,
    gamma: float,
    encoding: EncodingType,
    y_center: float = 0.0,
    y_scale: float = 1.0,
    dtype: np.dtype | type = np.float64,
    sv_packed: np.ndarray | None = None,
    sv_nz: np.ndarray | None = None,
    gpu_cache: dict | None = None,
    batch_size: int = 262144,
) -> np.ndarray:
    """Evaluate exact RBF SVR scores on an NVIDIA GPU using CuPy RawKernels.

    Accumulates internally in ``float64`` for numerical stability on large-C HARPE
    models and casts final predictions to ``dtype``.
    """
    if not _HAS_CUPY:  # pragma: no cover
        raise ImportError(
            "CuPy is required for backend='cupy'. Install with `pip install harpe-svr[gpu]`."
        )

    n_queries, seq_len = query_codes.shape
    out_dtype = np.dtype(dtype)
    if n_queries == 0:
        return np.empty((0,), dtype=out_dtype)
    if seq_len > 32:
        raise ValueError(f"CuPy bit-packed kernel supports seq_len <= 32, got {seq_len}.")

    if sv_packed is None:
        sv_packed = pack_2bit(sv_codes)

    cache_key = (encoding, "f64")
    if gpu_cache is not None and cache_key in gpu_cache:
        d_sv, d_sv_nz, d_coef, d_lut = gpu_cache[cache_key]
    else:
        d_sv = cp.asarray(sv_packed, dtype=cp.uint64)
        d_coef = cp.asarray(dual_coef, dtype=cp.float64)
        if encoding == "onehot":
            d_sv_nz = None
            lut = np.exp(-2.0 * gamma * np.arange(seq_len + 1, dtype=np.float64))
            d_lut = cp.asarray(lut, dtype=cp.float64)
        elif encoding == "r_treatment":
            if sv_nz is None:
                sv_nz = pack_nonzero_mask(sv_packed, "r_treatment")
            d_sv_nz = cp.asarray(sv_nz, dtype=cp.uint64)
            d_lut = cp.asarray(build_exp_lut(gamma, seq_len, dtype=np.float64), dtype=cp.float64)
        else:
            raise ValueError(f"Unsupported encoding: {encoding!r}")
        if gpu_cache is not None:
            gpu_cache[cache_key] = (d_sv, d_sv_nz, d_coef, d_lut)

    n_sv = int(d_sv.shape[0])
    lut_len = int(d_lut.shape[0])
    q_packed_host = pack_2bit(query_codes)
    q_nz_host = (
        pack_nonzero_mask(q_packed_host, "r_treatment") if encoding == "r_treatment" else None
    )

    preds = np.empty(n_queries, dtype=np.float64)
    kernel = _get_kernel(f"harpe_{encoding}_f64")
    scalar_intercept = np.float64(intercept)

    for start in range(0, n_queries, batch_size):
        end = min(start + batch_size, n_queries)
        b_n = end - start
        d_q = cp.asarray(q_packed_host[start:end], dtype=cp.uint64)
        d_out = cp.empty(b_n, dtype=cp.float64)
        grid = ((b_n + _TILE_SIZE - 1) // _TILE_SIZE,)
        block = (_TILE_SIZE,)

        if encoding == "onehot":
            kernel(
                grid,
                block,
                (
                    d_q,
                    d_sv,
                    d_coef,
                    d_lut,
                    np.int32(b_n),
                    np.int32(n_sv),
                    np.int32(lut_len),
                    scalar_intercept,
                    d_out,
                ),
            )
        else:
            d_q_nz = cp.asarray(q_nz_host[start:end], dtype=cp.uint64)
            kernel(
                grid,
                block,
                (
                    d_q,
                    d_q_nz,
                    d_sv,
                    d_sv_nz,
                    d_coef,
                    d_lut,
                    np.int32(b_n),
                    np.int32(n_sv),
                    np.int32(lut_len),
                    scalar_intercept,
                    d_out,
                ),
            )
        preds[start:end] = cp.asnumpy(d_out)

    if y_scale != 1.0 or y_center != 0.0:
        preds = preds * float(y_scale) + float(y_center)
    return preds.astype(out_dtype, copy=False)
