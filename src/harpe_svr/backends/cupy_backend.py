"""GPU CuPy RawKernel inference & Gram-matrix backend using shared-memory POPCNT + exp LUT."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np

from harpe_svr.encoding import (
    build_exp_lut,
    pack_2bit,
    pack_2bit_multi,
    pack_nonzero_mask,
    pack_nonzero_mask_multi,
)
from harpe_svr.registry import EncodingType

if "CUPY_CACHE_DIR" not in os.environ:
    _default_cupy_dir = Path.home() / ".cupy"
    if not (_default_cupy_dir.exists() and os.access(_default_cupy_dir, os.W_OK)) and not os.access(
        Path.home(), os.W_OK
    ):
        os.environ["CUPY_CACHE_DIR"] = str(Path(tempfile.gettempdir()) / "cupy_cache")

try:
    import cupy as cp

    _HAS_CUPY = True
except Exception:  # noqa: BLE001  # pragma: no cover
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
_MULTI_TILE = 128
_GRAM_TILE = 16

# float64 kernels provide bit-exact equivalence with LIBSVM/e1071/sklearn.
# Double-float (hi, lo) FP32 kernels (used when dtype=float32) run purely on
# FP32 pipelines (crucial on consumer GeForce GPUs with 1/64-rate FP64) while
# preserving ~48-bit mantissa accuracy (~1e-7 even when sum(|dual_coef|) > 1e7).
_CUDA_SOURCE = r"""
#define TILE_SIZE 256
#define MULTI_TILE 128
#define GRAM_TILE 16
#define MASK_EVEN 0x5555555555555555ULL
#define MASK_EVEN32 0x55555555U

__device__ __forceinline__ void df_fma_acc(
    float &acc_hi, float &acc_lo,
    float c_hi, float c_lo,
    float w_hi, float w_lo
) {
    float p_hi = c_hi * w_hi;
    float p_lo = fmaf(c_hi, w_hi, -p_hi) + fmaf(c_hi, w_lo, c_lo * w_hi);
    float s = acc_hi + p_hi;
    float bb = s - acc_hi;
    float e = (acc_hi - (s - bb)) + (p_hi - bb);
    acc_lo += e + p_lo;
    float s2 = s + acc_lo;
    acc_lo = acc_lo - (s2 - s);
    acc_hi = s2;
}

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
    const double* __restrict__ dual_coef,
    const double* __restrict__ exp_lut,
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
            s_coef[threadIdx.x] = dual_coef[idx];
        }
        __syncthreads();

        if (j < n_q) {
            int limit = (n_sv - tile < TILE_SIZE) ? (n_sv - tile) : TILE_SIZE;
            #pragma unroll 4
            for (int k = 0; k < limit; ++k) {
                unsigned long long sv = s_sv[k];
                unsigned long long sn = ((sv | (sv >> 1)) & MASK_EVEN) | 1ULL;
                unsigned long long diff = q ^ sv;
                unsigned long long mm = (diff | (diff >> 1)) & MASK_EVEN;
                int d2 = __popcll(mm | ((mm & qn & sn) << 1));
                acc += s_coef[k] * s_lut[d2];
            }
        }
        __syncthreads();
    }

    if (j < n_q) {
        out[j] = acc;
    }
}

extern "C" __global__ void harpe_onehot_df32_u32_q4(
    const unsigned int* __restrict__ q_packed,
    const unsigned int* __restrict__ sv_packed,
    const float* __restrict__ coef_hi,
    const float* __restrict__ coef_lo,
    const float* __restrict__ lut_hi,
    const float* __restrict__ lut_lo,
    const int n_q,
    const int n_sv,
    const int lut_len,
    const double intercept,
    double* __restrict__ out
) {
    __shared__ unsigned int s_sv[TILE_SIZE];
    __shared__ float s_chi[TILE_SIZE];
    __shared__ float s_clo[TILE_SIZE];
    __shared__ float s_lhi[33];
    __shared__ float s_llo[33];

    if (threadIdx.x < lut_len) {
        s_lhi[threadIdx.x] = lut_hi[threadIdx.x];
        s_llo[threadIdx.x] = lut_lo[threadIdx.x];
    }
    __syncthreads();

    int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    unsigned int q0 = (base     < n_q) ? q_packed[base]     : 0U;
    unsigned int q1 = (base + 1 < n_q) ? q_packed[base + 1] : 0U;
    unsigned int q2 = (base + 2 < n_q) ? q_packed[base + 2] : 0U;
    unsigned int q3 = (base + 3 < n_q) ? q_packed[base + 3] : 0U;

    float a0h = (float)intercept, a0l = (float)(intercept - (double)a0h);
    float a1h = a0h, a1l = a0l, a2h = a0h, a2l = a0l, a3h = a0h, a3l = a0l;

    for (int tile = 0; tile < n_sv; tile += TILE_SIZE) {
        int idx = tile + threadIdx.x;
        if (idx < n_sv) {
            s_sv[threadIdx.x] = sv_packed[idx];
            s_chi[threadIdx.x] = coef_hi[idx];
            s_clo[threadIdx.x] = coef_lo[idx];
        }
        __syncthreads();

        if (base < n_q) {
            int limit = (n_sv - tile < TILE_SIZE) ? (n_sv - tile) : TILE_SIZE;
            #pragma unroll 4
            for (int k = 0; k < limit; ++k) {
                unsigned int sv = s_sv[k];
                float chi = s_chi[k], clo = s_clo[k];
                unsigned int d0 = q0 ^ sv;
                int h0 = __popc((d0 | (d0 >> 1)) & MASK_EVEN32);
                df_fma_acc(a0h, a0l, chi, clo, s_lhi[h0], s_llo[h0]);

                unsigned int d1 = q1 ^ sv;
                int h1 = __popc((d1 | (d1 >> 1)) & MASK_EVEN32);
                df_fma_acc(a1h, a1l, chi, clo, s_lhi[h1], s_llo[h1]);

                unsigned int d2 = q2 ^ sv;
                int h2 = __popc((d2 | (d2 >> 1)) & MASK_EVEN32);
                df_fma_acc(a2h, a2l, chi, clo, s_lhi[h2], s_llo[h2]);

                unsigned int d3 = q3 ^ sv;
                int h3 = __popc((d3 | (d3 >> 1)) & MASK_EVEN32);
                df_fma_acc(a3h, a3l, chi, clo, s_lhi[h3], s_llo[h3]);
            }
        }
        __syncthreads();
    }

    if (base     < n_q) out[base]     = (double)a0h + (double)a0l;
    if (base + 1 < n_q) out[base + 1] = (double)a1h + (double)a1l;
    if (base + 2 < n_q) out[base + 2] = (double)a2h + (double)a2l;
    if (base + 3 < n_q) out[base + 3] = (double)a3h + (double)a3l;
}

extern "C" __global__ void harpe_onehot_df32_q2(
    const unsigned long long* __restrict__ q_packed,
    const unsigned long long* __restrict__ sv_packed,
    const float* __restrict__ coef_hi,
    const float* __restrict__ coef_lo,
    const float* __restrict__ lut_hi,
    const float* __restrict__ lut_lo,
    const int n_q,
    const int n_sv,
    const int lut_len,
    const double intercept,
    double* __restrict__ out
) {
    __shared__ unsigned long long s_sv[TILE_SIZE];
    __shared__ float s_chi[TILE_SIZE];
    __shared__ float s_clo[TILE_SIZE];
    __shared__ float s_lhi[65];
    __shared__ float s_llo[65];

    if (threadIdx.x < lut_len) {
        s_lhi[threadIdx.x] = lut_hi[threadIdx.x];
        s_llo[threadIdx.x] = lut_lo[threadIdx.x];
    }
    __syncthreads();

    int j0 = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    int j1 = j0 + 1;
    unsigned long long q0 = (j0 < n_q) ? q_packed[j0] : 0ULL;
    unsigned long long q1 = (j1 < n_q) ? q_packed[j1] : 0ULL;

    float a0h = (float)intercept, a0l = (float)(intercept - (double)a0h);
    float a1h = a0h, a1l = a0l;

    for (int tile = 0; tile < n_sv; tile += TILE_SIZE) {
        int idx = tile + threadIdx.x;
        if (idx < n_sv) {
            s_sv[threadIdx.x] = sv_packed[idx];
            s_chi[threadIdx.x] = coef_hi[idx];
            s_clo[threadIdx.x] = coef_lo[idx];
        }
        __syncthreads();

        if (j0 < n_q) {
            int limit = (n_sv - tile < TILE_SIZE) ? (n_sv - tile) : TILE_SIZE;
            #pragma unroll 4
            for (int k = 0; k < limit; ++k) {
                unsigned long long sv = s_sv[k];
                float chi = s_chi[k], clo = s_clo[k];
                unsigned long long d0 = q0 ^ sv;
                int h0 = __popcll((d0 | (d0 >> 1)) & MASK_EVEN);
                df_fma_acc(a0h, a0l, chi, clo, s_lhi[h0], s_llo[h0]);

                unsigned long long d1 = q1 ^ sv;
                int h1 = __popcll((d1 | (d1 >> 1)) & MASK_EVEN);
                df_fma_acc(a1h, a1l, chi, clo, s_lhi[h1], s_llo[h1]);
            }
        }
        __syncthreads();
    }

    if (j0 < n_q) out[j0] = (double)a0h + (double)a0l;
    if (j1 < n_q) out[j1] = (double)a1h + (double)a1l;
}

extern "C" __global__ void harpe_rtreatment_df32_q2(
    const unsigned long long* __restrict__ q_packed,
    const unsigned long long* __restrict__ q_nz,
    const unsigned long long* __restrict__ sv_packed,
    const float* __restrict__ coef_hi,
    const float* __restrict__ coef_lo,
    const float* __restrict__ lut_hi,
    const float* __restrict__ lut_lo,
    const int n_q,
    const int n_sv,
    const int lut_len,
    const double intercept,
    double* __restrict__ out
) {
    __shared__ unsigned long long s_sv[TILE_SIZE];
    __shared__ float s_chi[TILE_SIZE];
    __shared__ float s_clo[TILE_SIZE];
    __shared__ float s_lhi[65];
    __shared__ float s_llo[65];

    if (threadIdx.x < lut_len) {
        s_lhi[threadIdx.x] = lut_hi[threadIdx.x];
        s_llo[threadIdx.x] = lut_lo[threadIdx.x];
    }
    __syncthreads();

    int j0 = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    int j1 = j0 + 1;
    unsigned long long q0 = (j0 < n_q) ? q_packed[j0] : 0ULL;
    unsigned long long n0 = (j0 < n_q) ? q_nz[j0] : 0ULL;
    unsigned long long q1 = (j1 < n_q) ? q_packed[j1] : 0ULL;
    unsigned long long n1 = (j1 < n_q) ? q_nz[j1] : 0ULL;

    float a0h = (float)intercept, a0l = (float)(intercept - (double)a0h);
    float a1h = a0h, a1l = a0l;

    for (int tile = 0; tile < n_sv; tile += TILE_SIZE) {
        int idx = tile + threadIdx.x;
        if (idx < n_sv) {
            s_sv[threadIdx.x] = sv_packed[idx];
            s_chi[threadIdx.x] = coef_hi[idx];
            s_clo[threadIdx.x] = coef_lo[idx];
        }
        __syncthreads();

        if (j0 < n_q) {
            int limit = (n_sv - tile < TILE_SIZE) ? (n_sv - tile) : TILE_SIZE;
            #pragma unroll 4
            for (int k = 0; k < limit; ++k) {
                unsigned long long sv = s_sv[k];
                unsigned long long sn = ((sv | (sv >> 1)) & MASK_EVEN) | 1ULL;
                float chi = s_chi[k], clo = s_clo[k];

                unsigned long long d0 = q0 ^ sv;
                unsigned long long m0 = (d0 | (d0 >> 1)) & MASK_EVEN;
                int i0 = __popcll(m0 | ((m0 & n0 & sn) << 1));
                df_fma_acc(a0h, a0l, chi, clo, s_lhi[i0], s_llo[i0]);

                unsigned long long d1 = q1 ^ sv;
                unsigned long long m1 = (d1 | (d1 >> 1)) & MASK_EVEN;
                int i1 = __popcll(m1 | ((m1 & n1 & sn) << 1));
                df_fma_acc(a1h, a1l, chi, clo, s_lhi[i1], s_llo[i1]);
            }
        }
        __syncthreads();
    }

    if (j0 < n_q) out[j0] = (double)a0h + (double)a0l;
    if (j1 < n_q) out[j1] = (double)a1h + (double)a1l;
}

extern "C" __global__ void harpe_gram_onehot_f64(
    const unsigned long long* __restrict__ a_packed,
    const unsigned long long* __restrict__ b_packed,
    const double* __restrict__ exp_lut_h,
    const int n_a,
    const int n_b,
    const int lut_len,
    double* __restrict__ out
) {
    __shared__ unsigned long long s_a[GRAM_TILE];
    __shared__ unsigned long long s_b[GRAM_TILE];
    __shared__ double s_lut[65];

    int tid = threadIdx.y * GRAM_TILE + threadIdx.x;
    if (tid < lut_len) s_lut[tid] = exp_lut_h[tid];

    int row = blockIdx.y * GRAM_TILE + threadIdx.y;
    int col = blockIdx.x * GRAM_TILE + threadIdx.x;
    if (threadIdx.x == 0 && row < n_a) s_a[threadIdx.y] = a_packed[row];
    if (threadIdx.y == 0 && col < n_b) s_b[threadIdx.x] = b_packed[col];
    __syncthreads();

    if (row < n_a && col < n_b) {
        unsigned long long diff = s_a[threadIdx.y] ^ s_b[threadIdx.x];
        int h = __popcll((diff | (diff >> 1)) & MASK_EVEN);
        out[(size_t)row * (size_t)n_b + (size_t)col] = s_lut[h];
    }
}

extern "C" __global__ void harpe_gram_rtreatment_f64(
    const unsigned long long* __restrict__ a_packed,
    const unsigned long long* __restrict__ a_nz,
    const unsigned long long* __restrict__ b_packed,
    const unsigned long long* __restrict__ b_nz,
    const double* __restrict__ exp_lut,
    const int n_a,
    const int n_b,
    const int lut_len,
    double* __restrict__ out
) {
    __shared__ unsigned long long s_a[GRAM_TILE];
    __shared__ unsigned long long s_an[GRAM_TILE];
    __shared__ unsigned long long s_b[GRAM_TILE];
    __shared__ unsigned long long s_bn[GRAM_TILE];
    __shared__ double s_lut[65];

    int tid = threadIdx.y * GRAM_TILE + threadIdx.x;
    if (tid < lut_len) s_lut[tid] = exp_lut[tid];

    int row = blockIdx.y * GRAM_TILE + threadIdx.y;
    int col = blockIdx.x * GRAM_TILE + threadIdx.x;
    if (threadIdx.x == 0 && row < n_a) {
        s_a[threadIdx.y] = a_packed[row];
        s_an[threadIdx.y] = a_nz[row];
    }
    if (threadIdx.y == 0 && col < n_b) {
        s_b[threadIdx.x] = b_packed[col];
        s_bn[threadIdx.x] = b_nz[col];
    }
    __syncthreads();

    if (row < n_a && col < n_b) {
        unsigned long long diff = s_a[threadIdx.y] ^ s_b[threadIdx.x];
        unsigned long long mm = (diff | (diff >> 1)) & MASK_EVEN;
        int d2 = __popcll(mm | ((mm & s_an[threadIdx.y] & s_bn[threadIdx.x]) << 1));
        out[(size_t)row * (size_t)n_b + (size_t)col] = s_lut[d2];
    }
}

extern "C" __global__ void harpe_onehot_multi_w8_f64(
    const unsigned long long* __restrict__ q_packed,
    const unsigned long long* __restrict__ sv_soa,
    const double* __restrict__ dual_coef,
    const double* __restrict__ exp_lut_h,
    const int n_q,
    const int n_sv,
    const int n_words,
    const int lut_len,
    const double intercept,
    double* __restrict__ out
) {
    __shared__ unsigned long long s_sv[8 * MULTI_TILE];
    __shared__ double s_coef[MULTI_TILE];
    __shared__ double s_lut[257];

    for (int t = threadIdx.x; t < lut_len; t += MULTI_TILE) {
        s_lut[t] = exp_lut_h[t];
    }
    __syncthreads();

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long q_reg[8];
    if (j < n_q) {
        const unsigned long long* q_row = q_packed + (size_t)j * (size_t)n_words;
        for (int w = 0; w < n_words; ++w) q_reg[w] = q_row[w];
    }
    double acc = intercept;

    for (int tile = 0; tile < n_sv; tile += MULTI_TILE) {
        int idx = tile + threadIdx.x;
        if (idx < n_sv) {
            s_coef[threadIdx.x] = dual_coef[idx];
            for (int w = 0; w < n_words; ++w) {
                s_sv[w * MULTI_TILE + threadIdx.x] = sv_soa[(size_t)w * (size_t)n_sv + (size_t)idx];
            }
        }
        __syncthreads();

        if (j < n_q) {
            int limit = (n_sv - tile < MULTI_TILE) ? (n_sv - tile) : MULTI_TILE;
            #pragma unroll 4
            for (int k = 0; k < limit; ++k) {
                int h = 0;
                for (int w = 0; w < n_words; ++w) {
                    unsigned long long d = q_reg[w] ^ s_sv[w * MULTI_TILE + k];
                    h += __popcll((d | (d >> 1)) & MASK_EVEN);
                }
                acc += s_coef[k] * s_lut[h];
            }
        }
        __syncthreads();
    }
    if (j < n_q) out[j] = acc;
}

extern "C" __global__ void harpe_onehot_multi_f64(
    const unsigned long long* __restrict__ q_packed,
    const unsigned long long* __restrict__ sv_soa,
    const double* __restrict__ dual_coef,
    const double* __restrict__ exp_lut_h,
    const int n_q,
    const int n_sv,
    const int n_words,
    const double intercept,
    double* __restrict__ out
) {
    __shared__ double s_coef[MULTI_TILE];
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    double acc = intercept;
    const unsigned long long* q_row = (j < n_q) ? (q_packed + (size_t)j * (size_t)n_words) : nullptr;

    for (int tile = 0; tile < n_sv; tile += MULTI_TILE) {
        int idx = tile + threadIdx.x;
        if (idx < n_sv) s_coef[threadIdx.x] = dual_coef[idx];
        __syncthreads();

        if (j < n_q) {
            int limit = (n_sv - tile < MULTI_TILE) ? (n_sv - tile) : MULTI_TILE;
            for (int k = 0; k < limit; ++k) {
                int sv_idx = tile + k;
                int h = 0;
                for (int w = 0; w < n_words; ++w) {
                    unsigned long long d = q_row[w] ^ sv_soa[(size_t)w * (size_t)n_sv + (size_t)sv_idx];
                    h += __popcll((d | (d >> 1)) & MASK_EVEN);
                }
                acc += s_coef[k] * exp_lut_h[h];
            }
        }
        __syncthreads();
    }
    if (j < n_q) out[j] = acc;
}

extern "C" __global__ void harpe_rtreatment_multi_w8_f64(
    const unsigned long long* __restrict__ q_packed,
    const unsigned long long* __restrict__ q_nz,
    const unsigned long long* __restrict__ sv_soa,
    const double* __restrict__ dual_coef,
    const double* __restrict__ exp_lut,
    const int n_q,
    const int n_sv,
    const int n_words,
    const int lut_len,
    const double intercept,
    double* __restrict__ out
) {
    __shared__ unsigned long long s_sv[8 * MULTI_TILE];
    __shared__ double s_coef[MULTI_TILE];
    __shared__ double s_lut[513];

    for (int t = threadIdx.x; t < lut_len; t += MULTI_TILE) {
        s_lut[t] = exp_lut[t];
    }
    __syncthreads();

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long q_reg[8];
    unsigned long long qn_reg[8];
    if (j < n_q) {
        const unsigned long long* q_row = q_packed + (size_t)j * (size_t)n_words;
        const unsigned long long* qn_row = q_nz + (size_t)j * (size_t)n_words;
        for (int w = 0; w < n_words; ++w) {
            q_reg[w] = q_row[w];
            qn_reg[w] = qn_row[w];
        }
    }
    double acc = intercept;

    for (int tile = 0; tile < n_sv; tile += MULTI_TILE) {
        int idx = tile + threadIdx.x;
        if (idx < n_sv) {
            s_coef[threadIdx.x] = dual_coef[idx];
            for (int w = 0; w < n_words; ++w) {
                s_sv[w * MULTI_TILE + threadIdx.x] = sv_soa[(size_t)w * (size_t)n_sv + (size_t)idx];
            }
        }
        __syncthreads();

        if (j < n_q) {
            int limit = (n_sv - tile < MULTI_TILE) ? (n_sv - tile) : MULTI_TILE;
            #pragma unroll 4
            for (int k = 0; k < limit; ++k) {
                unsigned long long sv0 = s_sv[k];
                unsigned long long sn0 = ((sv0 | (sv0 >> 1)) & MASK_EVEN) | 1ULL;
                unsigned long long d0 = q_reg[0] ^ sv0;
                unsigned long long m0 = (d0 | (d0 >> 1)) & MASK_EVEN;
                int d2 = __popcll(m0 | ((m0 & qn_reg[0] & sn0) << 1));
                for (int w = 1; w < n_words; ++w) {
                    unsigned long long sv = s_sv[w * MULTI_TILE + k];
                    unsigned long long sn = (sv | (sv >> 1)) & MASK_EVEN;
                    unsigned long long d = q_reg[w] ^ sv;
                    unsigned long long mm = (d | (d >> 1)) & MASK_EVEN;
                    d2 += __popcll(mm | ((mm & qn_reg[w] & sn) << 1));
                }
                acc += s_coef[k] * s_lut[d2];
            }
        }
        __syncthreads();
    }
    if (j < n_q) out[j] = acc;
}

extern "C" __global__ void harpe_rtreatment_multi_f64(
    const unsigned long long* __restrict__ q_packed,
    const unsigned long long* __restrict__ q_nz,
    const unsigned long long* __restrict__ sv_soa,
    const double* __restrict__ dual_coef,
    const double* __restrict__ exp_lut,
    const int n_q,
    const int n_sv,
    const int n_words,
    const double intercept,
    double* __restrict__ out
) {
    __shared__ double s_coef[MULTI_TILE];
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    double acc = intercept;
    const unsigned long long* q_row = (j < n_q) ? (q_packed + (size_t)j * (size_t)n_words) : nullptr;
    const unsigned long long* qn_row = (j < n_q) ? (q_nz + (size_t)j * (size_t)n_words) : nullptr;

    for (int tile = 0; tile < n_sv; tile += MULTI_TILE) {
        int idx = tile + threadIdx.x;
        if (idx < n_sv) s_coef[threadIdx.x] = dual_coef[idx];
        __syncthreads();

        if (j < n_q) {
            int limit = (n_sv - tile < MULTI_TILE) ? (n_sv - tile) : MULTI_TILE;
            for (int k = 0; k < limit; ++k) {
                int sv_idx = tile + k;
                unsigned long long sv0 = sv_soa[(size_t)sv_idx];
                unsigned long long sn0 = ((sv0 | (sv0 >> 1)) & MASK_EVEN) | 1ULL;
                unsigned long long d0 = q_row[0] ^ sv0;
                unsigned long long m0 = (d0 | (d0 >> 1)) & MASK_EVEN;
                int d2 = __popcll(m0 | ((m0 & qn_row[0] & sn0) << 1));
                for (int w = 1; w < n_words; ++w) {
                    unsigned long long sv = sv_soa[(size_t)w * (size_t)n_sv + (size_t)sv_idx];
                    unsigned long long sn = (sv | (sv >> 1)) & MASK_EVEN;
                    unsigned long long d = q_row[w] ^ sv;
                    unsigned long long mm = (d | (d >> 1)) & MASK_EVEN;
                    d2 += __popcll(mm | ((mm & qn_row[w] & sn) << 1));
                }
                acc += s_coef[k] * exp_lut[d2];
            }
        }
        __syncthreads();
    }
    if (j < n_q) out[j] = acc;
}

extern "C" __global__ void harpe_onehot_multi_w8_df32(
    const unsigned long long* __restrict__ q_packed,
    const unsigned long long* __restrict__ sv_soa,
    const float* __restrict__ coef_hi,
    const float* __restrict__ coef_lo,
    const float* __restrict__ lut_hi,
    const float* __restrict__ lut_lo,
    const int n_q,
    const int n_sv,
    const int n_words,
    const int lut_len,
    const double intercept,
    double* __restrict__ out
) {
    __shared__ unsigned long long s_sv[8 * MULTI_TILE];
    __shared__ float s_chi[MULTI_TILE];
    __shared__ float s_clo[MULTI_TILE];
    __shared__ float s_lhi[257];
    __shared__ float s_llo[257];

    for (int t = threadIdx.x; t < lut_len; t += MULTI_TILE) {
        s_lhi[t] = lut_hi[t];
        s_llo[t] = lut_lo[t];
    }
    __syncthreads();

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long q_reg[8];
    if (j < n_q) {
        const unsigned long long* q_row = q_packed + (size_t)j * (size_t)n_words;
        for (int w = 0; w < n_words; ++w) q_reg[w] = q_row[w];
    }
    float acc_hi = 0.0f, acc_lo = 0.0f;

    for (int tile = 0; tile < n_sv; tile += MULTI_TILE) {
        int idx = tile + threadIdx.x;
        if (idx < n_sv) {
            s_chi[threadIdx.x] = coef_hi[idx];
            s_clo[threadIdx.x] = coef_lo[idx];
            for (int w = 0; w < n_words; ++w) {
                s_sv[w * MULTI_TILE + threadIdx.x] = sv_soa[(size_t)w * (size_t)n_sv + (size_t)idx];
            }
        }
        __syncthreads();

        if (j < n_q) {
            int limit = (n_sv - tile < MULTI_TILE) ? (n_sv - tile) : MULTI_TILE;
            #pragma unroll 4
            for (int k = 0; k < limit; ++k) {
                int h = 0;
                for (int w = 0; w < n_words; ++w) {
                    unsigned long long d = q_reg[w] ^ s_sv[w * MULTI_TILE + k];
                    h += __popcll((d | (d >> 1)) & MASK_EVEN);
                }
                df_fma_acc(acc_hi, acc_lo, s_chi[k], s_clo[k], s_lhi[h], s_llo[h]);
            }
        }
        __syncthreads();
    }
    if (j < n_q) out[j] = intercept + (double)acc_hi + (double)acc_lo;
}

extern "C" __global__ void harpe_onehot_multi_w4_df32_q2(
    const unsigned long long* __restrict__ q_packed,
    const unsigned long long* __restrict__ sv_soa,
    const float* __restrict__ coef_hi,
    const float* __restrict__ coef_lo,
    const float* __restrict__ lut_hi,
    const float* __restrict__ lut_lo,
    const int n_q,
    const int n_sv,
    const int n_words,
    const int lut_len,
    const double intercept,
    double* __restrict__ out
) {
    __shared__ unsigned long long s_sv[4 * MULTI_TILE];
    __shared__ float s_chi[MULTI_TILE];
    __shared__ float s_clo[MULTI_TILE];
    __shared__ float s_lhi[129];
    __shared__ float s_llo[129];

    for (int t = threadIdx.x; t < lut_len; t += MULTI_TILE) {
        s_lhi[t] = lut_hi[t];
        s_llo[t] = lut_lo[t];
    }
    __syncthreads();

    int j0 = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    int j1 = j0 + 1;
    unsigned long long q0[4], q1[4];
    if (j0 < n_q) {
        const unsigned long long* r0 = q_packed + (size_t)j0 * (size_t)n_words;
        for (int w = 0; w < n_words; ++w) q0[w] = r0[w];
    }
    if (j1 < n_q) {
        const unsigned long long* r1 = q_packed + (size_t)j1 * (size_t)n_words;
        for (int w = 0; w < n_words; ++w) q1[w] = r1[w];
    } else {
        for (int w = 0; w < n_words; ++w) q1[w] = 0ULL;
    }

    float a0h = 0.0f, a0l = 0.0f;
    float a1h = 0.0f, a1l = 0.0f;

    for (int tile = 0; tile < n_sv; tile += MULTI_TILE) {
        int idx = tile + threadIdx.x;
        if (idx < n_sv) {
            s_chi[threadIdx.x] = coef_hi[idx];
            s_clo[threadIdx.x] = coef_lo[idx];
            for (int w = 0; w < n_words; ++w) {
                s_sv[w * MULTI_TILE + threadIdx.x] = sv_soa[(size_t)w * (size_t)n_sv + (size_t)idx];
            }
        }
        __syncthreads();

        if (j0 < n_q) {
            int limit = (n_sv - tile < MULTI_TILE) ? (n_sv - tile) : MULTI_TILE;
            #pragma unroll 4
            for (int k = 0; k < limit; ++k) {
                float chi = s_chi[k], clo = s_clo[k];
                int h0 = 0, h1 = 0;
                for (int w = 0; w < n_words; ++w) {
                    unsigned long long sv = s_sv[w * MULTI_TILE + k];
                    unsigned long long d0 = q0[w] ^ sv;
                    h0 += __popcll((d0 | (d0 >> 1)) & MASK_EVEN);
                    unsigned long long d1 = q1[w] ^ sv;
                    h1 += __popcll((d1 | (d1 >> 1)) & MASK_EVEN);
                }
                df_fma_acc(a0h, a0l, chi, clo, s_lhi[h0], s_llo[h0]);
                df_fma_acc(a1h, a1l, chi, clo, s_lhi[h1], s_llo[h1]);
            }
        }
        __syncthreads();
    }
    if (j0 < n_q) out[j0] = intercept + (double)a0h + (double)a0l;
    if (j1 < n_q) out[j1] = intercept + (double)a1h + (double)a1l;
}

extern "C" __global__ void harpe_onehot_multi_df32(
    const unsigned long long* __restrict__ q_packed,
    const unsigned long long* __restrict__ sv_soa,
    const float* __restrict__ coef_hi,
    const float* __restrict__ coef_lo,
    const float* __restrict__ lut_hi,
    const float* __restrict__ lut_lo,
    const int n_q,
    const int n_sv,
    const int n_words,
    const double intercept,
    double* __restrict__ out
) {
    __shared__ float s_chi[MULTI_TILE];
    __shared__ float s_clo[MULTI_TILE];
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    float acc_hi = 0.0f, acc_lo = 0.0f;
    const unsigned long long* q_row = (j < n_q) ? (q_packed + (size_t)j * (size_t)n_words) : nullptr;

    for (int tile = 0; tile < n_sv; tile += MULTI_TILE) {
        int idx = tile + threadIdx.x;
        if (idx < n_sv) {
            s_chi[threadIdx.x] = coef_hi[idx];
            s_clo[threadIdx.x] = coef_lo[idx];
        }
        __syncthreads();

        if (j < n_q) {
            int limit = (n_sv - tile < MULTI_TILE) ? (n_sv - tile) : MULTI_TILE;
            for (int k = 0; k < limit; ++k) {
                int sv_idx = tile + k;
                int h = 0;
                for (int w = 0; w < n_words; ++w) {
                    unsigned long long d = q_row[w] ^ sv_soa[(size_t)w * (size_t)n_sv + (size_t)sv_idx];
                    h += __popcll((d | (d >> 1)) & MASK_EVEN);
                }
                df_fma_acc(acc_hi, acc_lo, s_chi[k], s_clo[k], lut_hi[h], lut_lo[h]);
            }
        }
        __syncthreads();
    }
    if (j < n_q) out[j] = intercept + (double)acc_hi + (double)acc_lo;
}

extern "C" __global__ void harpe_rtreatment_multi_w8_df32(
    const unsigned long long* __restrict__ q_packed,
    const unsigned long long* __restrict__ q_nz,
    const unsigned long long* __restrict__ sv_soa,
    const float* __restrict__ coef_hi,
    const float* __restrict__ coef_lo,
    const float* __restrict__ lut_hi,
    const float* __restrict__ lut_lo,
    const int n_q,
    const int n_sv,
    const int n_words,
    const int lut_len,
    const double intercept,
    double* __restrict__ out
) {
    __shared__ unsigned long long s_sv[8 * MULTI_TILE];
    __shared__ float s_chi[MULTI_TILE];
    __shared__ float s_clo[MULTI_TILE];
    __shared__ float s_lhi[513];
    __shared__ float s_llo[513];

    for (int t = threadIdx.x; t < lut_len; t += MULTI_TILE) {
        s_lhi[t] = lut_hi[t];
        s_llo[t] = lut_lo[t];
    }
    __syncthreads();

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long q_reg[8], qn_reg[8];
    if (j < n_q) {
        const unsigned long long* q_row = q_packed + (size_t)j * (size_t)n_words;
        const unsigned long long* qn_row = q_nz + (size_t)j * (size_t)n_words;
        for (int w = 0; w < n_words; ++w) {
            q_reg[w] = q_row[w];
            qn_reg[w] = qn_row[w];
        }
    }
    float acc_hi = 0.0f, acc_lo = 0.0f;

    for (int tile = 0; tile < n_sv; tile += MULTI_TILE) {
        int idx = tile + threadIdx.x;
        if (idx < n_sv) {
            s_chi[threadIdx.x] = coef_hi[idx];
            s_clo[threadIdx.x] = coef_lo[idx];
            for (int w = 0; w < n_words; ++w) {
                s_sv[w * MULTI_TILE + threadIdx.x] = sv_soa[(size_t)w * (size_t)n_sv + (size_t)idx];
            }
        }
        __syncthreads();

        if (j < n_q) {
            int limit = (n_sv - tile < MULTI_TILE) ? (n_sv - tile) : MULTI_TILE;
            #pragma unroll 4
            for (int k = 0; k < limit; ++k) {
                unsigned long long sv0 = s_sv[k];
                unsigned long long sn0 = ((sv0 | (sv0 >> 1)) & MASK_EVEN) | 1ULL;
                unsigned long long d0 = q_reg[0] ^ sv0;
                unsigned long long m0 = (d0 | (d0 >> 1)) & MASK_EVEN;
                int d2 = __popcll(m0 | ((m0 & qn_reg[0] & sn0) << 1));
                for (int w = 1; w < n_words; ++w) {
                    unsigned long long sv = s_sv[w * MULTI_TILE + k];
                    unsigned long long sn = (sv | (sv >> 1)) & MASK_EVEN;
                    unsigned long long d = q_reg[w] ^ sv;
                    unsigned long long mm = (d | (d >> 1)) & MASK_EVEN;
                    d2 += __popcll(mm | ((mm & qn_reg[w] & sn) << 1));
                }
                df_fma_acc(acc_hi, acc_lo, s_chi[k], s_clo[k], s_lhi[d2], s_llo[d2]);
            }
        }
        __syncthreads();
    }
    if (j < n_q) out[j] = intercept + (double)acc_hi + (double)acc_lo;
}

extern "C" __global__ void harpe_rtreatment_multi_df32(
    const unsigned long long* __restrict__ q_packed,
    const unsigned long long* __restrict__ q_nz,
    const unsigned long long* __restrict__ sv_soa,
    const float* __restrict__ coef_hi,
    const float* __restrict__ coef_lo,
    const float* __restrict__ lut_hi,
    const float* __restrict__ lut_lo,
    const int n_q,
    const int n_sv,
    const int n_words,
    const double intercept,
    double* __restrict__ out
) {
    __shared__ float s_chi[MULTI_TILE];
    __shared__ float s_clo[MULTI_TILE];
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    float acc_hi = 0.0f, acc_lo = 0.0f;
    const unsigned long long* q_row = (j < n_q) ? (q_packed + (size_t)j * (size_t)n_words) : nullptr;
    const unsigned long long* qn_row = (j < n_q) ? (q_nz + (size_t)j * (size_t)n_words) : nullptr;

    for (int tile = 0; tile < n_sv; tile += MULTI_TILE) {
        int idx = tile + threadIdx.x;
        if (idx < n_sv) {
            s_chi[threadIdx.x] = coef_hi[idx];
            s_clo[threadIdx.x] = coef_lo[idx];
        }
        __syncthreads();

        if (j < n_q) {
            int limit = (n_sv - tile < MULTI_TILE) ? (n_sv - tile) : MULTI_TILE;
            for (int k = 0; k < limit; ++k) {
                int sv_idx = tile + k;
                unsigned long long sv0 = sv_soa[(size_t)sv_idx];
                unsigned long long sn0 = ((sv0 | (sv0 >> 1)) & MASK_EVEN) | 1ULL;
                unsigned long long d0 = q_row[0] ^ sv0;
                unsigned long long m0 = (d0 | (d0 >> 1)) & MASK_EVEN;
                int d2 = __popcll(m0 | ((m0 & qn_row[0] & sn0) << 1));
                for (int w = 1; w < n_words; ++w) {
                    unsigned long long sv = sv_soa[(size_t)w * (size_t)n_sv + (size_t)sv_idx];
                    unsigned long long sn = (sv | (sv >> 1)) & MASK_EVEN;
                    unsigned long long d = q_row[w] ^ sv;
                    unsigned long long mm = (d | (d >> 1)) & MASK_EVEN;
                    d2 += __popcll(mm | ((mm & qn_row[w] & sn) << 1));
                }
                df_fma_acc(acc_hi, acc_lo, s_chi[k], s_clo[k], lut_hi[d2], lut_lo[d2]);
            }
        }
        __syncthreads();
    }
    if (j < n_q) out[j] = intercept + (double)acc_hi + (double)acc_lo;
}

extern "C" __global__ void harpe_gram_onehot_multi_f64(
    const unsigned long long* __restrict__ a_packed,
    const unsigned long long* __restrict__ b_packed,
    const double* __restrict__ exp_lut_h,
    const int n_a,
    const int n_b,
    const int n_words,
    double* __restrict__ out
) {
    int col = blockIdx.x * GRAM_TILE + threadIdx.x;
    int row = blockIdx.y * GRAM_TILE + threadIdx.y;
    if (row < n_a && col < n_b) {
        const unsigned long long* a_row = a_packed + (size_t)row * (size_t)n_words;
        const unsigned long long* b_row = b_packed + (size_t)col * (size_t)n_words;
        int h = 0;
        for (int w = 0; w < n_words; ++w) {
            unsigned long long d = a_row[w] ^ b_row[w];
            h += __popcll((d | (d >> 1)) & MASK_EVEN);
        }
        out[(size_t)row * (size_t)n_b + (size_t)col] = exp_lut_h[h];
    }
}

extern "C" __global__ void harpe_gram_rtreatment_multi_f64(
    const unsigned long long* __restrict__ a_packed,
    const unsigned long long* __restrict__ a_nz,
    const unsigned long long* __restrict__ b_packed,
    const unsigned long long* __restrict__ b_nz,
    const double* __restrict__ exp_lut,
    const int n_a,
    const int n_b,
    const int n_words,
    double* __restrict__ out
) {
    int col = blockIdx.x * GRAM_TILE + threadIdx.x;
    int row = blockIdx.y * GRAM_TILE + threadIdx.y;
    if (row < n_a && col < n_b) {
        const unsigned long long* a_row = a_packed + (size_t)row * (size_t)n_words;
        const unsigned long long* an_row = a_nz + (size_t)row * (size_t)n_words;
        const unsigned long long* b_row = b_packed + (size_t)col * (size_t)n_words;
        const unsigned long long* bn_row = b_nz + (size_t)col * (size_t)n_words;
        int d2 = 0;
        for (int w = 0; w < n_words; ++w) {
            unsigned long long d = a_row[w] ^ b_row[w];
            unsigned long long mm = (d | (d >> 1)) & MASK_EVEN;
            d2 += __popcll(mm | ((mm & an_row[w] & bn_row[w]) << 1));
        }
        out[(size_t)row * (size_t)n_b + (size_t)col] = exp_lut[d2];
    }
}
"""

_COMPILED_MODULES: dict[int, object] = {}
_COMPILED_KERNELS: dict[tuple[int, str], object] = {}


def _get_kernel(name: str):
    dev_id = int(cp.cuda.Device().id)
    key = (dev_id, name)
    if key not in _COMPILED_KERNELS:
        mod = _COMPILED_MODULES.get(dev_id)
        if mod is None:
            mod = cp.RawModule(code=_CUDA_SOURCE)
            _COMPILED_MODULES[dev_id] = mod
        _COMPILED_KERNELS[key] = mod.get_function(name)
    return _COMPILED_KERNELS[key]


def _split_double_float(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f64 = np.asarray(arr, dtype=np.float64)
    hi = f64.astype(np.float32)
    lo = (f64 - hi.astype(np.float64)).astype(np.float32)
    return hi, lo


def rbf_gram_cupy(
    d_a_packed,
    d_b_packed,
    seq_len: int,
    gamma: float,
    encoding: EncodingType,
    *,
    d_a_nz=None,
    d_b_nz=None,
    d_lut=None,
):
    """Compute an exact RBF kernel matrix ``float64[n_a, n_b]`` on GPU from 2-bit packed uint64."""
    if not _HAS_CUPY:  # pragma: no cover
        raise ImportError("CuPy is required for rbf_gram_cupy.")
    n_a = int(d_a_packed.shape[0])
    n_b = int(d_b_packed.shape[0])
    is_multi = d_a_packed.ndim == 2
    out = cp.empty((n_a, n_b), dtype=cp.float64)
    grid = ((n_b + _GRAM_TILE - 1) // _GRAM_TILE, (n_a + _GRAM_TILE - 1) // _GRAM_TILE)
    block = (_GRAM_TILE, _GRAM_TILE)

    if encoding == "onehot":
        if d_lut is None:
            lut = np.exp(-2.0 * gamma * np.arange(seq_len + 1, dtype=np.float64))
            d_lut = cp.asarray(lut, dtype=cp.float64)
        if is_multi:
            n_words = int(d_a_packed.shape[1])
            kernel = _get_kernel("harpe_gram_onehot_multi_f64")
            kernel(
                grid,
                block,
                (d_a_packed, d_b_packed, d_lut, np.int32(n_a), np.int32(n_b), np.int32(n_words), out),
            )
        else:
            kernel = _get_kernel("harpe_gram_onehot_f64")
            kernel(
                grid,
                block,
                (d_a_packed, d_b_packed, d_lut, np.int32(n_a), np.int32(n_b), np.int32(d_lut.shape[0]), out),
            )
        return out

    if encoding == "r_treatment":
        mask_even = cp.uint64(0x5555555555555555)
        one = cp.uint64(1)
        if is_multi:
            n_words = int(d_a_packed.shape[1])
            if d_a_nz is None:
                d_a_nz = (d_a_packed | (d_a_packed >> one)) & mask_even
                if n_a > 0 and n_words > 0:
                    d_a_nz[:, 0] |= one
            if d_b_nz is None:
                d_b_nz = (d_b_packed | (d_b_packed >> one)) & mask_even
                if n_b > 0 and n_words > 0:
                    d_b_nz[:, 0] |= one
            if d_lut is None:
                d_lut = cp.asarray(build_exp_lut(gamma, seq_len, dtype=np.float64), dtype=cp.float64)
            kernel = _get_kernel("harpe_gram_rtreatment_multi_f64")
            kernel(
                grid,
                block,
                (
                    d_a_packed,
                    d_a_nz,
                    d_b_packed,
                    d_b_nz,
                    d_lut,
                    np.int32(n_a),
                    np.int32(n_b),
                    np.int32(n_words),
                    out,
                ),
            )
            return out
        if d_a_nz is None:
            d_a_nz = ((d_a_packed | (d_a_packed >> one)) & mask_even) | one
        if d_b_nz is None:
            d_b_nz = ((d_b_packed | (d_b_packed >> one)) & mask_even) | one
        if d_lut is None:
            d_lut = cp.asarray(build_exp_lut(gamma, seq_len, dtype=np.float64), dtype=cp.float64)
        kernel = _get_kernel("harpe_gram_rtreatment_f64")
        kernel(
            grid,
            block,
            (
                d_a_packed,
                d_a_nz,
                d_b_packed,
                d_b_nz,
                d_lut,
                np.int32(n_a),
                np.int32(n_b),
                np.int32(d_lut.shape[0]),
                out,
            ),
        )
        return out

    raise ValueError(f"Unsupported encoding: {encoding!r}")


def get_gpu_sv_coef_f64(
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    seq_len: int,
    gpu_cache: dict | None = None,
):
    """Fetch or cache device-resident ``(d_sv_u64, d_coef_f64)`` shared across predict and explain."""
    if not _HAS_CUPY:  # pragma: no cover
        raise ImportError("CuPy is required for GPU caching.")
    dev_id = int(cp.cuda.Device().id)
    shared_key = (dev_id, "sv_coef_f64")
    if gpu_cache is not None and shared_key in gpu_cache:
        return gpu_cache[shared_key]
    sv_host = np.ascontiguousarray(sv_packed.T) if seq_len > 32 else sv_packed
    pair = (
        cp.asarray(sv_host, dtype=cp.uint64),
        cp.asarray(dual_coef, dtype=cp.float64),
    )
    if gpu_cache is not None:
        gpu_cache[shared_key] = pair
    return pair


def predict_cupy(
    query_codes: np.ndarray | None,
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
    q_packed: np.ndarray | None = None,
    gpu_cache: dict | None = None,
    batch_size: int = 262144,
    seq_len: int | None = None,
) -> np.ndarray:
    """Evaluate exact RBF SVR scores on an NVIDIA GPU using CuPy RawKernels.

    - ``dtype=float64``: accumulates in native ``double`` for bit-exact equivalence
      with LIBSVM/e1071/sklearn.
    - ``dtype=float32``: accumulates with double-float ``(hi, lo)`` FP32 error-free
      transformations (~48-bit mantissa precision), achieving higher throughput on
      consumer GPUs while preventing catastrophic cancellation even on ``C=100``
      models where ``sum(|dual_coef|) > 1e7``.
    """
    if not _HAS_CUPY:  # pragma: no cover
        raise ImportError(
            "CuPy is required for backend='cupy'. Install with `pip install harpe-svr[gpu]`."
        )

    if query_codes is not None:
        n_queries, eff_seq_len = int(query_codes.shape[0]), int(query_codes.shape[1])
    elif q_packed is not None:
        n_queries = int(q_packed.shape[0])
        eff_seq_len = int(seq_len) if seq_len is not None else int(sv_codes.shape[1])
    else:
        raise ValueError("Either query_codes or q_packed must be provided.")
    seq_len = eff_seq_len
    out_dtype = np.dtype(dtype)
    if n_queries == 0:
        return np.empty((0,), dtype=out_dtype)

    _ = sv_nz  # Derived on-the-fly in registers inside CUDA kernel
    is_multi = seq_len > 32
    if sv_packed is None:
        sv_packed = pack_2bit_multi(sv_codes) if is_multi else pack_2bit(sv_codes)

    use_df32 = out_dtype == np.float32
    use_u32 = (not is_multi) and use_df32 and encoding == "onehot" and seq_len <= 16
    if is_multi:
        mode_tag = "multi_df32" if use_df32 else "multi_f64"
    else:
        mode_tag = "df32_u32" if use_u32 else ("df32" if use_df32 else "f64")
    dev_id = int(cp.cuda.Device().id)
    cache_key = (dev_id, encoding, mode_tag)

    if gpu_cache is not None and cache_key in gpu_cache:
        cached = gpu_cache[cache_key]
    else:
        if encoding == "onehot":
            lut64 = np.exp(-2.0 * gamma * np.arange(seq_len + 1, dtype=np.float64))
        elif encoding == "r_treatment":
            lut64 = build_exp_lut(gamma, seq_len, dtype=np.float64)
        else:
            raise ValueError(f"Unsupported encoding: {encoding!r}")

        if use_df32:
            shared_key = (dev_id, "sv_coef_f64")
            if (not use_u32) and gpu_cache is not None and shared_key in gpu_cache:
                d_sv = gpu_cache[shared_key][0]
            else:
                sv_host = np.ascontiguousarray(sv_packed.T) if is_multi else sv_packed
                d_sv = cp.asarray(sv_host.astype(np.uint32) if use_u32 else sv_host)
            c_hi, c_lo = _split_double_float(dual_coef)
            l_hi, l_lo = _split_double_float(lut64)
            cached = (
                d_sv,
                cp.asarray(c_hi, dtype=cp.float32),
                cp.asarray(c_lo, dtype=cp.float32),
                cp.asarray(l_hi, dtype=cp.float32),
                cp.asarray(l_lo, dtype=cp.float32),
            )
        else:
            d_sv, d_coef = get_gpu_sv_coef_f64(sv_packed, dual_coef, seq_len, gpu_cache)
            cached = (
                d_sv,
                d_coef,
                cp.asarray(lut64, dtype=cp.float64),
            )
        if gpu_cache is not None:
            gpu_cache[cache_key] = cached

    n_sv = int(sv_packed.shape[0])
    lut_len = int(cached[-1].shape[0])
    if is_multi:
        q_packed_host = pack_2bit_multi(query_codes) if q_packed is None else q_packed
        q_nz_host = (
            pack_nonzero_mask_multi(q_packed_host, "r_treatment")
            if encoding == "r_treatment"
            else None
        )
        n_words = int(sv_packed.shape[1])
        preds = np.empty(n_queries, dtype=np.float64)
        scalar_intercept = np.float64(intercept)
        if use_df32:
            d_sv, d_chi, d_clo, d_lhi, d_llo = cached
            use_fast_w8 = n_words <= 8
            use_q2 = encoding == "onehot" and n_words <= 4 and n_queries >= 20_000
            if use_q2:
                kernel = _get_kernel("harpe_onehot_multi_w4_df32_q2")
            elif use_fast_w8:
                kernel = _get_kernel(
                    "harpe_onehot_multi_w8_df32"
                    if encoding == "onehot"
                    else "harpe_rtreatment_multi_w8_df32"
                )
            else:
                kernel = _get_kernel(
                    "harpe_onehot_multi_df32"
                    if encoding == "onehot"
                    else "harpe_rtreatment_multi_df32"
                )
            for start in range(0, n_queries, batch_size):
                end = min(start + batch_size, n_queries)
                b_n = end - start
                d_q = cp.asarray(q_packed_host[start:end], dtype=cp.uint64)
                d_out = cp.empty(b_n, dtype=cp.float64)
                n_threads = (b_n + 1) // 2 if use_q2 else b_n
                grid = ((n_threads + _MULTI_TILE - 1) // _MULTI_TILE,)
                block = (_MULTI_TILE,)
                if encoding == "onehot":
                    args = (
                        (
                            d_q,
                            d_sv,
                            d_chi,
                            d_clo,
                            d_lhi,
                            d_llo,
                            np.int32(b_n),
                            np.int32(n_sv),
                            np.int32(n_words),
                            np.int32(lut_len),
                            scalar_intercept,
                            d_out,
                        )
                        if use_fast_w8
                        else (
                            d_q,
                            d_sv,
                            d_chi,
                            d_clo,
                            d_lhi,
                            d_llo,
                            np.int32(b_n),
                            np.int32(n_sv),
                            np.int32(n_words),
                            scalar_intercept,
                            d_out,
                        )
                    )
                    kernel(grid, block, args)
                else:
                    d_q_nz = cp.asarray(q_nz_host[start:end], dtype=cp.uint64)
                    args = (
                        (
                            d_q,
                            d_q_nz,
                            d_sv,
                            d_chi,
                            d_clo,
                            d_lhi,
                            d_llo,
                            np.int32(b_n),
                            np.int32(n_sv),
                            np.int32(n_words),
                            np.int32(lut_len),
                            scalar_intercept,
                            d_out,
                        )
                        if use_fast_w8
                        else (
                            d_q,
                            d_q_nz,
                            d_sv,
                            d_chi,
                            d_clo,
                            d_lhi,
                            d_llo,
                            np.int32(b_n),
                            np.int32(n_sv),
                            np.int32(n_words),
                            scalar_intercept,
                            d_out,
                        )
                    )
                    kernel(grid, block, args)
                preds[start:end] = cp.asnumpy(d_out)
        else:
            d_sv, d_coef, d_lut = cached
            use_fast_w8 = n_words <= 8
            if use_fast_w8:
                kernel = _get_kernel(
                    "harpe_onehot_multi_w8_f64"
                    if encoding == "onehot"
                    else "harpe_rtreatment_multi_w8_f64"
                )
            else:
                kernel = _get_kernel(
                    "harpe_onehot_multi_f64"
                    if encoding == "onehot"
                    else "harpe_rtreatment_multi_f64"
                )
            for start in range(0, n_queries, batch_size):
                end = min(start + batch_size, n_queries)
                b_n = end - start
                d_q = cp.asarray(q_packed_host[start:end], dtype=cp.uint64)
                d_out = cp.empty(b_n, dtype=cp.float64)
                grid = ((b_n + _MULTI_TILE - 1) // _MULTI_TILE,)
                block = (_MULTI_TILE,)
                if encoding == "onehot":
                    args = (
                        (
                            d_q,
                            d_sv,
                            d_coef,
                            d_lut,
                            np.int32(b_n),
                            np.int32(n_sv),
                            np.int32(n_words),
                            np.int32(lut_len),
                            scalar_intercept,
                            d_out,
                        )
                        if use_fast_w8
                        else (
                            d_q,
                            d_sv,
                            d_coef,
                            d_lut,
                            np.int32(b_n),
                            np.int32(n_sv),
                            np.int32(n_words),
                            scalar_intercept,
                            d_out,
                        )
                    )
                    kernel(grid, block, args)
                else:
                    d_q_nz = cp.asarray(q_nz_host[start:end], dtype=cp.uint64)
                    args = (
                        (
                            d_q,
                            d_q_nz,
                            d_sv,
                            d_coef,
                            d_lut,
                            np.int32(b_n),
                            np.int32(n_sv),
                            np.int32(n_words),
                            np.int32(lut_len),
                            scalar_intercept,
                            d_out,
                        )
                        if use_fast_w8
                        else (
                            d_q,
                            d_q_nz,
                            d_sv,
                            d_coef,
                            d_lut,
                            np.int32(b_n),
                            np.int32(n_sv),
                            np.int32(n_words),
                            scalar_intercept,
                            d_out,
                        )
                    )
                    kernel(grid, block, args)
                preds[start:end] = cp.asnumpy(d_out)
        if y_scale != 1.0 or y_center != 0.0:
            preds = preds * float(y_scale) + float(y_center)
        return preds.astype(out_dtype, copy=False)

    q_packed_host = pack_2bit(query_codes) if q_packed is None else q_packed
    q_nz_host = (
        pack_nonzero_mask(q_packed_host, "r_treatment") if encoding == "r_treatment" else None
    )

    preds = np.empty(n_queries, dtype=np.float64)
    scalar_intercept = np.float64(intercept)

    if use_df32:
        d_sv, d_chi, d_clo, d_lhi, d_llo = cached
        if use_u32:
            kernel = _get_kernel("harpe_onehot_df32_u32_q4")
            q_per_thread = 4
        elif encoding == "onehot":
            kernel = _get_kernel("harpe_onehot_df32_q2")
            q_per_thread = 2
        else:
            kernel = _get_kernel("harpe_rtreatment_df32_q2")
            q_per_thread = 2

        for start in range(0, n_queries, batch_size):
            end = min(start + batch_size, n_queries)
            b_n = end - start
            q_slice = q_packed_host[start:end]
            d_q = cp.asarray(q_slice.astype(np.uint32) if use_u32 else q_slice)
            d_out = cp.empty(b_n, dtype=cp.float64)
            n_threads = (b_n + q_per_thread - 1) // q_per_thread
            grid = ((n_threads + _TILE_SIZE - 1) // _TILE_SIZE,)
            block = (_TILE_SIZE,)

            if encoding == "onehot":
                kernel(
                    grid,
                    block,
                    (
                        d_q,
                        d_sv,
                        d_chi,
                        d_clo,
                        d_lhi,
                        d_llo,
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
                        d_chi,
                        d_clo,
                        d_lhi,
                        d_llo,
                        np.int32(b_n),
                        np.int32(n_sv),
                        np.int32(lut_len),
                        scalar_intercept,
                        d_out,
                    ),
                )
            preds[start:end] = cp.asnumpy(d_out)
    else:
        d_sv, d_coef, d_lut = cached
        kernel_name = "harpe_onehot_f64" if encoding == "onehot" else "harpe_rtreatment_f64"
        kernel = _get_kernel(kernel_name)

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
