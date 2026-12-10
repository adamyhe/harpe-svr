"""Parallel Numba CPU inference backend using bit-packed uint64 POPCNT + exp LUT."""

from __future__ import annotations

import numpy as np

from harpe_svr.encoding import (
    build_exp_lut,
    build_pos_dist_table,
    pack_2bit,
    pack_nonzero_mask,
)
from harpe_svr.registry import EncodingType

try:
    from numba import njit, prange

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False


def numba_available() -> bool:
    """Return True if Numba is installed."""
    return _HAS_NUMBA


if _HAS_NUMBA:

    @njit(inline="always")
    def _popcount_even_u64(x: np.uint64) -> np.int64:
        """Exact popcount for a uint64 where only even bits (0, 2, ..., 62) may be set."""
        x = (x & np.uint64(0x3333333333333333)) + (
            (x >> np.uint64(2)) & np.uint64(0x3333333333333333)
        )
        x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        return np.int64((x * np.uint64(0x0101010101010101)) >> np.uint64(56))

    @njit(parallel=True, cache=True)
    def _score_onehot_packed_f64(
        q_packed: np.ndarray,
        sv_packed: np.ndarray,
        dual_coef: np.ndarray,
        exp_lut_h: np.ndarray,
        intercept: float,
    ) -> np.ndarray:
        n_q = q_packed.shape[0]
        n_sv = sv_packed.shape[0]
        mask_even = np.uint64(0x5555555555555555)
        out = np.empty(n_q, dtype=np.float64)
        for j in prange(n_q):
            q = q_packed[j]
            acc = intercept
            for i in range(n_sv):
                diff = q ^ sv_packed[i]
                mm = (diff | (diff >> np.uint64(1))) & mask_even
                h = _popcount_even_u64(mm)
                acc += dual_coef[i] * exp_lut_h[h]
            out[j] = acc
        return out

    @njit(parallel=True, cache=True)
    def _score_rtreatment_packed_f64(
        q_packed: np.ndarray,
        q_nz: np.ndarray,
        sv_packed: np.ndarray,
        sv_nz: np.ndarray,
        dual_coef: np.ndarray,
        exp_lut: np.ndarray,
        intercept: float,
    ) -> np.ndarray:
        n_q = q_packed.shape[0]
        n_sv = sv_packed.shape[0]
        mask_even = np.uint64(0x5555555555555555)
        out = np.empty(n_q, dtype=np.float64)
        for j in prange(n_q):
            q = q_packed[j]
            qn = q_nz[j]
            acc = intercept
            for i in range(n_sv):
                diff = q ^ sv_packed[i]
                mm = (diff | (diff >> np.uint64(1))) & mask_even
                d2 = _popcount_even_u64(mm) + _popcount_even_u64(mm & qn & sv_nz[i])
                acc += dual_coef[i] * exp_lut[d2]
            out[j] = acc
        return out

    @njit(parallel=True, cache=True)
    def _score_general_uint8_f64(
        q_codes: np.ndarray,
        sv_codes: np.ndarray,
        dual_coef: np.ndarray,
        pos_dist: np.ndarray,
        exp_lut: np.ndarray,
        intercept: float,
    ) -> np.ndarray:
        """Exact fallback for L > 32 using uint8[n_sv, L] + pos_dist[L, 4, 4] + exp_lut."""
        n_q, seq_len = q_codes.shape
        n_sv = sv_codes.shape[0]
        out = np.empty(n_q, dtype=np.float64)
        for j in prange(n_q):
            acc = intercept
            for i in range(n_sv):
                d2 = 0
                for p in range(seq_len):
                    d2 += pos_dist[p, q_codes[j, p], sv_codes[i, p]]
                acc += dual_coef[i] * exp_lut[d2]
            out[j] = acc
        return out


def predict_numba(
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
) -> np.ndarray:
    """Evaluate exact RBF SVR scores with parallel Numba bit-packed POPCNT + LUT kernels.

    Always accumulates in ``float64`` (avoiding catastrophic cancellation on large-C
    HARPE models where ``sum(|dual_coef|) > 1e7``) at full speed, then casts the output
    to ``dtype``.
    """
    if not _HAS_NUMBA:  # pragma: no cover
        raise ImportError("Numba is required for backend='numba'. Install with `pip install numba`.")

    n_queries, seq_len = query_codes.shape
    out_dtype = np.dtype(dtype)
    if n_queries == 0:
        return np.empty((0,), dtype=out_dtype)

    coef_f64 = np.ascontiguousarray(dual_coef, dtype=np.float64)

    if seq_len <= 32:
        q_packed = pack_2bit(query_codes)
        if sv_packed is None:
            sv_packed = pack_2bit(sv_codes)

        if encoding == "onehot":
            exp_lut_h = np.exp(-2.0 * gamma * np.arange(seq_len + 1, dtype=np.float64))
            preds = _score_onehot_packed_f64(
                q_packed, sv_packed, coef_f64, exp_lut_h, float(intercept)
            )
        elif encoding == "r_treatment":
            q_nz = pack_nonzero_mask(q_packed, "r_treatment")
            if sv_nz is None:
                sv_nz = pack_nonzero_mask(sv_packed, "r_treatment")
            exp_lut = build_exp_lut(gamma, seq_len, dtype=np.float64)
            preds = _score_rtreatment_packed_f64(
                q_packed, q_nz, sv_packed, sv_nz, coef_f64, exp_lut, float(intercept)
            )
        else:
            raise ValueError(f"Unsupported encoding: {encoding!r}")
    else:
        pos_dist = build_pos_dist_table(seq_len, encoding)
        exp_lut = build_exp_lut(gamma, seq_len, dtype=np.float64)
        preds = _score_general_uint8_f64(
            np.ascontiguousarray(query_codes, dtype=np.uint8),
            np.ascontiguousarray(sv_codes, dtype=np.uint8),
            coef_f64,
            pos_dist,
            exp_lut,
            float(intercept),
        )

    if y_scale != 1.0 or y_center != 0.0:
        preds = preds * float(y_scale) + float(y_center)
    return preds.astype(out_dtype, copy=False)
