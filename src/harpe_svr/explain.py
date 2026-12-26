"""Single-pass exact ISM and GkmExplain/DeepLIFT attribution for HarpeSVR models.

Both attribution methods exploit the exact additive per-position structure of
HARPE SVR squared Euclidean distances to compute full ``[N, 4, L]`` mutation
deltas (ISM) or hypothetical / importance contribution scores (GkmExplain/DeepLIFT)
in a single pass over the support vectors.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np
from numba import get_num_threads, njit, prange

from harpe_svr.backends.cupy_backend import cupy_available, get_gpu_sv_coef_f64
from harpe_svr.backends.numba_backend import _ctpop_u64
from harpe_svr.encoding import (
    build_exp_lut,
    build_pos_dist_table,
    decode_uint8,
    encode_uint8,
    pack_2bit,
    pack_2bit_multi,
    pack_nonzero_mask,
    pack_nonzero_mask_multi,
)
from harpe_svr.registry import EncodingType

if TYPE_CHECKING:
    from harpe_svr.model import BackendName, HarpeSVR

ExplainMode = Literal["importance", "hypothetical", "both"]
ReferenceMode = Literal["auto", "paired", "broadcast"]
AttrSpace = Literal["output", "linear"]

# Target VRAM budget for intermediate [n_splits, batch, 4, seq_len] float64 GPU buffer.
_GPU_ATTR_BUDGET_BYTES = 128 * 1024 * 1024


def _use_cpu_sv_parallel(n_items: int, n_sv: int, seq_len: int) -> bool:
    return n_items <= 16 and n_sv >= 4096 and n_items * seq_len <= 16384


def _cpu_sv_chunks() -> int:
    return min(64, max(1, int(get_num_threads()) * 2))


def _validate_space(space: str) -> None:
    if space not in ("output", "linear"):
        raise ValueError(f"space must be 'output' or 'linear', got {space!r}.")


def _resolve_attr_batch_size(batch_size: int | None, seq_len: int) -> int:
    if batch_size is not None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size}.")
        return int(batch_size)
    return max(256, _GPU_ATTR_BUDGET_BYTES // max(1, 4 * seq_len * 8))


def _gpu_attr_launch(
    n_items: int, n_sv: int, seq_len: int, n_words: int, is_multi: bool
) -> tuple[tuple[int, ...], tuple[int], int, int]:
    max_splits_mem = max(1, _GPU_ATTR_BUDGET_BYTES // max(1, n_items * 4 * seq_len * 8))
    if is_multi:
        grid_x = (n_items + 127) // 128
        n_splits = min(
            64,
            max_splits_mem,
            max(1, (256 + grid_x * n_words - 1) // (grid_x * n_words)),
            max(1, n_sv // 1024),
        )
        grid: tuple[int, ...] = (grid_x, n_splits, n_words)
        block = (128,)
    else:
        grid_x = (n_items + 255) // 256
        n_splits = min(
            64,
            max_splits_mem,
            max(1, (256 + grid_x - 1) // grid_x),
            max(1, n_sv // 1024),
        )
        grid = (grid_x, n_splits)
        block = (256,)
    sv_per_split = (n_sv + n_splits - 1) // n_splits
    return grid, block, n_splits, sv_per_split


@njit(parallel=True, cache=True)
def _accum_onehot_packed_f64(
    q_packed: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    weight_lut_h: np.ndarray,
    seq_len: int,
) -> np.ndarray:
    """Register-blocked (4 queries/block) accumulator M[j, a, p] for onehot."""
    n_q = q_packed.shape[0]
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    three = np.uint64(3)
    out = np.zeros((n_q, 4, seq_len), dtype=np.float64)

    n_blocks = n_q // 4
    for b in prange(n_blocks):
        j = b * 4
        q0 = q_packed[j]
        q1 = q_packed[j + 1]
        q2 = q_packed[j + 2]
        q3 = q_packed[j + 3]
        buf0 = np.zeros((seq_len, 4), dtype=np.float64)
        buf1 = np.zeros((seq_len, 4), dtype=np.float64)
        buf2 = np.zeros((seq_len, 4), dtype=np.float64)
        buf3 = np.zeros((seq_len, 4), dtype=np.float64)
        for i in range(n_sv):
            sv = sv_packed[i]
            c = dual_coef[i]
            d0 = q0 ^ sv
            w0 = c * weight_lut_h[_ctpop_u64((d0 | (d0 >> one)) & mask_even)]
            d1 = q1 ^ sv
            w1 = c * weight_lut_h[_ctpop_u64((d1 | (d1 >> one)) & mask_even)]
            d2 = q2 ^ sv
            w2 = c * weight_lut_h[_ctpop_u64((d2 | (d2 >> one)) & mask_even)]
            d3 = q3 ^ sv
            w3 = c * weight_lut_h[_ctpop_u64((d3 | (d3 >> one)) & mask_even)]
            tmp = sv
            for p in range(seq_len):
                a = int(tmp & three)
                buf0[p, a] += w0
                buf1[p, a] += w1
                buf2[p, a] += w2
                buf3[p, a] += w3
                tmp >>= np.uint64(2)
        for p in range(seq_len):
            for a in range(4):
                out[j, a, p] = buf0[p, a]
                out[j + 1, a, p] = buf1[p, a]
                out[j + 2, a, p] = buf2[p, a]
                out[j + 3, a, p] = buf3[p, a]

    for j in prange(n_blocks * 4, n_q):
        q = q_packed[j]
        buf = np.zeros((seq_len, 4), dtype=np.float64)
        for i in range(n_sv):
            sv = sv_packed[i]
            d = q ^ sv
            h = _ctpop_u64((d | (d >> one)) & mask_even)
            w = dual_coef[i] * weight_lut_h[h]
            tmp = sv
            for p in range(seq_len):
                buf[p, int(tmp & three)] += w
                tmp >>= np.uint64(2)
        for p in range(seq_len):
            for a in range(4):
                out[j, a, p] = buf[p, a]
    return out


@njit(parallel=True, cache=True)
def _accum_rtreatment_ism_packed_f64(
    q_packed: np.ndarray,
    q_nz: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    exp_lut: np.ndarray,
    seq_len: int,
) -> np.ndarray:
    """Register-blocked (4 queries/block) accumulator M[j, a, p] for r_treatment ISM."""
    n_q = q_packed.shape[0]
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    three = np.uint64(3)
    out = np.zeros((n_q, 4, seq_len), dtype=np.float64)

    n_blocks = n_q // 4
    for b in prange(n_blocks):
        j = b * 4
        q0 = q_packed[j]
        q1 = q_packed[j + 1]
        q2 = q_packed[j + 2]
        q3 = q_packed[j + 3]
        n0 = q_nz[j]
        n1 = q_nz[j + 1]
        n2 = q_nz[j + 2]
        n3 = q_nz[j + 3]
        buf0 = np.zeros((seq_len, 4), dtype=np.float64)
        buf1 = np.zeros((seq_len, 4), dtype=np.float64)
        buf2 = np.zeros((seq_len, 4), dtype=np.float64)
        buf3 = np.zeros((seq_len, 4), dtype=np.float64)
        for i in range(n_sv):
            sv = sv_packed[i]
            sn = ((sv | (sv >> one)) & mask_even) | one
            c = dual_coef[i]
            d0 = q0 ^ sv
            m0 = (d0 | (d0 >> one)) & mask_even
            w0 = c * exp_lut[_ctpop_u64(m0 | ((m0 & n0 & sn) << one))]
            d1 = q1 ^ sv
            m1 = (d1 | (d1 >> one)) & mask_even
            w1 = c * exp_lut[_ctpop_u64(m1 | ((m1 & n1 & sn) << one))]
            d2 = q2 ^ sv
            m2 = (d2 | (d2 >> one)) & mask_even
            w2 = c * exp_lut[_ctpop_u64(m2 | ((m2 & n2 & sn) << one))]
            d3 = q3 ^ sv
            m3 = (d3 | (d3 >> one)) & mask_even
            w3 = c * exp_lut[_ctpop_u64(m3 | ((m3 & n3 & sn) << one))]
            tmp = sv
            for p in range(seq_len):
                a = int(tmp & three)
                buf0[p, a] += w0
                buf1[p, a] += w1
                buf2[p, a] += w2
                buf3[p, a] += w3
                tmp >>= np.uint64(2)
        for p in range(seq_len):
            for a in range(4):
                out[j, a, p] = buf0[p, a]
                out[j + 1, a, p] = buf1[p, a]
                out[j + 2, a, p] = buf2[p, a]
                out[j + 3, a, p] = buf3[p, a]

    for j in prange(n_blocks * 4, n_q):
        q = q_packed[j]
        qn = q_nz[j]
        buf = np.zeros((seq_len, 4), dtype=np.float64)
        for i in range(n_sv):
            sv = sv_packed[i]
            sn = ((sv | (sv >> one)) & mask_even) | one
            d = q ^ sv
            m = (d | (d >> one)) & mask_even
            d2 = _ctpop_u64(m | ((m & qn & sn) << one))
            w = dual_coef[i] * exp_lut[d2]
            tmp = sv
            for p in range(seq_len):
                buf[p, int(tmp & three)] += w
                tmp >>= np.uint64(2)
        for p in range(seq_len):
            for a in range(4):
                out[j, a, p] = buf[p, a]
    return out


@njit(parallel=True, cache=True)
def _accum_rtreatment_explain_packed_f64(
    q_packed: np.ndarray,
    q_nz: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    mult_lut_2d: np.ndarray,
    seq_len: int,
) -> np.ndarray:
    """Register-blocked (4 queries/block) accumulator G[j, a, p] for r_treatment explain."""
    n_q = q_packed.shape[0]
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    three = np.uint64(3)
    out = np.zeros((n_q, 4, seq_len), dtype=np.float64)

    n_blocks = n_q // 4
    for b in prange(n_blocks):
        j = b * 4
        q0 = q_packed[j]
        q1 = q_packed[j + 1]
        q2 = q_packed[j + 2]
        q3 = q_packed[j + 3]
        n0 = q_nz[j]
        n1 = q_nz[j + 1]
        n2 = q_nz[j + 2]
        n3 = q_nz[j + 3]
        buf0 = np.zeros((seq_len, 4), dtype=np.float64)
        buf1 = np.zeros((seq_len, 4), dtype=np.float64)
        buf2 = np.zeros((seq_len, 4), dtype=np.float64)
        buf3 = np.zeros((seq_len, 4), dtype=np.float64)
        for i in range(n_sv):
            sv = sv_packed[i]
            sn = ((sv | (sv >> one)) & mask_even) | one
            n_nz = _ctpop_u64(sn) - 1
            c = dual_coef[i]
            d0 = q0 ^ sv
            m0 = (d0 | (d0 >> one)) & mask_even
            w0 = c * mult_lut_2d[_ctpop_u64(m0 | ((m0 & n0 & sn) << one)), n_nz]
            d1 = q1 ^ sv
            m1 = (d1 | (d1 >> one)) & mask_even
            w1 = c * mult_lut_2d[_ctpop_u64(m1 | ((m1 & n1 & sn) << one)), n_nz]
            d2 = q2 ^ sv
            m2 = (d2 | (d2 >> one)) & mask_even
            w2 = c * mult_lut_2d[_ctpop_u64(m2 | ((m2 & n2 & sn) << one)), n_nz]
            d3 = q3 ^ sv
            m3 = (d3 | (d3 >> one)) & mask_even
            w3 = c * mult_lut_2d[_ctpop_u64(m3 | ((m3 & n3 & sn) << one)), n_nz]
            tmp = sv
            for p in range(seq_len):
                a = int(tmp & three)
                buf0[p, a] += w0
                buf1[p, a] += w1
                buf2[p, a] += w2
                buf3[p, a] += w3
                tmp >>= np.uint64(2)
        for p in range(seq_len):
            for a in range(4):
                out[j, a, p] = buf0[p, a]
                out[j + 1, a, p] = buf1[p, a]
                out[j + 2, a, p] = buf2[p, a]
                out[j + 3, a, p] = buf3[p, a]

    for j in prange(n_blocks * 4, n_q):
        q = q_packed[j]
        qn = q_nz[j]
        buf = np.zeros((seq_len, 4), dtype=np.float64)
        for i in range(n_sv):
            sv = sv_packed[i]
            sn = ((sv | (sv >> one)) & mask_even) | one
            n_nz = _ctpop_u64(sn) - 1
            d = q ^ sv
            m = (d | (d >> one)) & mask_even
            d2 = _ctpop_u64(m | ((m & qn & sn) << one))
            w = dual_coef[i] * mult_lut_2d[d2, n_nz]
            tmp = sv
            for p in range(seq_len):
                buf[p, int(tmp & three)] += w
                tmp >>= np.uint64(2)
        for p in range(seq_len):
            for a in range(4):
                out[j, a, p] = buf[p, a]
    return out


@njit(parallel=True, cache=True)
def _accum_onehot_ref_packed_f64(
    q_packed: np.ndarray,
    r_packed: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    mult_lut_2d: np.ndarray,
    seq_len: int,
) -> np.ndarray:
    """Accumulate G[j, a, p] for paired (query, ref) under onehot encoding."""
    n_p = q_packed.shape[0]
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    three = np.uint64(3)
    out = np.zeros((n_p, 4, seq_len), dtype=np.float64)
    for j in prange(n_p):
        q = q_packed[j]
        r = r_packed[j]
        for i in range(n_sv):
            sv = sv_packed[i]
            dq = q ^ sv
            hq = _ctpop_u64((dq | (dq >> one)) & mask_even)
            dr = r ^ sv
            hr = _ctpop_u64((dr | (dr >> one)) & mask_even)
            w = dual_coef[i] * mult_lut_2d[hq, hr]
            tmp = sv
            for p in range(seq_len):
                a = int(tmp & three)
                out[j, a, p] += w
                tmp >>= np.uint64(2)
    return out


@njit(parallel=True, cache=True)
def _accum_rtreatment_ref_packed_f64(
    q_packed: np.ndarray,
    q_nz: np.ndarray,
    r_packed: np.ndarray,
    r_nz: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    mult_lut_2d: np.ndarray,
    seq_len: int,
) -> np.ndarray:
    """Accumulate G[j, a, p] for paired (query, ref) under r_treatment encoding."""
    n_p = q_packed.shape[0]
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    three = np.uint64(3)
    out = np.zeros((n_p, 4, seq_len), dtype=np.float64)
    for j in prange(n_p):
        q = q_packed[j]
        qn = q_nz[j]
        r = r_packed[j]
        rn = r_nz[j]
        for i in range(n_sv):
            sv = sv_packed[i]
            sn = ((sv | (sv >> one)) & mask_even) | one
            dq = q ^ sv
            mq = (dq | (dq >> one)) & mask_even
            d2q = _ctpop_u64(mq | ((mq & qn & sn) << one))
            dr = r ^ sv
            mr = (dr | (dr >> one)) & mask_even
            d2r = _ctpop_u64(mr | ((mr & rn & sn) << one))
            w = dual_coef[i] * mult_lut_2d[d2q, d2r]
            tmp = sv
            for p in range(seq_len):
                a = int(tmp & three)
                out[j, a, p] += w
                tmp >>= np.uint64(2)
    return out


@njit(parallel=True, cache=True)
def _accum_onehot_multi_f64(
    q_packed: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    weight_lut_h: np.ndarray,
    seq_len: int,
) -> np.ndarray:
    """Multi-word 2-bit POPCNT accumulator for onehot ISM / uniform explain (L > 32)."""
    n_q, n_words = q_packed.shape
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    three = np.uint64(3)
    out = np.zeros((n_q, 4, seq_len), dtype=np.float64)
    for j in prange(n_q):
        for i in range(n_sv):
            h = 0
            for w_idx in range(n_words):
                d = q_packed[j, w_idx] ^ sv_packed[i, w_idx]
                h += _ctpop_u64((d | (d >> one)) & mask_even)
            w = dual_coef[i] * weight_lut_h[h]
            for w_idx in range(n_words):
                tmp = sv_packed[i, w_idx]
                p0 = w_idx * 32
                n_p = min(32, seq_len - p0)
                for k in range(n_p):
                    out[j, int(tmp & three), p0 + k] += w
                    tmp >>= np.uint64(2)
    return out


@njit(parallel=True, cache=True)
def _accum_rtreatment_ism_multi_f64(
    q_packed: np.ndarray,
    q_nz: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    exp_lut: np.ndarray,
    seq_len: int,
) -> np.ndarray:
    """Multi-word 2-bit POPCNT accumulator for r_treatment ISM (L > 32)."""
    n_q, n_words = q_packed.shape
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    three = np.uint64(3)
    out = np.zeros((n_q, 4, seq_len), dtype=np.float64)
    for j in prange(n_q):
        for i in range(n_sv):
            d2 = 0
            for w_idx in range(n_words):
                sv = sv_packed[i, w_idx]
                sn = (sv | (sv >> one)) & mask_even
                if w_idx == 0:
                    sn |= one
                d = q_packed[j, w_idx] ^ sv
                m = (d | (d >> one)) & mask_even
                d2 += _ctpop_u64(m | ((m & q_nz[j, w_idx] & sn) << one))
            w = dual_coef[i] * exp_lut[d2]
            for w_idx in range(n_words):
                tmp = sv_packed[i, w_idx]
                p0 = w_idx * 32
                n_p = min(32, seq_len - p0)
                for k in range(n_p):
                    out[j, int(tmp & three), p0 + k] += w
                    tmp >>= np.uint64(2)
    return out


@njit(parallel=True, cache=True)
def _accum_rtreatment_explain_multi_f64(
    q_packed: np.ndarray,
    q_nz: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    mult_lut_2d: np.ndarray,
    seq_len: int,
) -> np.ndarray:
    """Multi-word 2-bit POPCNT accumulator for r_treatment uniform explain (L > 32)."""
    n_q, n_words = q_packed.shape
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    three = np.uint64(3)
    out = np.zeros((n_q, 4, seq_len), dtype=np.float64)
    for j in prange(n_q):
        for i in range(n_sv):
            d2 = 0
            n_nz = -1
            for w_idx in range(n_words):
                sv = sv_packed[i, w_idx]
                sn = (sv | (sv >> one)) & mask_even
                if w_idx == 0:
                    sn |= one
                n_nz += _ctpop_u64(sn)
                d = q_packed[j, w_idx] ^ sv
                m = (d | (d >> one)) & mask_even
                d2 += _ctpop_u64(m | ((m & q_nz[j, w_idx] & sn) << one))
            w = dual_coef[i] * mult_lut_2d[d2, n_nz]
            for w_idx in range(n_words):
                tmp = sv_packed[i, w_idx]
                p0 = w_idx * 32
                n_p = min(32, seq_len - p0)
                for k in range(n_p):
                    out[j, int(tmp & three), p0 + k] += w
                    tmp >>= np.uint64(2)
    return out


@njit(parallel=True, cache=True)
def _accum_onehot_ref_multi_f64(
    q_packed: np.ndarray,
    r_packed: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    mult_lut_2d: np.ndarray,
    seq_len: int,
) -> np.ndarray:
    """Multi-word 2-bit POPCNT accumulator for onehot concrete-reference explain (L > 32)."""
    n_p, n_words = q_packed.shape
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    three = np.uint64(3)
    out = np.zeros((n_p, 4, seq_len), dtype=np.float64)
    for j in prange(n_p):
        for i in range(n_sv):
            hq = 0
            hr = 0
            for w_idx in range(n_words):
                sv = sv_packed[i, w_idx]
                dq = q_packed[j, w_idx] ^ sv
                hq += _ctpop_u64((dq | (dq >> one)) & mask_even)
                dr = r_packed[j, w_idx] ^ sv
                hr += _ctpop_u64((dr | (dr >> one)) & mask_even)
            w = dual_coef[i] * mult_lut_2d[hq, hr]
            for w_idx in range(n_words):
                tmp = sv_packed[i, w_idx]
                p0 = w_idx * 32
                n_p_w = min(32, seq_len - p0)
                for k in range(n_p_w):
                    out[j, int(tmp & three), p0 + k] += w
                    tmp >>= np.uint64(2)
    return out


@njit(parallel=True, cache=True)
def _accum_rtreatment_ref_multi_f64(
    q_packed: np.ndarray,
    q_nz: np.ndarray,
    r_packed: np.ndarray,
    r_nz: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    mult_lut_2d: np.ndarray,
    seq_len: int,
) -> np.ndarray:
    """Multi-word 2-bit POPCNT accumulator for r_treatment concrete-reference explain (L > 32)."""
    n_p, n_words = q_packed.shape
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    three = np.uint64(3)
    out = np.zeros((n_p, 4, seq_len), dtype=np.float64)
    for j in prange(n_p):
        for i in range(n_sv):
            d2q = 0
            d2r = 0
            for w_idx in range(n_words):
                sv = sv_packed[i, w_idx]
                sn = (sv | (sv >> one)) & mask_even
                if w_idx == 0:
                    sn |= one
                dq = q_packed[j, w_idx] ^ sv
                mq = (dq | (dq >> one)) & mask_even
                d2q += _ctpop_u64(mq | ((mq & q_nz[j, w_idx] & sn) << one))
                dr = r_packed[j, w_idx] ^ sv
                mr = (dr | (dr >> one)) & mask_even
                d2r += _ctpop_u64(mr | ((mr & r_nz[j, w_idx] & sn) << one))
            w = dual_coef[i] * mult_lut_2d[d2q, d2r]
            for w_idx in range(n_words):
                tmp = sv_packed[i, w_idx]
                p0 = w_idx * 32
                n_p_w = min(32, seq_len - p0)
                for k in range(n_p_w):
                    out[j, int(tmp & three), p0 + k] += w
                    tmp >>= np.uint64(2)
    return out


@njit(parallel=True, cache=True)
def _accum_onehot_packed_small_q_f64(
    q_packed: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    weight_lut_h: np.ndarray,
    seq_len: int,
    n_chunks: int,
) -> np.ndarray:
    """SV-parallel small-batch accumulator for onehot ISM / uniform explain (L <= 32)."""
    n_q = q_packed.shape[0]
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    three = np.uint64(3)
    chunk = (n_sv + n_chunks - 1) // n_chunks
    partials = np.zeros((n_chunks, n_q, 4, seq_len), dtype=np.float64)
    for t in prange(n_chunks):
        s0 = t * chunk
        s1 = min(s0 + chunk, n_sv)
        if s0 >= s1:
            continue
        for j in range(n_q):
            q = q_packed[j]
            for i in range(s0, s1):
                sv = sv_packed[i]
                d = q ^ sv
                h = _ctpop_u64((d | (d >> one)) & mask_even)
                w = dual_coef[i] * weight_lut_h[h]
                tmp = sv
                for p in range(seq_len):
                    partials[t, j, int(tmp & three), p] += w
                    tmp >>= np.uint64(2)
    out = np.zeros((n_q, 4, seq_len), dtype=np.float64)
    for t in range(n_chunks):
        for j in range(n_q):
            for a in range(4):
                for p in range(seq_len):
                    out[j, a, p] += partials[t, j, a, p]
    return out


@njit(parallel=True, cache=True)
def _accum_rtreatment_ism_packed_small_q_f64(
    q_packed: np.ndarray,
    q_nz: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    exp_lut: np.ndarray,
    seq_len: int,
    n_chunks: int,
) -> np.ndarray:
    """SV-parallel small-batch accumulator for r_treatment ISM (L <= 32)."""
    n_q = q_packed.shape[0]
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    three = np.uint64(3)
    chunk = (n_sv + n_chunks - 1) // n_chunks
    partials = np.zeros((n_chunks, n_q, 4, seq_len), dtype=np.float64)
    for t in prange(n_chunks):
        s0 = t * chunk
        s1 = min(s0 + chunk, n_sv)
        if s0 >= s1:
            continue
        for j in range(n_q):
            q = q_packed[j]
            qn = q_nz[j]
            for i in range(s0, s1):
                sv = sv_packed[i]
                sn = ((sv | (sv >> one)) & mask_even) | one
                d = q ^ sv
                m = (d | (d >> one)) & mask_even
                d2 = _ctpop_u64(m | ((m & qn & sn) << one))
                w = dual_coef[i] * exp_lut[d2]
                tmp = sv
                for p in range(seq_len):
                    partials[t, j, int(tmp & three), p] += w
                    tmp >>= np.uint64(2)
    out = np.zeros((n_q, 4, seq_len), dtype=np.float64)
    for t in range(n_chunks):
        for j in range(n_q):
            for a in range(4):
                for p in range(seq_len):
                    out[j, a, p] += partials[t, j, a, p]
    return out


@njit(parallel=True, cache=True)
def _accum_rtreatment_explain_packed_small_q_f64(
    q_packed: np.ndarray,
    q_nz: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    mult_lut_2d: np.ndarray,
    seq_len: int,
    n_chunks: int,
) -> np.ndarray:
    """SV-parallel small-batch accumulator for r_treatment uniform explain (L <= 32)."""
    n_q = q_packed.shape[0]
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    three = np.uint64(3)
    chunk = (n_sv + n_chunks - 1) // n_chunks
    partials = np.zeros((n_chunks, n_q, 4, seq_len), dtype=np.float64)
    for t in prange(n_chunks):
        s0 = t * chunk
        s1 = min(s0 + chunk, n_sv)
        if s0 >= s1:
            continue
        for j in range(n_q):
            q = q_packed[j]
            qn = q_nz[j]
            for i in range(s0, s1):
                sv = sv_packed[i]
                sn = ((sv | (sv >> one)) & mask_even) | one
                n_nz = _ctpop_u64(sn) - 1
                d = q ^ sv
                m = (d | (d >> one)) & mask_even
                d2 = _ctpop_u64(m | ((m & qn & sn) << one))
                w = dual_coef[i] * mult_lut_2d[d2, n_nz]
                tmp = sv
                for p in range(seq_len):
                    partials[t, j, int(tmp & three), p] += w
                    tmp >>= np.uint64(2)
    out = np.zeros((n_q, 4, seq_len), dtype=np.float64)
    for t in range(n_chunks):
        for j in range(n_q):
            for a in range(4):
                for p in range(seq_len):
                    out[j, a, p] += partials[t, j, a, p]
    return out


@njit(parallel=True, cache=True)
def _accum_onehot_ref_packed_small_q_f64(
    q_packed: np.ndarray,
    r_packed: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    mult_lut_2d: np.ndarray,
    seq_len: int,
    n_chunks: int,
) -> np.ndarray:
    """SV-parallel small-batch accumulator for onehot concrete-reference explain (L <= 32)."""
    n_p = q_packed.shape[0]
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    three = np.uint64(3)
    chunk = (n_sv + n_chunks - 1) // n_chunks
    partials = np.zeros((n_chunks, n_p, 4, seq_len), dtype=np.float64)
    for t in prange(n_chunks):
        s0 = t * chunk
        s1 = min(s0 + chunk, n_sv)
        if s0 >= s1:
            continue
        for j in range(n_p):
            q = q_packed[j]
            r = r_packed[j]
            for i in range(s0, s1):
                sv = sv_packed[i]
                dq = q ^ sv
                hq = _ctpop_u64((dq | (dq >> one)) & mask_even)
                dr = r ^ sv
                hr = _ctpop_u64((dr | (dr >> one)) & mask_even)
                w = dual_coef[i] * mult_lut_2d[hq, hr]
                tmp = sv
                for p in range(seq_len):
                    partials[t, j, int(tmp & three), p] += w
                    tmp >>= np.uint64(2)
    out = np.zeros((n_p, 4, seq_len), dtype=np.float64)
    for t in range(n_chunks):
        for j in range(n_p):
            for a in range(4):
                for p in range(seq_len):
                    out[j, a, p] += partials[t, j, a, p]
    return out


@njit(parallel=True, cache=True)
def _accum_rtreatment_ref_packed_small_q_f64(
    q_packed: np.ndarray,
    q_nz: np.ndarray,
    r_packed: np.ndarray,
    r_nz: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    mult_lut_2d: np.ndarray,
    seq_len: int,
    n_chunks: int,
) -> np.ndarray:
    """SV-parallel small-batch accumulator for r_treatment concrete-reference explain (L <= 32)."""
    n_p = q_packed.shape[0]
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    three = np.uint64(3)
    chunk = (n_sv + n_chunks - 1) // n_chunks
    partials = np.zeros((n_chunks, n_p, 4, seq_len), dtype=np.float64)
    for t in prange(n_chunks):
        s0 = t * chunk
        s1 = min(s0 + chunk, n_sv)
        if s0 >= s1:
            continue
        for j in range(n_p):
            q = q_packed[j]
            qn = q_nz[j]
            r = r_packed[j]
            rn = r_nz[j]
            for i in range(s0, s1):
                sv = sv_packed[i]
                sn = ((sv | (sv >> one)) & mask_even) | one
                dq = q ^ sv
                mq = (dq | (dq >> one)) & mask_even
                d2q = _ctpop_u64(mq | ((mq & qn & sn) << one))
                dr = r ^ sv
                mr = (dr | (dr >> one)) & mask_even
                d2r = _ctpop_u64(mr | ((mr & rn & sn) << one))
                w = dual_coef[i] * mult_lut_2d[d2q, d2r]
                tmp = sv
                for p in range(seq_len):
                    partials[t, j, int(tmp & three), p] += w
                    tmp >>= np.uint64(2)
    out = np.zeros((n_p, 4, seq_len), dtype=np.float64)
    for t in range(n_chunks):
        for j in range(n_p):
            for a in range(4):
                for p in range(seq_len):
                    out[j, a, p] += partials[t, j, a, p]
    return out


@njit(parallel=True, cache=True)
def _accum_onehot_multi_small_q_f64(
    q_packed: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    weight_lut_h: np.ndarray,
    seq_len: int,
    n_chunks: int,
) -> np.ndarray:
    """SV-parallel small-batch multi-word accumulator for onehot ISM / uniform explain (L > 32)."""
    n_q, n_words = q_packed.shape
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    three = np.uint64(3)
    chunk = (n_sv + n_chunks - 1) // n_chunks
    partials = np.zeros((n_chunks, n_q, 4, seq_len), dtype=np.float64)
    for t in prange(n_chunks):
        s0 = t * chunk
        s1 = min(s0 + chunk, n_sv)
        if s0 >= s1:
            continue
        for j in range(n_q):
            for i in range(s0, s1):
                h = 0
                for w_idx in range(n_words):
                    d = q_packed[j, w_idx] ^ sv_packed[i, w_idx]
                    h += _ctpop_u64((d | (d >> one)) & mask_even)
                w = dual_coef[i] * weight_lut_h[h]
                for w_idx in range(n_words):
                    tmp = sv_packed[i, w_idx]
                    p0 = w_idx * 32
                    n_p = min(32, seq_len - p0)
                    for k in range(n_p):
                        partials[t, j, int(tmp & three), p0 + k] += w
                        tmp >>= np.uint64(2)
    out = np.zeros((n_q, 4, seq_len), dtype=np.float64)
    for t in range(n_chunks):
        for j in range(n_q):
            for a in range(4):
                for p in range(seq_len):
                    out[j, a, p] += partials[t, j, a, p]
    return out


@njit(parallel=True, cache=True)
def _accum_rtreatment_ism_multi_small_q_f64(
    q_packed: np.ndarray,
    q_nz: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    exp_lut: np.ndarray,
    seq_len: int,
    n_chunks: int,
) -> np.ndarray:
    """SV-parallel small-batch multi-word accumulator for r_treatment ISM (L > 32)."""
    n_q, n_words = q_packed.shape
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    three = np.uint64(3)
    chunk = (n_sv + n_chunks - 1) // n_chunks
    partials = np.zeros((n_chunks, n_q, 4, seq_len), dtype=np.float64)
    for t in prange(n_chunks):
        s0 = t * chunk
        s1 = min(s0 + chunk, n_sv)
        if s0 >= s1:
            continue
        for j in range(n_q):
            for i in range(s0, s1):
                d2 = 0
                for w_idx in range(n_words):
                    sv = sv_packed[i, w_idx]
                    sn = (sv | (sv >> one)) & mask_even
                    if w_idx == 0:
                        sn |= one
                    d = q_packed[j, w_idx] ^ sv
                    m = (d | (d >> one)) & mask_even
                    d2 += _ctpop_u64(m | ((m & q_nz[j, w_idx] & sn) << one))
                w = dual_coef[i] * exp_lut[d2]
                for w_idx in range(n_words):
                    tmp = sv_packed[i, w_idx]
                    p0 = w_idx * 32
                    n_p = min(32, seq_len - p0)
                    for k in range(n_p):
                        partials[t, j, int(tmp & three), p0 + k] += w
                        tmp >>= np.uint64(2)
    out = np.zeros((n_q, 4, seq_len), dtype=np.float64)
    for t in range(n_chunks):
        for j in range(n_q):
            for a in range(4):
                for p in range(seq_len):
                    out[j, a, p] += partials[t, j, a, p]
    return out


@njit(parallel=True, cache=True)
def _accum_rtreatment_explain_multi_small_q_f64(
    q_packed: np.ndarray,
    q_nz: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    mult_lut_2d: np.ndarray,
    seq_len: int,
    n_chunks: int,
) -> np.ndarray:
    """SV-parallel small-batch multi-word accumulator for r_treatment uniform explain (L > 32)."""
    n_q, n_words = q_packed.shape
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    three = np.uint64(3)
    chunk = (n_sv + n_chunks - 1) // n_chunks
    partials = np.zeros((n_chunks, n_q, 4, seq_len), dtype=np.float64)
    for t in prange(n_chunks):
        s0 = t * chunk
        s1 = min(s0 + chunk, n_sv)
        if s0 >= s1:
            continue
        for j in range(n_q):
            for i in range(s0, s1):
                d2 = 0
                n_nz = -1
                for w_idx in range(n_words):
                    sv = sv_packed[i, w_idx]
                    sn = (sv | (sv >> one)) & mask_even
                    if w_idx == 0:
                        sn |= one
                    n_nz += _ctpop_u64(sn)
                    d = q_packed[j, w_idx] ^ sv
                    m = (d | (d >> one)) & mask_even
                    d2 += _ctpop_u64(m | ((m & q_nz[j, w_idx] & sn) << one))
                w = dual_coef[i] * mult_lut_2d[d2, n_nz]
                for w_idx in range(n_words):
                    tmp = sv_packed[i, w_idx]
                    p0 = w_idx * 32
                    n_p = min(32, seq_len - p0)
                    for k in range(n_p):
                        partials[t, j, int(tmp & three), p0 + k] += w
                        tmp >>= np.uint64(2)
    out = np.zeros((n_q, 4, seq_len), dtype=np.float64)
    for t in range(n_chunks):
        for j in range(n_q):
            for a in range(4):
                for p in range(seq_len):
                    out[j, a, p] += partials[t, j, a, p]
    return out


@njit(parallel=True, cache=True)
def _accum_onehot_ref_multi_small_q_f64(
    q_packed: np.ndarray,
    r_packed: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    mult_lut_2d: np.ndarray,
    seq_len: int,
    n_chunks: int,
) -> np.ndarray:
    """SV-parallel small-batch multi-word accumulator for onehot concrete-ref explain (L > 32)."""
    n_p, n_words = q_packed.shape
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    three = np.uint64(3)
    chunk = (n_sv + n_chunks - 1) // n_chunks
    partials = np.zeros((n_chunks, n_p, 4, seq_len), dtype=np.float64)
    for t in prange(n_chunks):
        s0 = t * chunk
        s1 = min(s0 + chunk, n_sv)
        if s0 >= s1:
            continue
        for j in range(n_p):
            for i in range(s0, s1):
                hq = 0
                hr = 0
                for w_idx in range(n_words):
                    sv = sv_packed[i, w_idx]
                    dq = q_packed[j, w_idx] ^ sv
                    hq += _ctpop_u64((dq | (dq >> one)) & mask_even)
                    dr = r_packed[j, w_idx] ^ sv
                    hr += _ctpop_u64((dr | (dr >> one)) & mask_even)
                w = dual_coef[i] * mult_lut_2d[hq, hr]
                for w_idx in range(n_words):
                    tmp = sv_packed[i, w_idx]
                    p0 = w_idx * 32
                    n_p_w = min(32, seq_len - p0)
                    for k in range(n_p_w):
                        partials[t, j, int(tmp & three), p0 + k] += w
                        tmp >>= np.uint64(2)
    out = np.zeros((n_p, 4, seq_len), dtype=np.float64)
    for t in range(n_chunks):
        for j in range(n_p):
            for a in range(4):
                for p in range(seq_len):
                    out[j, a, p] += partials[t, j, a, p]
    return out


@njit(parallel=True, cache=True)
def _accum_rtreatment_ref_multi_small_q_f64(
    q_packed: np.ndarray,
    q_nz: np.ndarray,
    r_packed: np.ndarray,
    r_nz: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    mult_lut_2d: np.ndarray,
    seq_len: int,
    n_chunks: int,
) -> np.ndarray:
    """SV-parallel small-batch multi-word accumulator for r_treatment concrete-ref explain (L > 32)."""
    n_p, n_words = q_packed.shape
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    three = np.uint64(3)
    chunk = (n_sv + n_chunks - 1) // n_chunks
    partials = np.zeros((n_chunks, n_p, 4, seq_len), dtype=np.float64)
    for t in prange(n_chunks):
        s0 = t * chunk
        s1 = min(s0 + chunk, n_sv)
        if s0 >= s1:
            continue
        for j in range(n_p):
            for i in range(s0, s1):
                d2q = 0
                d2r = 0
                for w_idx in range(n_words):
                    sv = sv_packed[i, w_idx]
                    sn = (sv | (sv >> one)) & mask_even
                    if w_idx == 0:
                        sn |= one
                    dq = q_packed[j, w_idx] ^ sv
                    mq = (dq | (dq >> one)) & mask_even
                    d2q += _ctpop_u64(mq | ((mq & q_nz[j, w_idx] & sn) << one))
                    dr = r_packed[j, w_idx] ^ sv
                    mr = (dr | (dr >> one)) & mask_even
                    d2r += _ctpop_u64(mr | ((mr & r_nz[j, w_idx] & sn) << one))
                w = dual_coef[i] * mult_lut_2d[d2q, d2r]
                for w_idx in range(n_words):
                    tmp = sv_packed[i, w_idx]
                    p0 = w_idx * 32
                    n_p_w = min(32, seq_len - p0)
                    for k in range(n_p_w):
                        partials[t, j, int(tmp & three), p0 + k] += w
                        tmp >>= np.uint64(2)
    out = np.zeros((n_p, 4, seq_len), dtype=np.float64)
    for t in range(n_chunks):
        for j in range(n_p):
            for a in range(4):
                for p in range(seq_len):
                    out[j, a, p] += partials[t, j, a, p]
    return out


_CUDA_ATTR_SOURCE = r"""
#define TILE_SIZE 256
#define MULTI_TILE 128
#define MASK_EVEN 0x5555555555555555ULL

extern "C" __global__ void harpe_accum_onehot_f64(
    const unsigned long long* __restrict__ q_packed,
    const unsigned long long* __restrict__ sv_packed,
    const double* __restrict__ dual_coef,
    const double* __restrict__ weight_lut_h,
    const int n_q,
    const int n_sv,
    const int seq_len,
    const int lut_len,
    const int sv_per_split,
    double* __restrict__ out  // [n_splits, n_q, 4, seq_len]
) {
    __shared__ unsigned long long s_sv[TILE_SIZE];
    __shared__ double s_coef[TILE_SIZE];
    __shared__ double s_lut[65];

    if (threadIdx.x < lut_len) s_lut[threadIdx.x] = weight_lut_h[threadIdx.x];
    __syncthreads();

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int split = blockIdx.y;
    int sv_start = split * sv_per_split;
    int sv_end = sv_start + sv_per_split;
    if (sv_end > n_sv) sv_end = n_sv;

    unsigned long long q = (j < n_q) ? q_packed[j] : 0ULL;
    double acc[128];
    if (j < n_q) {
        int n_acc = 4 * seq_len;
        for (int idx = 0; idx < n_acc; ++idx) acc[idx] = 0.0;
    }

    for (int tile = sv_start; tile < sv_end; tile += TILE_SIZE) {
        int idx = tile + threadIdx.x;
        if (idx < sv_end) {
            s_sv[threadIdx.x] = sv_packed[idx];
            s_coef[threadIdx.x] = dual_coef[idx];
        }
        __syncthreads();

        if (j < n_q) {
            int limit = (sv_end - tile < TILE_SIZE) ? (sv_end - tile) : TILE_SIZE;
            for (int k = 0; k < limit; ++k) {
                unsigned long long sv = s_sv[k];
                unsigned long long diff = q ^ sv;
                int h = __popcll((diff | (diff >> 1)) & MASK_EVEN);
                double w = s_coef[k] * s_lut[h];
                unsigned long long tmp = sv;
                for (int p = 0; p < seq_len; ++p) {
                    int a = (int)(tmp & 3ULL);
                    acc[a * seq_len + p] += w;
                    tmp >>= 2;
                }
            }
        }
        __syncthreads();
    }

    if (j < n_q) {
        size_t stride = (size_t)4 * (size_t)seq_len;
        double* dst = out + ((size_t)split * (size_t)n_q + (size_t)j) * stride;
        int n_acc = 4 * seq_len;
        for (int idx = 0; idx < n_acc; ++idx) dst[idx] = acc[idx];
    }
}

extern "C" __global__ void harpe_accum_rtreatment_ism_f64(
    const unsigned long long* __restrict__ q_packed,
    const unsigned long long* __restrict__ q_nz,
    const unsigned long long* __restrict__ sv_packed,
    const double* __restrict__ dual_coef,
    const double* __restrict__ exp_lut,
    const int n_q,
    const int n_sv,
    const int seq_len,
    const int lut_len,
    const int sv_per_split,
    double* __restrict__ out
) {
    __shared__ unsigned long long s_sv[TILE_SIZE];
    __shared__ double s_coef[TILE_SIZE];
    __shared__ double s_lut[65];

    if (threadIdx.x < lut_len) s_lut[threadIdx.x] = exp_lut[threadIdx.x];
    __syncthreads();

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int split = blockIdx.y;
    int sv_start = split * sv_per_split;
    int sv_end = sv_start + sv_per_split;
    if (sv_end > n_sv) sv_end = n_sv;

    unsigned long long q = (j < n_q) ? q_packed[j] : 0ULL;
    unsigned long long qn = (j < n_q) ? q_nz[j] : 0ULL;
    double acc[128];
    if (j < n_q) {
        int n_acc = 4 * seq_len;
        for (int idx = 0; idx < n_acc; ++idx) acc[idx] = 0.0;
    }

    for (int tile = sv_start; tile < sv_end; tile += TILE_SIZE) {
        int idx = tile + threadIdx.x;
        if (idx < sv_end) {
            s_sv[threadIdx.x] = sv_packed[idx];
            s_coef[threadIdx.x] = dual_coef[idx];
        }
        __syncthreads();

        if (j < n_q) {
            int limit = (sv_end - tile < TILE_SIZE) ? (sv_end - tile) : TILE_SIZE;
            for (int k = 0; k < limit; ++k) {
                unsigned long long sv = s_sv[k];
                unsigned long long sn = ((sv | (sv >> 1)) & MASK_EVEN) | 1ULL;
                unsigned long long diff = q ^ sv;
                unsigned long long mm = (diff | (diff >> 1)) & MASK_EVEN;
                int d2 = __popcll(mm | ((mm & qn & sn) << 1));
                double w = s_coef[k] * s_lut[d2];
                unsigned long long tmp = sv;
                for (int p = 0; p < seq_len; ++p) {
                    int a = (int)(tmp & 3ULL);
                    acc[a * seq_len + p] += w;
                    tmp >>= 2;
                }
            }
        }
        __syncthreads();
    }

    if (j < n_q) {
        size_t stride = (size_t)4 * (size_t)seq_len;
        double* dst = out + ((size_t)split * (size_t)n_q + (size_t)j) * stride;
        int n_acc = 4 * seq_len;
        for (int idx = 0; idx < n_acc; ++idx) dst[idx] = acc[idx];
    }
}

extern "C" __global__ void harpe_accum_rtreatment_explain_f64(
    const unsigned long long* __restrict__ q_packed,
    const unsigned long long* __restrict__ q_nz,
    const unsigned long long* __restrict__ sv_packed,
    const double* __restrict__ dual_coef,
    const double* __restrict__ mult_lut_2d,
    const int n_q,
    const int n_sv,
    const int seq_len,
    const int n_cols,
    const int sv_per_split,
    double* __restrict__ out
) {
    __shared__ unsigned long long s_sv[TILE_SIZE];
    __shared__ double s_coef[TILE_SIZE];

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int split = blockIdx.y;
    int sv_start = split * sv_per_split;
    int sv_end = sv_start + sv_per_split;
    if (sv_end > n_sv) sv_end = n_sv;

    unsigned long long q = (j < n_q) ? q_packed[j] : 0ULL;
    unsigned long long qn = (j < n_q) ? q_nz[j] : 0ULL;
    double acc[128];
    if (j < n_q) {
        int n_acc = 4 * seq_len;
        for (int idx = 0; idx < n_acc; ++idx) acc[idx] = 0.0;
    }

    for (int tile = sv_start; tile < sv_end; tile += TILE_SIZE) {
        int idx = tile + threadIdx.x;
        if (idx < sv_end) {
            s_sv[threadIdx.x] = sv_packed[idx];
            s_coef[threadIdx.x] = dual_coef[idx];
        }
        __syncthreads();

        if (j < n_q) {
            int limit = (sv_end - tile < TILE_SIZE) ? (sv_end - tile) : TILE_SIZE;
            for (int k = 0; k < limit; ++k) {
                unsigned long long sv = s_sv[k];
                unsigned long long sn = ((sv | (sv >> 1)) & MASK_EVEN) | 1ULL;
                int n_nz = __popcll(sn) - 1;
                unsigned long long diff = q ^ sv;
                unsigned long long mm = (diff | (diff >> 1)) & MASK_EVEN;
                int d2 = __popcll(mm | ((mm & qn & sn) << 1));
                double w = s_coef[k] * mult_lut_2d[d2 * n_cols + n_nz];
                unsigned long long tmp = sv;
                for (int p = 0; p < seq_len; ++p) {
                    int a = (int)(tmp & 3ULL);
                    acc[a * seq_len + p] += w;
                    tmp >>= 2;
                }
            }
        }
        __syncthreads();
    }

    if (j < n_q) {
        size_t stride = (size_t)4 * (size_t)seq_len;
        double* dst = out + ((size_t)split * (size_t)n_q + (size_t)j) * stride;
        int n_acc = 4 * seq_len;
        for (int idx = 0; idx < n_acc; ++idx) dst[idx] = acc[idx];
    }
}

extern "C" __global__ void harpe_accum_onehot_ref_f64(
    const unsigned long long* __restrict__ q_packed,
    const unsigned long long* __restrict__ r_packed,
    const unsigned long long* __restrict__ sv_packed,
    const double* __restrict__ dual_coef,
    const double* __restrict__ mult_lut_2d,
    const int n_p,
    const int n_sv,
    const int seq_len,
    const int n_cols,
    const int sv_per_split,
    double* __restrict__ out
) {
    __shared__ unsigned long long s_sv[TILE_SIZE];
    __shared__ double s_coef[TILE_SIZE];

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int split = blockIdx.y;
    int sv_start = split * sv_per_split;
    int sv_end = sv_start + sv_per_split;
    if (sv_end > n_sv) sv_end = n_sv;

    unsigned long long q = (j < n_p) ? q_packed[j] : 0ULL;
    unsigned long long r = (j < n_p) ? r_packed[j] : 0ULL;
    double acc[128];
    if (j < n_p) {
        int n_acc = 4 * seq_len;
        for (int idx = 0; idx < n_acc; ++idx) acc[idx] = 0.0;
    }

    for (int tile = sv_start; tile < sv_end; tile += TILE_SIZE) {
        int idx = tile + threadIdx.x;
        if (idx < sv_end) {
            s_sv[threadIdx.x] = sv_packed[idx];
            s_coef[threadIdx.x] = dual_coef[idx];
        }
        __syncthreads();

        if (j < n_p) {
            int limit = (sv_end - tile < TILE_SIZE) ? (sv_end - tile) : TILE_SIZE;
            for (int k = 0; k < limit; ++k) {
                unsigned long long sv = s_sv[k];
                unsigned long long dq = q ^ sv;
                int hq = __popcll((dq | (dq >> 1)) & MASK_EVEN);
                unsigned long long dr = r ^ sv;
                int hr = __popcll((dr | (dr >> 1)) & MASK_EVEN);
                double w = s_coef[k] * mult_lut_2d[hq * n_cols + hr];
                unsigned long long tmp = sv;
                for (int p = 0; p < seq_len; ++p) {
                    int a = (int)(tmp & 3ULL);
                    acc[a * seq_len + p] += w;
                    tmp >>= 2;
                }
            }
        }
        __syncthreads();
    }

    if (j < n_p) {
        size_t stride = (size_t)4 * (size_t)seq_len;
        double* dst = out + ((size_t)split * (size_t)n_p + (size_t)j) * stride;
        int n_acc = 4 * seq_len;
        for (int idx = 0; idx < n_acc; ++idx) dst[idx] = acc[idx];
    }
}

extern "C" __global__ void harpe_accum_rtreatment_ref_f64(
    const unsigned long long* __restrict__ q_packed,
    const unsigned long long* __restrict__ q_nz,
    const unsigned long long* __restrict__ r_packed,
    const unsigned long long* __restrict__ r_nz,
    const unsigned long long* __restrict__ sv_packed,
    const double* __restrict__ dual_coef,
    const double* __restrict__ mult_lut_2d,
    const int n_p,
    const int n_sv,
    const int seq_len,
    const int n_cols,
    const int sv_per_split,
    double* __restrict__ out
) {
    __shared__ unsigned long long s_sv[TILE_SIZE];
    __shared__ double s_coef[TILE_SIZE];

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int split = blockIdx.y;
    int sv_start = split * sv_per_split;
    int sv_end = sv_start + sv_per_split;
    if (sv_end > n_sv) sv_end = n_sv;

    unsigned long long q = (j < n_p) ? q_packed[j] : 0ULL;
    unsigned long long qn = (j < n_p) ? q_nz[j] : 0ULL;
    unsigned long long r = (j < n_p) ? r_packed[j] : 0ULL;
    unsigned long long rn = (j < n_p) ? r_nz[j] : 0ULL;
    double acc[128];
    if (j < n_p) {
        int n_acc = 4 * seq_len;
        for (int idx = 0; idx < n_acc; ++idx) acc[idx] = 0.0;
    }

    for (int tile = sv_start; tile < sv_end; tile += TILE_SIZE) {
        int idx = tile + threadIdx.x;
        if (idx < sv_end) {
            s_sv[threadIdx.x] = sv_packed[idx];
            s_coef[threadIdx.x] = dual_coef[idx];
        }
        __syncthreads();

        if (j < n_p) {
            int limit = (sv_end - tile < TILE_SIZE) ? (sv_end - tile) : TILE_SIZE;
            for (int k = 0; k < limit; ++k) {
                unsigned long long sv = s_sv[k];
                unsigned long long sn = ((sv | (sv >> 1)) & MASK_EVEN) | 1ULL;
                unsigned long long dq = q ^ sv;
                unsigned long long mq = (dq | (dq >> 1)) & MASK_EVEN;
                int d2q = __popcll(mq | ((mq & qn & sn) << 1));
                unsigned long long dr = r ^ sv;
                unsigned long long mr = (dr | (dr >> 1)) & MASK_EVEN;
                int d2r = __popcll(mr | ((mr & rn & sn) << 1));
                double w = s_coef[k] * mult_lut_2d[d2q * n_cols + d2r];
                unsigned long long tmp = sv;
                for (int p = 0; p < seq_len; ++p) {
                    int a = (int)(tmp & 3ULL);
                    acc[a * seq_len + p] += w;
                    tmp >>= 2;
                }
            }
        }
        __syncthreads();
    }

    if (j < n_p) {
        size_t stride = (size_t)4 * (size_t)seq_len;
        double* dst = out + ((size_t)split * (size_t)n_p + (size_t)j) * stride;
        int n_acc = 4 * seq_len;
        for (int idx = 0; idx < n_acc; ++idx) dst[idx] = acc[idx];
    }
}

extern "C" __global__ void harpe_accum_onehot_multi_f64(
    const unsigned long long* __restrict__ q_packed,
    const unsigned long long* __restrict__ sv_soa,
    const double* __restrict__ dual_coef,
    const double* __restrict__ weight_lut_h,
    const int n_q,
    const int n_sv,
    const int seq_len,
    const int n_words,
    const int sv_per_split,
    double* __restrict__ out  // [n_splits, n_q, 4, seq_len]
) {
    __shared__ unsigned long long s_sv[8 * MULTI_TILE];
    __shared__ double s_coef[MULTI_TILE];
    __shared__ double s_lut[257];

    if (n_words <= 8) {
        int lut_len = seq_len + 1;
        for (int t = threadIdx.x; t < lut_len; t += MULTI_TILE) {
            s_lut[t] = weight_lut_h[t];
        }
        __syncthreads();
    }

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int split = blockIdx.y;
    int w_out = blockIdx.z;
    int sv_start = split * sv_per_split;
    int sv_end = sv_start + sv_per_split;
    if (sv_end > n_sv) sv_end = n_sv;

    int p0 = w_out * 32;
    int n_p = (seq_len - p0 < 32) ? (seq_len - p0) : 32;
    int n_acc = 4 * n_p;

    const unsigned long long* q_row = (j < n_q) ? (q_packed + (size_t)j * (size_t)n_words) : nullptr;
    unsigned long long q_reg[8];
    double acc[128];
    if (j < n_q) {
        for (int idx = 0; idx < n_acc; ++idx) acc[idx] = 0.0;
        if (n_words <= 8) {
            for (int w_idx = 0; w_idx < n_words; ++w_idx) q_reg[w_idx] = q_row[w_idx];
        }
    }

    for (int tile = sv_start; tile < sv_end; tile += MULTI_TILE) {
        int idx = tile + threadIdx.x;
        if (idx < sv_end) {
            s_coef[threadIdx.x] = dual_coef[idx];
            if (n_words <= 8) {
                for (int w_idx = 0; w_idx < n_words; ++w_idx) {
                    s_sv[w_idx * MULTI_TILE + threadIdx.x] =
                        sv_soa[(size_t)w_idx * (size_t)n_sv + (size_t)idx];
                }
            } else {
                s_sv[threadIdx.x] = sv_soa[(size_t)w_out * (size_t)n_sv + (size_t)idx];
            }
        }
        __syncthreads();

        if (j < n_q) {
            int limit = (sv_end - tile < MULTI_TILE) ? (sv_end - tile) : MULTI_TILE;
            if (n_words <= 8) {
                for (int k = 0; k < limit; ++k) {
                    int h = 0;
                    for (int w_idx = 0; w_idx < n_words; ++w_idx) {
                        unsigned long long d = q_reg[w_idx] ^ s_sv[w_idx * MULTI_TILE + k];
                        h += __popcll((d | (d >> 1)) & MASK_EVEN);
                    }
                    double w = s_coef[k] * s_lut[h];
                    unsigned long long tmp = s_sv[w_out * MULTI_TILE + k];
                    for (int t = 0; t < n_p; ++t) {
                        int a = (int)(tmp & 3ULL);
                        acc[a * n_p + t] += w;
                        tmp >>= 2;
                    }
                }
            } else {
                for (int k = 0; k < limit; ++k) {
                    int sv_idx = tile + k;
                    int h = 0;
                    for (int w_idx = 0; w_idx < n_words; ++w_idx) {
                        unsigned long long d =
                            q_row[w_idx] ^ sv_soa[(size_t)w_idx * (size_t)n_sv + (size_t)sv_idx];
                        h += __popcll((d | (d >> 1)) & MASK_EVEN);
                    }
                    double w = s_coef[k] * weight_lut_h[h];
                    unsigned long long tmp = s_sv[k];
                    for (int t = 0; t < n_p; ++t) {
                        int a = (int)(tmp & 3ULL);
                        acc[a * n_p + t] += w;
                        tmp >>= 2;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (j < n_q) {
        size_t stride = (size_t)4 * (size_t)seq_len;
        double* dst = out + ((size_t)split * (size_t)n_q + (size_t)j) * stride;
        for (int a = 0; a < 4; ++a) {
            double* dst_a = dst + (size_t)a * (size_t)seq_len + (size_t)p0;
            int base_a = a * n_p;
            for (int t = 0; t < n_p; ++t) {
                dst_a[t] = acc[base_a + t];
            }
        }
    }
}

extern "C" __global__ void harpe_accum_rtreatment_ism_multi_f64(
    const unsigned long long* __restrict__ q_packed,
    const unsigned long long* __restrict__ q_nz,
    const unsigned long long* __restrict__ sv_soa,
    const double* __restrict__ dual_coef,
    const double* __restrict__ exp_lut,
    const int n_q,
    const int n_sv,
    const int seq_len,
    const int n_words,
    const int sv_per_split,
    double* __restrict__ out
) {
    __shared__ unsigned long long s_sv[8 * MULTI_TILE];
    __shared__ double s_coef[MULTI_TILE];
    __shared__ double s_lut[513];

    if (n_words <= 8) {
        int lut_len = 2 * seq_len + 1;
        for (int t = threadIdx.x; t < lut_len; t += MULTI_TILE) {
            s_lut[t] = exp_lut[t];
        }
        __syncthreads();
    }

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int split = blockIdx.y;
    int w_out = blockIdx.z;
    int sv_start = split * sv_per_split;
    int sv_end = sv_start + sv_per_split;
    if (sv_end > n_sv) sv_end = n_sv;

    int p0 = w_out * 32;
    int n_p = (seq_len - p0 < 32) ? (seq_len - p0) : 32;
    int n_acc = 4 * n_p;

    const unsigned long long* q_row = (j < n_q) ? (q_packed + (size_t)j * (size_t)n_words) : nullptr;
    const unsigned long long* qn_row = (j < n_q) ? (q_nz + (size_t)j * (size_t)n_words) : nullptr;
    unsigned long long q_reg[8];
    unsigned long long qn_reg[8];
    double acc[128];
    if (j < n_q) {
        for (int idx = 0; idx < n_acc; ++idx) acc[idx] = 0.0;
        if (n_words <= 8) {
            for (int w_idx = 0; w_idx < n_words; ++w_idx) {
                q_reg[w_idx] = q_row[w_idx];
                qn_reg[w_idx] = qn_row[w_idx];
            }
        }
    }

    for (int tile = sv_start; tile < sv_end; tile += MULTI_TILE) {
        int idx = tile + threadIdx.x;
        if (idx < sv_end) {
            s_coef[threadIdx.x] = dual_coef[idx];
            if (n_words <= 8) {
                for (int w_idx = 0; w_idx < n_words; ++w_idx) {
                    s_sv[w_idx * MULTI_TILE + threadIdx.x] =
                        sv_soa[(size_t)w_idx * (size_t)n_sv + (size_t)idx];
                }
            } else {
                s_sv[threadIdx.x] = sv_soa[(size_t)w_out * (size_t)n_sv + (size_t)idx];
            }
        }
        __syncthreads();

        if (j < n_q) {
            int limit = (sv_end - tile < MULTI_TILE) ? (sv_end - tile) : MULTI_TILE;
            if (n_words <= 8) {
                for (int k = 0; k < limit; ++k) {
                    unsigned long long sv0 = s_sv[k];
                    unsigned long long sn0 = ((sv0 | (sv0 >> 1)) & MASK_EVEN) | 1ULL;
                    unsigned long long d0 = q_reg[0] ^ sv0;
                    unsigned long long m0 = (d0 | (d0 >> 1)) & MASK_EVEN;
                    int d2 = __popcll(m0 | ((m0 & qn_reg[0] & sn0) << 1));
                    for (int w_idx = 1; w_idx < n_words; ++w_idx) {
                        unsigned long long sv = s_sv[w_idx * MULTI_TILE + k];
                        unsigned long long sn = (sv | (sv >> 1)) & MASK_EVEN;
                        unsigned long long d = q_reg[w_idx] ^ sv;
                        unsigned long long mm = (d | (d >> 1)) & MASK_EVEN;
                        d2 += __popcll(mm | ((mm & qn_reg[w_idx] & sn) << 1));
                    }
                    double w = s_coef[k] * s_lut[d2];
                    unsigned long long tmp = s_sv[w_out * MULTI_TILE + k];
                    for (int t = 0; t < n_p; ++t) {
                        int a = (int)(tmp & 3ULL);
                        acc[a * n_p + t] += w;
                        tmp >>= 2;
                    }
                }
            } else {
                for (int k = 0; k < limit; ++k) {
                    int sv_idx = tile + k;
                    unsigned long long sv0 = sv_soa[(size_t)sv_idx];
                    unsigned long long sn0 = ((sv0 | (sv0 >> 1)) & MASK_EVEN) | 1ULL;
                    unsigned long long d0 = q_row[0] ^ sv0;
                    unsigned long long m0 = (d0 | (d0 >> 1)) & MASK_EVEN;
                    int d2 = __popcll(m0 | ((m0 & qn_row[0] & sn0) << 1));
                    for (int w_idx = 1; w_idx < n_words; ++w_idx) {
                        unsigned long long sv =
                            sv_soa[(size_t)w_idx * (size_t)n_sv + (size_t)sv_idx];
                        unsigned long long sn = (sv | (sv >> 1)) & MASK_EVEN;
                        unsigned long long d = q_row[w_idx] ^ sv;
                        unsigned long long mm = (d | (d >> 1)) & MASK_EVEN;
                        d2 += __popcll(mm | ((mm & qn_row[w_idx] & sn) << 1));
                    }
                    double w = s_coef[k] * exp_lut[d2];
                    unsigned long long tmp = s_sv[k];
                    for (int t = 0; t < n_p; ++t) {
                        int a = (int)(tmp & 3ULL);
                        acc[a * n_p + t] += w;
                        tmp >>= 2;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (j < n_q) {
        size_t stride = (size_t)4 * (size_t)seq_len;
        double* dst = out + ((size_t)split * (size_t)n_q + (size_t)j) * stride;
        for (int a = 0; a < 4; ++a) {
            double* dst_a = dst + (size_t)a * (size_t)seq_len + (size_t)p0;
            int base_a = a * n_p;
            for (int t = 0; t < n_p; ++t) {
                dst_a[t] = acc[base_a + t];
            }
        }
    }
}

extern "C" __global__ void harpe_accum_rtreatment_explain_multi_f64(
    const unsigned long long* __restrict__ q_packed,
    const unsigned long long* __restrict__ q_nz,
    const unsigned long long* __restrict__ sv_soa,
    const double* __restrict__ dual_coef,
    const double* __restrict__ mult_lut_2d,
    const int n_q,
    const int n_sv,
    const int seq_len,
    const int n_words,
    const int n_cols,
    const int sv_per_split,
    double* __restrict__ out
) {
    __shared__ unsigned long long s_sv[8 * MULTI_TILE];
    __shared__ double s_coef[MULTI_TILE];

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int split = blockIdx.y;
    int w_out = blockIdx.z;
    int sv_start = split * sv_per_split;
    int sv_end = sv_start + sv_per_split;
    if (sv_end > n_sv) sv_end = n_sv;

    int p0 = w_out * 32;
    int n_p = (seq_len - p0 < 32) ? (seq_len - p0) : 32;
    int n_acc = 4 * n_p;

    const unsigned long long* q_row = (j < n_q) ? (q_packed + (size_t)j * (size_t)n_words) : nullptr;
    const unsigned long long* qn_row = (j < n_q) ? (q_nz + (size_t)j * (size_t)n_words) : nullptr;
    unsigned long long q_reg[8];
    unsigned long long qn_reg[8];
    double acc[128];
    if (j < n_q) {
        for (int idx = 0; idx < n_acc; ++idx) acc[idx] = 0.0;
        if (n_words <= 8) {
            for (int w_idx = 0; w_idx < n_words; ++w_idx) {
                q_reg[w_idx] = q_row[w_idx];
                qn_reg[w_idx] = qn_row[w_idx];
            }
        }
    }

    for (int tile = sv_start; tile < sv_end; tile += MULTI_TILE) {
        int idx = tile + threadIdx.x;
        if (idx < sv_end) {
            s_coef[threadIdx.x] = dual_coef[idx];
            if (n_words <= 8) {
                for (int w_idx = 0; w_idx < n_words; ++w_idx) {
                    s_sv[w_idx * MULTI_TILE + threadIdx.x] =
                        sv_soa[(size_t)w_idx * (size_t)n_sv + (size_t)idx];
                }
            } else {
                s_sv[threadIdx.x] = sv_soa[(size_t)w_out * (size_t)n_sv + (size_t)idx];
            }
        }
        __syncthreads();

        if (j < n_q) {
            int limit = (sv_end - tile < MULTI_TILE) ? (sv_end - tile) : MULTI_TILE;
            if (n_words <= 8) {
                for (int k = 0; k < limit; ++k) {
                    unsigned long long sv0 = s_sv[k];
                    unsigned long long sn0 = ((sv0 | (sv0 >> 1)) & MASK_EVEN) | 1ULL;
                    int n_nz = __popcll(sn0) - 1;
                    unsigned long long d0 = q_reg[0] ^ sv0;
                    unsigned long long m0 = (d0 | (d0 >> 1)) & MASK_EVEN;
                    int d2 = __popcll(m0 | ((m0 & qn_reg[0] & sn0) << 1));
                    for (int w_idx = 1; w_idx < n_words; ++w_idx) {
                        unsigned long long sv = s_sv[w_idx * MULTI_TILE + k];
                        unsigned long long sn = (sv | (sv >> 1)) & MASK_EVEN;
                        n_nz += __popcll(sn);
                        unsigned long long d = q_reg[w_idx] ^ sv;
                        unsigned long long mm = (d | (d >> 1)) & MASK_EVEN;
                        d2 += __popcll(mm | ((mm & qn_reg[w_idx] & sn) << 1));
                    }
                    double w = s_coef[k] * mult_lut_2d[d2 * n_cols + n_nz];
                    unsigned long long tmp = s_sv[w_out * MULTI_TILE + k];
                    for (int t = 0; t < n_p; ++t) {
                        int a = (int)(tmp & 3ULL);
                        acc[a * n_p + t] += w;
                        tmp >>= 2;
                    }
                }
            } else {
                for (int k = 0; k < limit; ++k) {
                    int sv_idx = tile + k;
                    unsigned long long sv0 = sv_soa[(size_t)sv_idx];
                    unsigned long long sn0 = ((sv0 | (sv0 >> 1)) & MASK_EVEN) | 1ULL;
                    int n_nz = __popcll(sn0) - 1;
                    unsigned long long d0 = q_row[0] ^ sv0;
                    unsigned long long m0 = (d0 | (d0 >> 1)) & MASK_EVEN;
                    int d2 = __popcll(m0 | ((m0 & qn_row[0] & sn0) << 1));
                    for (int w_idx = 1; w_idx < n_words; ++w_idx) {
                        unsigned long long sv =
                            sv_soa[(size_t)w_idx * (size_t)n_sv + (size_t)sv_idx];
                        unsigned long long sn = (sv | (sv >> 1)) & MASK_EVEN;
                        n_nz += __popcll(sn);
                        unsigned long long d = q_row[w_idx] ^ sv;
                        unsigned long long mm = (d | (d >> 1)) & MASK_EVEN;
                        d2 += __popcll(mm | ((mm & qn_row[w_idx] & sn) << 1));
                    }
                    double w = s_coef[k] * mult_lut_2d[d2 * n_cols + n_nz];
                    unsigned long long tmp = s_sv[k];
                    for (int t = 0; t < n_p; ++t) {
                        int a = (int)(tmp & 3ULL);
                        acc[a * n_p + t] += w;
                        tmp >>= 2;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (j < n_q) {
        size_t stride = (size_t)4 * (size_t)seq_len;
        double* dst = out + ((size_t)split * (size_t)n_q + (size_t)j) * stride;
        for (int a = 0; a < 4; ++a) {
            double* dst_a = dst + (size_t)a * (size_t)seq_len + (size_t)p0;
            int base_a = a * n_p;
            for (int t = 0; t < n_p; ++t) {
                dst_a[t] = acc[base_a + t];
            }
        }
    }
}

extern "C" __global__ void harpe_accum_onehot_ref_multi_f64(
    const unsigned long long* __restrict__ q_packed,
    const unsigned long long* __restrict__ r_packed,
    const unsigned long long* __restrict__ sv_soa,
    const double* __restrict__ dual_coef,
    const double* __restrict__ mult_lut_2d,
    const int n_p_pairs,
    const int n_sv,
    const int seq_len,
    const int n_words,
    const int n_cols,
    const int sv_per_split,
    double* __restrict__ out
) {
    __shared__ unsigned long long s_sv[8 * MULTI_TILE];
    __shared__ double s_coef[MULTI_TILE];

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int split = blockIdx.y;
    int w_out = blockIdx.z;
    int sv_start = split * sv_per_split;
    int sv_end = sv_start + sv_per_split;
    if (sv_end > n_sv) sv_end = n_sv;

    int p0 = w_out * 32;
    int n_p = (seq_len - p0 < 32) ? (seq_len - p0) : 32;
    int n_acc = 4 * n_p;

    const unsigned long long* q_row =
        (j < n_p_pairs) ? (q_packed + (size_t)j * (size_t)n_words) : nullptr;
    const unsigned long long* r_row =
        (j < n_p_pairs) ? (r_packed + (size_t)j * (size_t)n_words) : nullptr;
    unsigned long long q_reg[8];
    unsigned long long r_reg[8];
    double acc[128];
    if (j < n_p_pairs) {
        for (int idx = 0; idx < n_acc; ++idx) acc[idx] = 0.0;
        if (n_words <= 8) {
            for (int w_idx = 0; w_idx < n_words; ++w_idx) {
                q_reg[w_idx] = q_row[w_idx];
                r_reg[w_idx] = r_row[w_idx];
            }
        }
    }

    for (int tile = sv_start; tile < sv_end; tile += MULTI_TILE) {
        int idx = tile + threadIdx.x;
        if (idx < sv_end) {
            s_coef[threadIdx.x] = dual_coef[idx];
            if (n_words <= 8) {
                for (int w_idx = 0; w_idx < n_words; ++w_idx) {
                    s_sv[w_idx * MULTI_TILE + threadIdx.x] =
                        sv_soa[(size_t)w_idx * (size_t)n_sv + (size_t)idx];
                }
            } else {
                s_sv[threadIdx.x] = sv_soa[(size_t)w_out * (size_t)n_sv + (size_t)idx];
            }
        }
        __syncthreads();

        if (j < n_p_pairs) {
            int limit = (sv_end - tile < MULTI_TILE) ? (sv_end - tile) : MULTI_TILE;
            if (n_words <= 8) {
                for (int k = 0; k < limit; ++k) {
                    int hq = 0;
                    int hr = 0;
                    for (int w_idx = 0; w_idx < n_words; ++w_idx) {
                        unsigned long long sv = s_sv[w_idx * MULTI_TILE + k];
                        unsigned long long dq = q_reg[w_idx] ^ sv;
                        hq += __popcll((dq | (dq >> 1)) & MASK_EVEN);
                        unsigned long long dr = r_reg[w_idx] ^ sv;
                        hr += __popcll((dr | (dr >> 1)) & MASK_EVEN);
                    }
                    double w = s_coef[k] * mult_lut_2d[hq * n_cols + hr];
                    unsigned long long tmp = s_sv[w_out * MULTI_TILE + k];
                    for (int t = 0; t < n_p; ++t) {
                        int a = (int)(tmp & 3ULL);
                        acc[a * n_p + t] += w;
                        tmp >>= 2;
                    }
                }
            } else {
                for (int k = 0; k < limit; ++k) {
                    int sv_idx = tile + k;
                    int hq = 0;
                    int hr = 0;
                    for (int w_idx = 0; w_idx < n_words; ++w_idx) {
                        unsigned long long sv =
                            sv_soa[(size_t)w_idx * (size_t)n_sv + (size_t)sv_idx];
                        unsigned long long dq = q_row[w_idx] ^ sv;
                        hq += __popcll((dq | (dq >> 1)) & MASK_EVEN);
                        unsigned long long dr = r_row[w_idx] ^ sv;
                        hr += __popcll((dr | (dr >> 1)) & MASK_EVEN);
                    }
                    double w = s_coef[k] * mult_lut_2d[hq * n_cols + hr];
                    unsigned long long tmp = s_sv[k];
                    for (int t = 0; t < n_p; ++t) {
                        int a = (int)(tmp & 3ULL);
                        acc[a * n_p + t] += w;
                        tmp >>= 2;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (j < n_p_pairs) {
        size_t stride = (size_t)4 * (size_t)seq_len;
        double* dst = out + ((size_t)split * (size_t)n_p_pairs + (size_t)j) * stride;
        for (int a = 0; a < 4; ++a) {
            double* dst_a = dst + (size_t)a * (size_t)seq_len + (size_t)p0;
            int base_a = a * n_p;
            for (int t = 0; t < n_p; ++t) {
                dst_a[t] = acc[base_a + t];
            }
        }
    }
}

extern "C" __global__ void harpe_accum_rtreatment_ref_multi_f64(
    const unsigned long long* __restrict__ q_packed,
    const unsigned long long* __restrict__ q_nz,
    const unsigned long long* __restrict__ r_packed,
    const unsigned long long* __restrict__ r_nz,
    const unsigned long long* __restrict__ sv_soa,
    const double* __restrict__ dual_coef,
    const double* __restrict__ mult_lut_2d,
    const int n_p_pairs,
    const int n_sv,
    const int seq_len,
    const int n_words,
    const int n_cols,
    const int sv_per_split,
    double* __restrict__ out
) {
    __shared__ unsigned long long s_sv[8 * MULTI_TILE];
    __shared__ double s_coef[MULTI_TILE];

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int split = blockIdx.y;
    int w_out = blockIdx.z;
    int sv_start = split * sv_per_split;
    int sv_end = sv_start + sv_per_split;
    if (sv_end > n_sv) sv_end = n_sv;

    int p0 = w_out * 32;
    int n_p = (seq_len - p0 < 32) ? (seq_len - p0) : 32;
    int n_acc = 4 * n_p;

    const unsigned long long* q_row =
        (j < n_p_pairs) ? (q_packed + (size_t)j * (size_t)n_words) : nullptr;
    const unsigned long long* qn_row =
        (j < n_p_pairs) ? (q_nz + (size_t)j * (size_t)n_words) : nullptr;
    const unsigned long long* r_row =
        (j < n_p_pairs) ? (r_packed + (size_t)j * (size_t)n_words) : nullptr;
    const unsigned long long* rn_row =
        (j < n_p_pairs) ? (r_nz + (size_t)j * (size_t)n_words) : nullptr;
    unsigned long long q_reg[8], qn_reg[8], r_reg[8], rn_reg[8];
    double acc[128];
    if (j < n_p_pairs) {
        for (int idx = 0; idx < n_acc; ++idx) acc[idx] = 0.0;
        if (n_words <= 8) {
            for (int w_idx = 0; w_idx < n_words; ++w_idx) {
                q_reg[w_idx] = q_row[w_idx];
                qn_reg[w_idx] = qn_row[w_idx];
                r_reg[w_idx] = r_row[w_idx];
                rn_reg[w_idx] = rn_row[w_idx];
            }
        }
    }

    for (int tile = sv_start; tile < sv_end; tile += MULTI_TILE) {
        int idx = tile + threadIdx.x;
        if (idx < sv_end) {
            s_coef[threadIdx.x] = dual_coef[idx];
            if (n_words <= 8) {
                for (int w_idx = 0; w_idx < n_words; ++w_idx) {
                    s_sv[w_idx * MULTI_TILE + threadIdx.x] =
                        sv_soa[(size_t)w_idx * (size_t)n_sv + (size_t)idx];
                }
            } else {
                s_sv[threadIdx.x] = sv_soa[(size_t)w_out * (size_t)n_sv + (size_t)idx];
            }
        }
        __syncthreads();

        if (j < n_p_pairs) {
            int limit = (sv_end - tile < MULTI_TILE) ? (sv_end - tile) : MULTI_TILE;
            if (n_words <= 8) {
                for (int k = 0; k < limit; ++k) {
                    unsigned long long sv0 = s_sv[k];
                    unsigned long long sn0 = ((sv0 | (sv0 >> 1)) & MASK_EVEN) | 1ULL;
                    unsigned long long dq0 = q_reg[0] ^ sv0;
                    unsigned long long mq0 = (dq0 | (dq0 >> 1)) & MASK_EVEN;
                    int d2q = __popcll(mq0 | ((mq0 & qn_reg[0] & sn0) << 1));
                    unsigned long long dr0 = r_reg[0] ^ sv0;
                    unsigned long long mr0 = (dr0 | (dr0 >> 1)) & MASK_EVEN;
                    int d2r = __popcll(mr0 | ((mr0 & rn_reg[0] & sn0) << 1));
                    for (int w_idx = 1; w_idx < n_words; ++w_idx) {
                        unsigned long long sv = s_sv[w_idx * MULTI_TILE + k];
                        unsigned long long sn = (sv | (sv >> 1)) & MASK_EVEN;
                        unsigned long long dq = q_reg[w_idx] ^ sv;
                        unsigned long long mq = (dq | (dq >> 1)) & MASK_EVEN;
                        d2q += __popcll(mq | ((mq & qn_reg[w_idx] & sn) << 1));
                        unsigned long long dr = r_reg[w_idx] ^ sv;
                        unsigned long long mr = (dr | (dr >> 1)) & MASK_EVEN;
                        d2r += __popcll(mr | ((mr & rn_reg[w_idx] & sn) << 1));
                    }
                    double w = s_coef[k] * mult_lut_2d[d2q * n_cols + d2r];
                    unsigned long long tmp = s_sv[w_out * MULTI_TILE + k];
                    for (int t = 0; t < n_p; ++t) {
                        int a = (int)(tmp & 3ULL);
                        acc[a * n_p + t] += w;
                        tmp >>= 2;
                    }
                }
            } else {
                for (int k = 0; k < limit; ++k) {
                    int sv_idx = tile + k;
                    unsigned long long sv0 = sv_soa[(size_t)sv_idx];
                    unsigned long long sn0 = ((sv0 | (sv0 >> 1)) & MASK_EVEN) | 1ULL;
                    unsigned long long dq0 = q_row[0] ^ sv0;
                    unsigned long long mq0 = (dq0 | (dq0 >> 1)) & MASK_EVEN;
                    int d2q = __popcll(mq0 | ((mq0 & qn_row[0] & sn0) << 1));
                    unsigned long long dr0 = r_row[0] ^ sv0;
                    unsigned long long mr0 = (dr0 | (dr0 >> 1)) & MASK_EVEN;
                    int d2r = __popcll(mr0 | ((mr0 & rn_row[0] & sn0) << 1));
                    for (int w_idx = 1; w_idx < n_words; ++w_idx) {
                        unsigned long long sv =
                            sv_soa[(size_t)w_idx * (size_t)n_sv + (size_t)sv_idx];
                        unsigned long long sn = (sv | (sv >> 1)) & MASK_EVEN;
                        unsigned long long dq = q_row[w_idx] ^ sv;
                        unsigned long long mq = (dq | (dq >> 1)) & MASK_EVEN;
                        d2q += __popcll(mq | ((mq & qn_row[w_idx] & sn) << 1));
                        unsigned long long dr = r_row[w_idx] ^ sv;
                        unsigned long long mr = (dr | (dr >> 1)) & MASK_EVEN;
                        d2r += __popcll(mr | ((mr & rn_row[w_idx] & sn) << 1));
                    }
                    double w = s_coef[k] * mult_lut_2d[d2q * n_cols + d2r];
                    unsigned long long tmp = s_sv[k];
                    for (int t = 0; t < n_p; ++t) {
                        int a = (int)(tmp & 3ULL);
                        acc[a * n_p + t] += w;
                        tmp >>= 2;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (j < n_p_pairs) {
        size_t stride = (size_t)4 * (size_t)seq_len;
        double* dst = out + ((size_t)split * (size_t)n_p_pairs + (size_t)j) * stride;
        for (int a = 0; a < 4; ++a) {
            double* dst_a = dst + (size_t)a * (size_t)seq_len + (size_t)p0;
            int base_a = a * n_p;
            for (int t = 0; t < n_p; ++t) {
                dst_a[t] = acc[base_a + t];
            }
        }
    }
}
"""

_ATTR_MODULES: dict[int, object] = {}
_ATTR_KERNELS: dict[tuple[int, str], object] = {}


def _get_attr_kernel(name: str):
    import cupy as cp

    dev_id = int(cp.cuda.Device().id)
    key = (dev_id, name)
    if key not in _ATTR_KERNELS:
        mod = _ATTR_MODULES.get(dev_id)
        if mod is None:
            mod = cp.RawModule(code=_CUDA_ATTR_SOURCE)
            _ATTR_MODULES[dev_id] = mod
        _ATTR_KERNELS[key] = mod.get_function(name)
    return _ATTR_KERNELS[key]


def _get_gpu_sv_coef(model: HarpeSVR):
    """Fetch or cache device-resident ``(sv_packed_u64, dual_coef_f64)`` shared with predict_cupy."""
    return get_gpu_sv_coef_f64(
        model._ensure_packed(), model.dual_coef, model.seq_length, model._gpu_cache
    )


def _build_explain_luts(
    gamma: float, seq_len: int, encoding: EncodingType
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact DeepLIFT/GkmExplain multiplier LUT and per-position centered distance table.

    Returns ``(mult_lut, delta_dist)`` where:
    - ``onehot``: ``mult_lut`` has shape ``(L + 1,)`` indexed by Hamming distance ``h``.
    - ``r_treatment``: ``mult_lut`` has shape ``(2*L + 1, L)`` indexed by ``(d2, n_nz)``.
    - ``delta_dist[p, b, a] = pos_dist[p, b, a] - mean_b(pos_dist[p, b, a])``.
    """
    pos_dist = build_pos_dist_table(seq_len, encoding).astype(np.float64)
    mean_dist = pos_dist.mean(axis=1, keepdims=True)  # (L, 1, 4)
    delta_dist = pos_dist - mean_dist  # (L, 4, 4); zero-mean across b for every (p, a)

    if encoding == "onehot":
        d2 = 2.0 * np.arange(seq_len + 1, dtype=np.float64)
        d0 = 1.5 * float(seq_len)
        diff = d2 - d0
        k_val = np.exp(-gamma * d2)
        k0 = float(np.exp(-gamma * d0))
        mult = np.where(np.abs(diff) > 1e-12, (k_val - k0) / np.where(np.abs(diff) > 1e-12, diff, 1.0), -gamma * k0)
        return mult, delta_dist

    if encoding == "r_treatment":
        d2 = np.arange(2 * seq_len + 1, dtype=np.float64)[:, None]
        n_nz = np.arange(seq_len, dtype=np.float64)[None, :]
        # d0(n_nz) = 1.5 (pos 0) + 0.75 * (L - 1 - n_nz) + 1.25 * n_nz
        d0 = 0.75 * float(seq_len) + 0.75 + 0.5 * n_nz
        diff = d2 - d0
        k_val = np.exp(-gamma * d2)
        k0 = np.exp(-gamma * d0)
        safe_diff = np.where(np.abs(diff) > 1e-12, diff, 1.0)
        mult = np.where(np.abs(diff) > 1e-12, (k_val - k0) / safe_diff, -gamma * k0)
        return np.ascontiguousarray(mult, dtype=np.float64), delta_dist

    raise ValueError(f"Unsupported encoding: {encoding!r}")


def _build_ref_mult_lut(
    gamma: float, seq_len: int, encoding: EncodingType
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact 2D DeepLIFT multiplier LUT ``mult_lut[idx_q, idx_r]`` and ``pos_dist``."""
    pos_dist = build_pos_dist_table(seq_len, encoding).astype(np.float64)
    if encoding == "onehot":
        d = 2.0 * np.arange(seq_len + 1, dtype=np.float64)
    elif encoding == "r_treatment":
        d = np.arange(2 * seq_len + 1, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported encoding: {encoding!r}")

    diff = d[:, None] - d[None, :]
    k = np.exp(-gamma * d)
    safe_diff = np.where(np.abs(diff) > 1e-12, diff, 1.0)
    mult = np.where(np.abs(diff) > 1e-12, (k[:, None] - k[None, :]) / safe_diff, -gamma * k[None, :])
    return np.ascontiguousarray(mult, dtype=np.float64), pos_dist


def _dinuc_shuffle_single(seq: np.ndarray, n_shuffles: int, rng: np.random.Generator) -> np.ndarray:
    """Exact Altschul–Erickson dinucleotide shuffle for a single ``uint8[L]`` sequence."""
    seq_len = int(seq.shape[0])
    out = np.empty((n_shuffles, seq_len), dtype=np.uint8)
    if seq_len <= 2:
        out[:] = seq
        return out

    edges: list[list[int]] = [[], [], [], []]
    for t in range(seq_len - 1):
        edges[int(seq[t])].append(int(seq[t + 1]))

    start = int(seq[0])
    root = int(seq[seq_len - 1])
    active = [u for u in range(4) if u != root and len(edges[u]) > 0]

    for s in range(n_shuffles):
        # Sample a valid spanning arborescence of last-exit edges rooted at `root`
        last_v = [0, 0, 0, 0]
        if active:
            while True:
                for u in active:
                    lst = edges[u]
                    last_v[u] = lst[int(rng.integers(len(lst)))]
                ok = True
                for u in active:
                    cur = u
                    for _ in range(4):
                        if cur == root:
                            break
                        cur = last_v[cur]
                    else:
                        ok = False
                        break
                if ok:
                    break

        adj: list[list[int]] = []
        for u in range(4):
            lst = list(edges[u])
            if u in active:
                lst.remove(last_v[u])
                if len(lst) > 1:
                    rng.shuffle(lst)
                lst.append(last_v[u])
            elif len(lst) > 1:
                rng.shuffle(lst)
            adj.append(lst)

        pos = [0, 0, 0, 0]
        cur = start
        out[s, 0] = cur
        for t in range(1, seq_len):
            nxt = adj[cur][pos[cur]]
            pos[cur] += 1
            out[s, t] = nxt
            cur = nxt
    return out


def _dinuc_shuffle_codes(
    codes: np.ndarray, *, n_shuffles: int = 10, random_state: int = 42
) -> np.ndarray:
    if n_shuffles < 1:
        raise ValueError(f"n_shuffles must be >= 1, got {n_shuffles}.")
    rng = np.random.default_rng(random_state)
    n_q, seq_len = codes.shape
    out = np.empty((n_q, n_shuffles, seq_len), dtype=np.uint8)
    for i in range(n_q):
        out[i] = _dinuc_shuffle_single(codes[i], n_shuffles, rng)
    return out


def dinuc_shuffle(
    sequences: str | Sequence[str] | np.ndarray,
    *,
    n_shuffles: int = 10,
    random_state: int = 42,
) -> list[str] | list[list[str]] | np.ndarray:
    """Generate exact dinucleotide-preserving shuffles (Altschul–Erickson Eulerian walk).

    Preserves exact dinucleotide frequencies as well as the first and last nucleotide.
    Returns ``list[str]`` for a single DNA string, ``list[list[str]]`` for a sequence of
    strings, or ``uint8[N, n_shuffles, L]`` for a ``uint8[N, L]`` array.
    """
    if isinstance(sequences, str):
        codes, _ = encode_uint8([sequences], allow_ambiguous=False)
        shuf = _dinuc_shuffle_codes(codes, n_shuffles=n_shuffles, random_state=random_state)[0]
        return decode_uint8(shuf)
    if isinstance(sequences, np.ndarray):
        codes, _ = encode_uint8(sequences, allow_ambiguous=False)
        return _dinuc_shuffle_codes(codes, n_shuffles=n_shuffles, random_state=random_state)
    codes, _ = encode_uint8(sequences, allow_ambiguous=False)
    shuf = _dinuc_shuffle_codes(codes, n_shuffles=n_shuffles, random_state=random_state)
    return [decode_uint8(shuf[i]) for i in range(shuf.shape[0])]


def _resolve_reference_codes(
    reference: str | Sequence[str] | Sequence[Sequence[str]] | np.ndarray | None,
    codes: np.ndarray,
    *,
    reference_mode: ReferenceMode = "auto",
    n_shuffles: int,
    random_state: int,
    allow_ambiguous: bool = False,
) -> np.ndarray | None:
    """Normalize ``reference`` into ``None`` (uniform baseline) or ``uint8[N, K, L]``."""
    if reference_mode not in ("auto", "paired", "broadcast"):
        raise ValueError(
            f"reference_mode must be 'auto', 'paired', or 'broadcast', got {reference_mode!r}."
        )
    n_q, seq_len = codes.shape

    def _align_flat_refs(r_codes: np.ndarray) -> np.ndarray:
        if r_codes.shape[0] == 0:
            raise ValueError("reference sequence collection cannot be empty.")
        if reference_mode == "paired":
            if r_codes.shape[0] != n_q:
                raise ValueError(
                    f"reference_mode='paired' requires {n_q} reference sequences, "
                    f"got {r_codes.shape[0]}."
                )
            return r_codes[:, None, :]
        if reference_mode == "broadcast":
            return np.broadcast_to(r_codes[None, :, :], (n_q, r_codes.shape[0], seq_len)).copy()
        if r_codes.shape[0] == n_q:
            return r_codes[:, None, :]
        return np.broadcast_to(r_codes[None, :, :], (n_q, r_codes.shape[0], seq_len)).copy()

    if reference is None or (isinstance(reference, str) and reference == "uniform"):
        return None
    if isinstance(reference, str) and reference == "dinuc_shuffle":
        q_valid = np.all(codes < 4, axis=1)
        if bool(np.all(q_valid)):
            return _dinuc_shuffle_codes(codes, n_shuffles=n_shuffles, random_state=random_state)
        out = np.full((n_q, n_shuffles, seq_len), 255, dtype=np.uint8)
        if bool(np.any(q_valid)):
            out[q_valid] = _dinuc_shuffle_codes(
                codes[q_valid], n_shuffles=n_shuffles, random_state=random_state
            )
        return out
    if isinstance(reference, str):
        r_codes, _ = encode_uint8(
            [reference], expected_length=seq_len, allow_ambiguous=allow_ambiguous
        )
        return np.broadcast_to(r_codes[None, :, :], (n_q, 1, seq_len)).copy()
    if isinstance(reference, np.ndarray):
        arr = np.asarray(reference)
        if arr.ndim == 1:
            r_codes, _ = encode_uint8(
                arr[None, :], expected_length=seq_len, allow_ambiguous=allow_ambiguous
            )
            return np.broadcast_to(r_codes[None, :, :], (n_q, 1, seq_len)).copy()
        if arr.ndim == 2:
            r_codes, _ = encode_uint8(
                arr, expected_length=seq_len, allow_ambiguous=allow_ambiguous
            )
            return _align_flat_refs(r_codes)
        if arr.ndim == 3:
            if arr.shape[0] != n_q or arr.shape[2] != seq_len or arr.shape[1] < 1:
                raise ValueError(
                    f"3D reference array must have shape ({n_q}, K>=1, {seq_len}), got {arr.shape}."
                )
            flat, _ = encode_uint8(
                arr.reshape(-1, seq_len),
                expected_length=seq_len,
                allow_ambiguous=allow_ambiguous,
            )
            return flat.reshape(n_q, arr.shape[1], seq_len)
        raise ValueError(f"Reference ndarray must be 1D, 2D, or 3D; got shape {arr.shape}.")

    ref_list = list(reference)
    if len(ref_list) == 0:
        raise ValueError("reference sequence collection cannot be empty.")
    if isinstance(ref_list[0], str):
        r_codes, _ = encode_uint8(
            ref_list, expected_length=seq_len, allow_ambiguous=allow_ambiguous  # type: ignore[arg-type]
        )
        return _align_flat_refs(r_codes)

    # Nested per-query sequences: Sequence[Sequence[str]] of length N, each with K strings
    if len(ref_list) != n_q:
        raise ValueError(
            f"Nested reference list must have length N={n_q}, got {len(ref_list)}."
        )
    k_per_q = len(ref_list[0])  # type: ignore[arg-type]
    if k_per_q < 1:
        raise ValueError("Each per-query reference list must contain at least 1 sequence.")
    flat_strs: list[str] = []
    for i, sub in enumerate(ref_list):
        sub_list = list(sub)  # type: ignore[arg-type]
        if len(sub_list) != k_per_q:
            raise ValueError(
                f"All per-query reference lists must have equal length K={k_per_q}; "
                f"index {i} has length {len(sub_list)}."
            )
        flat_strs.extend(sub_list)
    flat_codes, _ = encode_uint8(
        flat_strs, expected_length=seq_len, allow_ambiguous=allow_ambiguous
    )
    return flat_codes.reshape(n_q, k_per_q, seq_len)


def baseline_score(model: HarpeSVR, *, space: AttrSpace = "output") -> float:
    """Return the exact uniform-sequence baseline score ``f(x_baseline)`` used by :func:`explain`."""
    _validate_space(space)
    seq_len = model.seq_length
    if model.encoding == "onehot":
        d0 = 1.5 * float(seq_len)
        lin = model.intercept + float(np.sum(model.dual_coef)) * float(np.exp(-model.gamma * d0))
    else:
        n_nz = np.sum(model.sv_codes[:, 1:] > 0, axis=1).astype(np.float64)
        d0 = 0.75 * float(seq_len) + 0.75 + 0.5 * n_nz
        lin = model.intercept + float(np.dot(model.dual_coef, np.exp(-model.gamma * d0)))
    lin = lin * model.y_scale + model.y_center
    if space == "output" and model.target_transform == "log1p":
        return float(np.expm1(lin))
    return float(lin)


def _resolve_attr_backend(model: HarpeSVR, backend: BackendName, n_work: int) -> str:
    if backend == "auto":
        if cupy_available() and n_work * model.n_support >= 2_000_000:
            return "cupy"
        return "numba"
    if backend in ("lut", "numba"):
        return "numba"
    if backend == "cupy":
        if not cupy_available():
            raise RuntimeError("backend='cupy' requested, but CuPy / CUDA GPU is unavailable.")
        return "cupy"
    raise ValueError(f"Unknown backend: {backend!r}")


def _accum_ism_batch(
    model: HarpeSVR,
    codes_b: np.ndarray,
    resolved: str,
    lut_host: np.ndarray,
    d_lut=None,
) -> np.ndarray:
    """Accumulate M[j, a, p] for a single batch of ISM queries."""
    n_b, seq_len = codes_b.shape
    is_multi = seq_len > 32
    if resolved == "cupy":
        import cupy as cp

        q_p = pack_2bit_multi(codes_b) if is_multi else pack_2bit(codes_b)
        n_words = int(q_p.shape[1]) if is_multi else 1
        d_sv, d_coef = _get_gpu_sv_coef(model)
        d_q = cp.asarray(q_p, dtype=cp.uint64)
        grid, block, n_splits, sv_per_split = _gpu_attr_launch(
            n_b, model.n_support, seq_len, n_words, is_multi
        )
        d_out = cp.empty((n_splits, n_b, 4, seq_len), dtype=cp.float64)
        if model.encoding == "onehot":
            if is_multi:
                _get_attr_kernel("harpe_accum_onehot_multi_f64")(
                    grid,
                    block,
                    (
                        d_q,
                        d_sv,
                        d_coef,
                        d_lut,
                        np.int32(n_b),
                        np.int32(model.n_support),
                        np.int32(seq_len),
                        np.int32(n_words),
                        np.int32(sv_per_split),
                        d_out,
                    ),
                )
            else:
                _get_attr_kernel("harpe_accum_onehot_f64")(
                    grid,
                    block,
                    (
                        d_q,
                        d_sv,
                        d_coef,
                        d_lut,
                        np.int32(n_b),
                        np.int32(model.n_support),
                        np.int32(seq_len),
                        np.int32(d_lut.shape[0]),
                        np.int32(sv_per_split),
                        d_out,
                    ),
                )
        else:
            if is_multi:
                d_qn = cp.asarray(pack_nonzero_mask_multi(q_p, "r_treatment"), dtype=cp.uint64)
                _get_attr_kernel("harpe_accum_rtreatment_ism_multi_f64")(
                    grid,
                    block,
                    (
                        d_q,
                        d_qn,
                        d_sv,
                        d_coef,
                        d_lut,
                        np.int32(n_b),
                        np.int32(model.n_support),
                        np.int32(seq_len),
                        np.int32(n_words),
                        np.int32(sv_per_split),
                        d_out,
                    ),
                )
            else:
                d_qn = cp.asarray(pack_nonzero_mask(q_p, "r_treatment"), dtype=cp.uint64)
                _get_attr_kernel("harpe_accum_rtreatment_ism_f64")(
                    grid,
                    block,
                    (
                        d_q,
                        d_qn,
                        d_sv,
                        d_coef,
                        d_lut,
                        np.int32(n_b),
                        np.int32(model.n_support),
                        np.int32(seq_len),
                        np.int32(d_lut.shape[0]),
                        np.int32(sv_per_split),
                        d_out,
                    ),
                )
        return cp.asnumpy(d_out[0] if n_splits == 1 else d_out.sum(axis=0))

    sv_p = model._ensure_packed()
    sv_par = _use_cpu_sv_parallel(n_b, model.n_support, seq_len)
    n_chunks = _cpu_sv_chunks()
    if not is_multi:
        q_p = pack_2bit(codes_b)
        if model.encoding == "onehot":
            if sv_par:
                return _accum_onehot_packed_small_q_f64(
                    q_p, sv_p, model.dual_coef, lut_host, seq_len, n_chunks
                )
            return _accum_onehot_packed_f64(q_p, sv_p, model.dual_coef, lut_host, seq_len)
        q_nz = pack_nonzero_mask(q_p, "r_treatment")
        if sv_par:
            return _accum_rtreatment_ism_packed_small_q_f64(
                q_p, q_nz, sv_p, model.dual_coef, lut_host, seq_len, n_chunks
            )
        return _accum_rtreatment_ism_packed_f64(
            q_p, q_nz, sv_p, model.dual_coef, lut_host, seq_len
        )

    q_p = pack_2bit_multi(codes_b)
    if model.encoding == "onehot":
        if sv_par:
            return _accum_onehot_multi_small_q_f64(
                q_p, sv_p, model.dual_coef, lut_host, seq_len, n_chunks
            )
        return _accum_onehot_multi_f64(q_p, sv_p, model.dual_coef, lut_host, seq_len)
    q_nz = pack_nonzero_mask_multi(q_p, "r_treatment")
    if sv_par:
        return _accum_rtreatment_ism_multi_small_q_f64(
            q_p, q_nz, sv_p, model.dual_coef, lut_host, seq_len, n_chunks
        )
    return _accum_rtreatment_ism_multi_f64(q_p, q_nz, sv_p, model.dual_coef, lut_host, seq_len)


def _accum_explain_uniform_batch(
    model: HarpeSVR,
    codes_b: np.ndarray,
    resolved: str,
    mult_lut: np.ndarray,
    d_lut=None,
) -> np.ndarray:
    """Accumulate G[j, a, p] for a single batch of uniform-reference explain queries."""
    n_b, seq_len = codes_b.shape
    is_multi = seq_len > 32
    if resolved == "cupy":
        import cupy as cp

        q_p = pack_2bit_multi(codes_b) if is_multi else pack_2bit(codes_b)
        n_words = int(q_p.shape[1]) if is_multi else 1
        d_sv, d_coef = _get_gpu_sv_coef(model)
        d_q = cp.asarray(q_p, dtype=cp.uint64)
        grid, block, n_splits, sv_per_split = _gpu_attr_launch(
            n_b, model.n_support, seq_len, n_words, is_multi
        )
        d_out = cp.empty((n_splits, n_b, 4, seq_len), dtype=cp.float64)
        if model.encoding == "onehot":
            if is_multi:
                _get_attr_kernel("harpe_accum_onehot_multi_f64")(
                    grid,
                    block,
                    (
                        d_q,
                        d_sv,
                        d_coef,
                        d_lut,
                        np.int32(n_b),
                        np.int32(model.n_support),
                        np.int32(seq_len),
                        np.int32(n_words),
                        np.int32(sv_per_split),
                        d_out,
                    ),
                )
            else:
                _get_attr_kernel("harpe_accum_onehot_f64")(
                    grid,
                    block,
                    (
                        d_q,
                        d_sv,
                        d_coef,
                        d_lut,
                        np.int32(n_b),
                        np.int32(model.n_support),
                        np.int32(seq_len),
                        np.int32(d_lut.shape[0]),
                        np.int32(sv_per_split),
                        d_out,
                    ),
                )
        else:
            if is_multi:
                d_qn = cp.asarray(pack_nonzero_mask_multi(q_p, "r_treatment"), dtype=cp.uint64)
                _get_attr_kernel("harpe_accum_rtreatment_explain_multi_f64")(
                    grid,
                    block,
                    (
                        d_q,
                        d_qn,
                        d_sv,
                        d_coef,
                        d_lut,
                        np.int32(n_b),
                        np.int32(model.n_support),
                        np.int32(seq_len),
                        np.int32(n_words),
                        np.int32(mult_lut.shape[1]),
                        np.int32(sv_per_split),
                        d_out,
                    ),
                )
            else:
                d_qn = cp.asarray(pack_nonzero_mask(q_p, "r_treatment"), dtype=cp.uint64)
                _get_attr_kernel("harpe_accum_rtreatment_explain_f64")(
                    grid,
                    block,
                    (
                        d_q,
                        d_qn,
                        d_sv,
                        d_coef,
                        d_lut,
                        np.int32(n_b),
                        np.int32(model.n_support),
                        np.int32(seq_len),
                        np.int32(mult_lut.shape[1]),
                        np.int32(sv_per_split),
                        d_out,
                    ),
                )
        return cp.asnumpy(d_out[0] if n_splits == 1 else d_out.sum(axis=0))

    sv_p = model._ensure_packed()
    sv_par = _use_cpu_sv_parallel(n_b, model.n_support, seq_len)
    n_chunks = _cpu_sv_chunks()
    if not is_multi:
        q_p = pack_2bit(codes_b)
        if model.encoding == "onehot":
            if sv_par:
                return _accum_onehot_packed_small_q_f64(
                    q_p, sv_p, model.dual_coef, mult_lut, seq_len, n_chunks
                )
            return _accum_onehot_packed_f64(q_p, sv_p, model.dual_coef, mult_lut, seq_len)
        q_nz = pack_nonzero_mask(q_p, "r_treatment")
        if sv_par:
            return _accum_rtreatment_explain_packed_small_q_f64(
                q_p, q_nz, sv_p, model.dual_coef, mult_lut, seq_len, n_chunks
            )
        return _accum_rtreatment_explain_packed_f64(
            q_p, q_nz, sv_p, model.dual_coef, mult_lut, seq_len
        )

    q_p = pack_2bit_multi(codes_b)
    if model.encoding == "onehot":
        if sv_par:
            return _accum_onehot_multi_small_q_f64(
                q_p, sv_p, model.dual_coef, mult_lut, seq_len, n_chunks
            )
        return _accum_onehot_multi_f64(q_p, sv_p, model.dual_coef, mult_lut, seq_len)
    q_nz = pack_nonzero_mask_multi(q_p, "r_treatment")
    if sv_par:
        return _accum_rtreatment_explain_multi_small_q_f64(
            q_p, q_nz, sv_p, model.dual_coef, mult_lut, seq_len, n_chunks
        )
    return _accum_rtreatment_explain_multi_f64(
        q_p, q_nz, sv_p, model.dual_coef, mult_lut, seq_len
    )


def _accum_explain_ref_batch(
    model: HarpeSVR,
    q_flat: np.ndarray,
    r_flat: np.ndarray,
    resolved: str,
    mult_lut_2d: np.ndarray,
    eff_batch: int,
    d_lut=None,
) -> np.ndarray:
    """Accumulate G[j, a, p] for paired (q_flat, r_flat) with bounded GPU batching."""
    n_pairs, seq_len = q_flat.shape
    is_multi = seq_len > 32
    if resolved == "cupy":
        import cupy as cp

        d_sv, d_coef = _get_gpu_sv_coef(model)
        g_out = np.empty((n_pairs, 4, seq_len), dtype=np.float64)
        for p_start in range(0, n_pairs, eff_batch):
            p_end = min(p_start + eff_batch, n_pairs)
            b_n = p_end - p_start
            q_p = pack_2bit_multi(q_flat[p_start:p_end]) if is_multi else pack_2bit(q_flat[p_start:p_end])
            r_p = pack_2bit_multi(r_flat[p_start:p_end]) if is_multi else pack_2bit(r_flat[p_start:p_end])
            n_words = int(q_p.shape[1]) if is_multi else 1
            d_q = cp.asarray(q_p, dtype=cp.uint64)
            d_r = cp.asarray(r_p, dtype=cp.uint64)
            grid, block, n_splits, sv_per_split = _gpu_attr_launch(
                b_n, model.n_support, seq_len, n_words, is_multi
            )
            d_out = cp.empty((n_splits, b_n, 4, seq_len), dtype=cp.float64)
            if model.encoding == "onehot":
                if is_multi:
                    _get_attr_kernel("harpe_accum_onehot_ref_multi_f64")(
                        grid,
                        block,
                        (
                            d_q,
                            d_r,
                            d_sv,
                            d_coef,
                            d_lut,
                            np.int32(b_n),
                            np.int32(model.n_support),
                            np.int32(seq_len),
                            np.int32(n_words),
                            np.int32(mult_lut_2d.shape[1]),
                            np.int32(sv_per_split),
                            d_out,
                        ),
                    )
                else:
                    _get_attr_kernel("harpe_accum_onehot_ref_f64")(
                        grid,
                        block,
                        (
                            d_q,
                            d_r,
                            d_sv,
                            d_coef,
                            d_lut,
                            np.int32(b_n),
                            np.int32(model.n_support),
                            np.int32(seq_len),
                            np.int32(mult_lut_2d.shape[1]),
                            np.int32(sv_per_split),
                            d_out,
                        ),
                    )
            else:
                if is_multi:
                    d_qn = cp.asarray(pack_nonzero_mask_multi(q_p, "r_treatment"), dtype=cp.uint64)
                    d_rn = cp.asarray(pack_nonzero_mask_multi(r_p, "r_treatment"), dtype=cp.uint64)
                    _get_attr_kernel("harpe_accum_rtreatment_ref_multi_f64")(
                        grid,
                        block,
                        (
                            d_q,
                            d_qn,
                            d_r,
                            d_rn,
                            d_sv,
                            d_coef,
                            d_lut,
                            np.int32(b_n),
                            np.int32(model.n_support),
                            np.int32(seq_len),
                            np.int32(n_words),
                            np.int32(mult_lut_2d.shape[1]),
                            np.int32(sv_per_split),
                            d_out,
                        ),
                    )
                else:
                    d_qn = cp.asarray(pack_nonzero_mask(q_p, "r_treatment"), dtype=cp.uint64)
                    d_rn = cp.asarray(pack_nonzero_mask(r_p, "r_treatment"), dtype=cp.uint64)
                    _get_attr_kernel("harpe_accum_rtreatment_ref_f64")(
                        grid,
                        block,
                        (
                            d_q,
                            d_qn,
                            d_r,
                            d_rn,
                            d_sv,
                            d_coef,
                            d_lut,
                            np.int32(b_n),
                            np.int32(model.n_support),
                            np.int32(seq_len),
                            np.int32(mult_lut_2d.shape[1]),
                            np.int32(sv_per_split),
                            d_out,
                        ),
                    )
            g_out[p_start:p_end] = cp.asnumpy(d_out[0] if n_splits == 1 else d_out.sum(axis=0))
        return g_out

    sv_p = model._ensure_packed()
    sv_par = _use_cpu_sv_parallel(n_pairs, model.n_support, seq_len)
    n_chunks = _cpu_sv_chunks()
    if not is_multi:
        q_p = pack_2bit(q_flat)
        r_p = pack_2bit(r_flat)
        if model.encoding == "onehot":
            if sv_par:
                return _accum_onehot_ref_packed_small_q_f64(
                    q_p, r_p, sv_p, model.dual_coef, mult_lut_2d, seq_len, n_chunks
                )
            return _accum_onehot_ref_packed_f64(
                q_p, r_p, sv_p, model.dual_coef, mult_lut_2d, seq_len
            )
        q_nz = pack_nonzero_mask(q_p, "r_treatment")
        r_nz = pack_nonzero_mask(r_p, "r_treatment")
        if sv_par:
            return _accum_rtreatment_ref_packed_small_q_f64(
                q_p, q_nz, r_p, r_nz, sv_p, model.dual_coef, mult_lut_2d, seq_len, n_chunks
            )
        return _accum_rtreatment_ref_packed_f64(
            q_p, q_nz, r_p, r_nz, sv_p, model.dual_coef, mult_lut_2d, seq_len
        )

    q_p = pack_2bit_multi(q_flat)
    r_p = pack_2bit_multi(r_flat)
    if model.encoding == "onehot":
        if sv_par:
            return _accum_onehot_ref_multi_small_q_f64(
                q_p, r_p, sv_p, model.dual_coef, mult_lut_2d, seq_len, n_chunks
            )
        return _accum_onehot_ref_multi_f64(q_p, r_p, sv_p, model.dual_coef, mult_lut_2d, seq_len)
    q_nz = pack_nonzero_mask_multi(q_p, "r_treatment")
    r_nz = pack_nonzero_mask_multi(r_p, "r_treatment")
    if sv_par:
        return _accum_rtreatment_ref_multi_small_q_f64(
            q_p, q_nz, r_p, r_nz, sv_p, model.dual_coef, mult_lut_2d, seq_len, n_chunks
        )
    return _accum_rtreatment_ref_multi_f64(
        q_p, q_nz, r_p, r_nz, sv_p, model.dual_coef, mult_lut_2d, seq_len
    )


def ism(
    model: HarpeSVR,
    sequences: Sequence[str] | np.ndarray,
    *,
    backend: BackendName = "auto",
    space: AttrSpace = "output",
    dtype: str | np.dtype | type = np.float64,
    allow_ambiguous: bool = False,
    batch_size: int | None = None,
) -> np.ndarray:
    """Compute exact single-base In-Silico Mutagenesis (ISM) deltas in a single pass.

    Returns an array of shape ``(N, 4, L)`` where entry ``[i, b, p]`` is
    ``score(seq_i with pos p mutated to base b) - score(seq_i)`` for
    ``b in {0: A, 1: C, 2: G, 3: T}`` (always ``0.0`` at the reference base).
    When ``allow_ambiguous=True``, sequences containing non-ACGT bases receive ``NaN``.
    """
    _validate_space(space)
    codes, valid_mask = encode_uint8(
        sequences, expected_length=model.seq_length, allow_ambiguous=allow_ambiguous
    )
    out_dtype = np.dtype(dtype)
    n_total, seq_len = codes.shape
    if n_total == 0:
        return np.empty((0, 4, seq_len), dtype=out_dtype)

    all_valid = bool(np.all(valid_mask))
    valid_codes = codes if all_valid else codes[valid_mask]
    n_q = valid_codes.shape[0]
    if n_q == 0:
        _resolve_attr_backend(model, backend, 0)
        return np.full((n_total, 4, seq_len), np.nan, dtype=out_dtype)

    resolved = _resolve_attr_backend(model, backend, n_q)
    eff_batch = _resolve_attr_batch_size(batch_size, seq_len)

    pos_dist = build_pos_dist_table(seq_len, model.encoding).astype(np.float64)
    # Factor table F[p, ref, alt, sv_base] = exp(-gamma * (d(alt, sv) - d(ref, sv))) - 1
    diff_d = pos_dist[:, None, :, :] - pos_dist[:, :, None, :]  # (L, ref=4, alt=4, sv=4)
    factors = np.expm1(-model.gamma * diff_d)  # (L, 4, 4, 4)

    if model.encoding == "onehot":
        lut_host = np.exp(-2.0 * model.gamma * np.arange(seq_len + 1, dtype=np.float64))
    else:
        lut_host = build_exp_lut(model.gamma, seq_len, dtype=np.float64)

    d_lut = None
    if resolved == "cupy":
        import cupy as cp

        d_lut = cp.asarray(lut_host, dtype=cp.float64)

    valid_out = np.empty((n_q, 4, seq_len), dtype=out_dtype)
    p_idx = np.arange(seq_len)[None, :]
    for start in range(0, n_q, eff_batch):
        end = min(start + eff_batch, n_q)
        codes_b = valid_codes[start:end]
        b_n = end - start
        m_mat = _accum_ism_batch(model, codes_b, resolved, lut_host, d_lut=d_lut)
        f_sel = factors[p_idx, codes_b]  # (b_n, L, 4, 4)
        delta_lin = np.einsum("nlab,nlb->nal", f_sel, np.swapaxes(m_mat, 1, 2)) * model.y_scale

        if space == "output" and model.target_transform == "log1p":
            ref_lin = (model.intercept + np.sum(m_mat[:, :, 0], axis=1)) * model.y_scale + model.y_center
            ref_out = np.expm1(ref_lin)[:, None, None]
            deltas = np.expm1(ref_lin[:, None, None] + delta_lin) - ref_out
        else:
            deltas = delta_lin

        row_idx = np.arange(b_n)[:, None]
        deltas[row_idx, codes_b, p_idx] = 0.0
        valid_out[start:end] = deltas.astype(out_dtype, copy=False)

    if all_valid:
        return valid_out
    out = np.full((n_total, 4, seq_len), np.nan, dtype=out_dtype)
    out[valid_mask] = valid_out
    return out


def _explain_with_references(
    model: HarpeSVR,
    codes: np.ndarray,
    ref_codes_3d: np.ndarray,
    *,
    mode: ExplainMode,
    resolved: str,
    space: AttrSpace,
    out_dtype: np.dtype,
    batch_size: int | None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Compute exact DeepLIFT attributions against concrete reference sequences ``[N, K, L]``."""
    n_q, n_ref, seq_len = ref_codes_3d.shape
    eff_batch = _resolve_attr_batch_size(batch_size, seq_len)
    q_batch = max(1, eff_batch // n_ref)

    mult_lut_2d, pos_dist = _build_ref_mult_lut(model.gamma, seq_len, model.encoding)
    d_lut = None
    if resolved == "cupy":
        import cupy as cp

        d_lut = cp.asarray(mult_lut_2d, dtype=cp.float64)

    need_log1p = space == "output" and model.target_transform == "log1p"
    p_idx = np.arange(seq_len)[None, :]

    hyp_out = np.empty((n_q, 4, seq_len), dtype=out_dtype) if mode in ("hypothetical", "both") else None
    imp_out = np.empty((n_q, 4, seq_len), dtype=out_dtype) if mode in ("importance", "both") else None

    for q_start in range(0, n_q, q_batch):
        q_end = min(q_start + q_batch, n_q)
        b_q = q_end - q_start
        b_pairs = b_q * n_ref
        codes_b = codes[q_start:q_end]
        q_flat = np.ascontiguousarray(np.repeat(codes_b, n_ref, axis=0), dtype=np.uint8)
        r_flat = np.ascontiguousarray(
            ref_codes_3d[q_start:q_end].reshape(b_pairs, seq_len), dtype=np.uint8
        )

        g_mat = _accum_explain_ref_batch(
            model, q_flat, r_flat, resolved, mult_lut_2d, eff_batch, d_lut=d_lut
        )

        # H[j, b, p] = y_scale * sum_a G[j, a, p] * (d_p(b, a) - d_p(r[j, p], a))
        s_mat = np.einsum("jap,pba->jbp", g_mat, pos_dist)
        row_p = np.arange(b_pairs)[:, None]
        s_ref = s_mat[row_p, r_flat, p_idx]
        hyp_pairs = (s_mat - s_ref[:, None, :]) * model.y_scale

        if need_log1p:
            f_lin_q = model._predict_core(
                codes_b, resolved, np.dtype(np.float64), None, apply_transform=False
            )
            f_lin_q_pairs = np.repeat(f_lin_q, n_ref)
            delta_lin = np.sum(hyp_pairs[row_p, q_flat, p_idx], axis=1)
            f_lin_r_pairs = f_lin_q_pairs - delta_lin
            delta_out = np.expm1(f_lin_q_pairs) - np.expm1(f_lin_r_pairs)
            safe_d = np.where(np.abs(delta_lin) > 1e-12, delta_lin, 1.0)
            scale = np.where(np.abs(delta_lin) > 1e-12, delta_out / safe_d, np.exp(f_lin_q_pairs))
            hyp_pairs = hyp_pairs * scale[:, None, None]

        hyp_b = hyp_pairs.reshape(b_q, n_ref, 4, seq_len).mean(axis=1)
        if hyp_out is not None:
            hyp_out[q_start:q_end] = hyp_b.astype(out_dtype, copy=False)
        if imp_out is not None:
            imp_b = np.zeros_like(hyp_b)
            row_q = np.arange(b_q)[:, None]
            imp_b[row_q, codes_b, p_idx] = hyp_b[row_q, codes_b, p_idx]
            imp_out[q_start:q_end] = imp_b.astype(out_dtype, copy=False)

    if mode == "hypothetical":
        assert hyp_out is not None
        return hyp_out
    if mode == "both":
        assert imp_out is not None and hyp_out is not None
        return imp_out, hyp_out
    assert imp_out is not None
    return imp_out


def explain(
    model: HarpeSVR,
    sequences: Sequence[str] | np.ndarray,
    *,
    mode: ExplainMode = "importance",
    reference: str | Sequence[str] | Sequence[Sequence[str]] | np.ndarray | None = "uniform",
    reference_mode: ReferenceMode = "auto",
    n_shuffles: int = 10,
    random_state: int = 42,
    backend: BackendName = "auto",
    space: AttrSpace = "output",
    dtype: str | np.dtype | type = np.float64,
    allow_ambiguous: bool = False,
    batch_size: int | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Compute exact GkmExplain / DeepLIFT base-level attributions in a single pass.

    Parameters
    ----------
    model : HarpeSVR
        Trained or official HARPE-SVR model (``onehot`` or ``r_treatment``).
    sequences : Sequence[str] | np.ndarray
        Fixed-length DNA strings or ``uint8[N, L]`` array.
    mode : {"importance", "hypothetical", "both"}
        - ``"hypothetical"``: ``[N, 4, L]`` hypothetical contribution scores for all 4 bases
          at every position (exact zero mean across A/C/G/T under ``reference="uniform"``,
          TF-MoDISco compatible; anchored to the reference base(s) under concrete references).
        - ``"importance"``: ``hypothetical * onehot(seq)``, satisfying exact completeness
          ``attr[i].sum() == model.predict(seq_i) - baseline_score(model)`` under
          ``reference="uniform"``, or ``model.predict(seq_i) - mean_k model.predict(ref_ik)``
          under concrete reference sequences / ``"dinuc_shuffle"``.
        - ``"both"``: returns ``(importance, hypothetical)`` from a single support-vector pass.
    reference : "uniform" | "dinuc_shuffle" | str | Sequence[str] | Sequence[Sequence[str]] | ndarray | None
        Baseline reference:
        - ``"uniform"`` (or ``None``, default): exact analytical uniform-base expectation.
        - ``"dinuc_shuffle"``: average exact attributions across ``n_shuffles`` Altschul–Erickson
          dinucleotide-preserving shuffles per query sequence.
        - Single DNA string (or 1D code array): broadcast to all queries (e.g., WT vs. mutants).
        - Flat sequence of ``M`` strings (or 2D ``[M, L]`` array): controlled by ``reference_mode``.
        - Nested ``Sequence[Sequence[str]]`` of shape ``(N, K)`` or 3D ``uint8[N, K, L]`` array:
          ``K`` concrete references per query, averaged.
    reference_mode : {"auto", "paired", "broadcast"}
        Disambiguates flat reference lists / 2D arrays:
        - ``"paired"``: require ``M == N`` and pair 1-to-1 (raises ``ValueError`` otherwise).
        - ``"broadcast"``: average all ``M`` references as a shared background panel for every query.
        - ``"auto"`` (default): pair 1-to-1 when ``M == N``, broadcast otherwise.
    n_shuffles : int
        Number of dinucleotide shuffles per sequence when ``reference="dinuc_shuffle"``.
    random_state : int
        Random seed used when ``reference="dinuc_shuffle"``.
    space : {"output", "linear"}
        For ``target_transform="log1p"`` models, ``"output"`` rescales attributions via
        the exact DeepLIFT rule so completeness holds in raw ``expm1`` activity space;
        ``"linear"`` returns attributions in ``log1p`` energy space.
    allow_ambiguous : bool
        If True, queries (or references) containing non-ACGT characters return ``NaN``
        attribution slices instead of raising ``ValueError``.
    batch_size : int | None
        Optional maximum number of query/reference items processed per GPU/host batch
        (defaults to an automatic 128 MB intermediate VRAM budget).
    """
    if mode not in ("importance", "hypothetical", "both"):
        raise ValueError(f"mode must be 'importance', 'hypothetical', or 'both', got {mode!r}.")
    if reference_mode not in ("auto", "paired", "broadcast"):
        raise ValueError(
            f"reference_mode must be 'auto', 'paired', or 'broadcast', got {reference_mode!r}."
        )
    _validate_space(space)

    codes, q_valid = encode_uint8(
        sequences, expected_length=model.seq_length, allow_ambiguous=allow_ambiguous
    )
    out_dtype = np.dtype(dtype)
    n_total, seq_len = codes.shape
    if n_total == 0:
        empty = np.empty((0, 4, seq_len), dtype=out_dtype)
        return (empty, empty.copy()) if mode == "both" else empty

    ref_codes_3d = _resolve_reference_codes(
        reference,
        codes,
        reference_mode=reference_mode,
        n_shuffles=n_shuffles,
        random_state=random_state,
        allow_ambiguous=allow_ambiguous,
    )
    if ref_codes_3d is not None:
        valid_mask = q_valid & np.all(ref_codes_3d < 4, axis=(1, 2))
    else:
        valid_mask = q_valid

    all_valid = bool(np.all(valid_mask))
    valid_codes = codes if all_valid else codes[valid_mask]
    n_q = valid_codes.shape[0]
    if n_q == 0:
        _resolve_attr_backend(model, backend, 0)
        nan_arr = np.full((n_total, 4, seq_len), np.nan, dtype=out_dtype)
        return (nan_arr, nan_arr.copy()) if mode == "both" else nan_arr

    valid_refs = (
        None
        if ref_codes_3d is None
        else (ref_codes_3d if all_valid else ref_codes_3d[valid_mask])
    )
    n_work = n_q * valid_refs.shape[1] if valid_refs is not None else n_q
    resolved = _resolve_attr_backend(model, backend, n_work)

    if valid_refs is not None:
        valid_res = _explain_with_references(
            model,
            valid_codes,
            valid_refs,
            mode=mode,
            resolved=resolved,
            space=space,
            out_dtype=out_dtype,
            batch_size=batch_size,
        )
        if all_valid:
            return valid_res
        if mode == "both":
            assert isinstance(valid_res, tuple)
            imp_full = np.full((n_total, 4, seq_len), np.nan, dtype=out_dtype)
            hyp_full = np.full((n_total, 4, seq_len), np.nan, dtype=out_dtype)
            imp_full[valid_mask] = valid_res[0]
            hyp_full[valid_mask] = valid_res[1]
            return imp_full, hyp_full
        assert isinstance(valid_res, np.ndarray)
        full_arr = np.full((n_total, 4, seq_len), np.nan, dtype=out_dtype)
        full_arr[valid_mask] = valid_res
        return full_arr

    eff_batch = _resolve_attr_batch_size(batch_size, seq_len)
    mult_lut, delta_dist = _build_explain_luts(model.gamma, seq_len, model.encoding)
    d_lut = None
    if resolved == "cupy":
        import cupy as cp

        d_lut = cp.asarray(mult_lut, dtype=cp.float64)

    need_log1p = space == "output" and model.target_transform == "log1p"
    base_lin = baseline_score(model, space="linear") if need_log1p else 0.0
    p_idx = np.arange(seq_len)[None, :]

    hyp_out = np.empty((n_q, 4, seq_len), dtype=out_dtype) if mode in ("hypothetical", "both") else None
    imp_out = np.empty((n_q, 4, seq_len), dtype=out_dtype) if mode in ("importance", "both") else None

    for start in range(0, n_q, eff_batch):
        end = min(start + eff_batch, n_q)
        codes_b = valid_codes[start:end]
        b_n = end - start
        g_mat = _accum_explain_uniform_batch(model, codes_b, resolved, mult_lut, d_lut=d_lut)
        hyp_b = np.einsum("nap,pba->nbp", g_mat, delta_dist) * model.y_scale

        if need_log1p:
            row_idx = np.arange(b_n)[:, None]
            delta_lin = np.sum(hyp_b[row_idx, codes_b, p_idx], axis=1)
            f_lin = base_lin + delta_lin
            delta_out = np.expm1(f_lin) - np.expm1(base_lin)
            safe_d = np.where(np.abs(delta_lin) > 1e-12, delta_lin, 1.0)
            scale = np.where(np.abs(delta_lin) > 1e-12, delta_out / safe_d, np.exp(base_lin))
            hyp_b = hyp_b * scale[:, None, None]

        if hyp_out is not None:
            hyp_out[start:end] = hyp_b.astype(out_dtype, copy=False)
        if imp_out is not None:
            imp_b = np.zeros_like(hyp_b)
            row_idx = np.arange(b_n)[:, None]
            imp_b[row_idx, codes_b, p_idx] = hyp_b[row_idx, codes_b, p_idx]
            imp_out[start:end] = imp_b.astype(out_dtype, copy=False)

    if not all_valid:
        if hyp_out is not None:
            full_h = np.full((n_total, 4, seq_len), np.nan, dtype=out_dtype)
            full_h[valid_mask] = hyp_out
            hyp_out = full_h
        if imp_out is not None:
            full_i = np.full((n_total, 4, seq_len), np.nan, dtype=out_dtype)
            full_i[valid_mask] = imp_out
            imp_out = full_i

    if mode == "hypothetical":
        assert hyp_out is not None
        return hyp_out
    if mode == "both":
        assert imp_out is not None and hyp_out is not None
        return imp_out, hyp_out
    assert imp_out is not None
    return imp_out


def explain_variants(
    model: HarpeSVR,
    wt_sequences: str | Sequence[str] | np.ndarray,
    alt_sequences: Sequence[str] | np.ndarray,
    *,
    mode: ExplainMode = "importance",
    backend: BackendName = "auto",
    space: AttrSpace = "output",
    dtype: str | np.dtype | type = np.float64,
    allow_ambiguous: bool = False,
    batch_size: int | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Decompose ``f(alt) - f(wt)`` across mutated positions via exact DeepLIFT.

    ``wt_sequences`` may be a single DNA string (or 1D code array) broadcast to all
    ``alt_sequences``, or a paired sequence collection of the exact same length as
    ``alt_sequences``. Unmutated positions receive identically ``0.0`` importance,
    and for single-base mutants the mutated base importance equals the exact ISM delta.
    """
    is_single_wt = isinstance(wt_sequences, str) or (
        isinstance(wt_sequences, np.ndarray) and wt_sequences.ndim == 1
    )
    ref_mode: ReferenceMode = "broadcast" if is_single_wt else "paired"
    return explain(
        model,
        alt_sequences,
        mode=mode,
        reference=wt_sequences,
        reference_mode=ref_mode,
        backend=backend,
        space=space,
        dtype=dtype,
        allow_ambiguous=allow_ambiguous,
        batch_size=batch_size,
    )
