"""Parallel Numba CPU inference backend using hardware POPCNT + register-blocked LUT kernels."""

from __future__ import annotations

import numpy as np
from llvmlite import ir
from numba import get_num_threads, njit, prange, types
from numba.extending import intrinsic

from harpe_svr.encoding import (
    build_exp_lut,
    pack_2bit,
    pack_2bit_multi,
    pack_nonzero_mask,
    pack_nonzero_mask_multi,
)
from harpe_svr.registry import EncodingType


@intrinsic
def _ctpop_u64(typingctx, val):
    """Emit LLVM's hardware ``llvm.ctpop.i64`` intrinsic (POPCNT / VPOPCNTQ / CNT)."""
    sig = types.int64(types.uint64)

    def codegen(context, builder, signature, args):
        i64 = ir.IntType(64)
        fnty = ir.FunctionType(i64, [i64])
        fn = builder.module.declare_intrinsic("llvm.ctpop", [i64], fnty)
        return builder.call(fn, args)

    return sig, codegen


@njit(parallel=True, cache=True)
def _score_onehot_packed_f64(
    q_packed: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    exp_lut_h: np.ndarray,
    intercept: float,
) -> np.ndarray:
    """Register-blocked (8 queries/block) exact one-hot RBF scorer."""
    n_q = q_packed.shape[0]
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    out = np.empty(n_q, dtype=np.float64)

    n_blocks = n_q // 8
    for b in prange(n_blocks):
        j = b * 8
        q0 = q_packed[j]
        q1 = q_packed[j + 1]
        q2 = q_packed[j + 2]
        q3 = q_packed[j + 3]
        q4 = q_packed[j + 4]
        q5 = q_packed[j + 5]
        q6 = q_packed[j + 6]
        q7 = q_packed[j + 7]
        a0 = intercept
        a1 = intercept
        a2 = intercept
        a3 = intercept
        a4 = intercept
        a5 = intercept
        a6 = intercept
        a7 = intercept
        for i in range(n_sv):
            sv = sv_packed[i]
            c = dual_coef[i]
            d0 = q0 ^ sv
            a0 += c * exp_lut_h[_ctpop_u64((d0 | (d0 >> one)) & mask_even)]
            d1 = q1 ^ sv
            a1 += c * exp_lut_h[_ctpop_u64((d1 | (d1 >> one)) & mask_even)]
            d2 = q2 ^ sv
            a2 += c * exp_lut_h[_ctpop_u64((d2 | (d2 >> one)) & mask_even)]
            d3 = q3 ^ sv
            a3 += c * exp_lut_h[_ctpop_u64((d3 | (d3 >> one)) & mask_even)]
            d4 = q4 ^ sv
            a4 += c * exp_lut_h[_ctpop_u64((d4 | (d4 >> one)) & mask_even)]
            d5 = q5 ^ sv
            a5 += c * exp_lut_h[_ctpop_u64((d5 | (d5 >> one)) & mask_even)]
            d6 = q6 ^ sv
            a6 += c * exp_lut_h[_ctpop_u64((d6 | (d6 >> one)) & mask_even)]
            d7 = q7 ^ sv
            a7 += c * exp_lut_h[_ctpop_u64((d7 | (d7 >> one)) & mask_even)]
        out[j] = a0
        out[j + 1] = a1
        out[j + 2] = a2
        out[j + 3] = a3
        out[j + 4] = a4
        out[j + 5] = a5
        out[j + 6] = a6
        out[j + 7] = a7

    for j in prange(n_blocks * 8, n_q):
        q = q_packed[j]
        acc = intercept
        for i in range(n_sv):
            d = q ^ sv_packed[i]
            acc += dual_coef[i] * exp_lut_h[_ctpop_u64((d | (d >> one)) & mask_even)]
        out[j] = acc
    return out


@njit(parallel=True, cache=True)
def _score_onehot_small_q_f64(
    q_packed: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    exp_lut_h: np.ndarray,
    intercept: float,
    n_chunks: int,
) -> np.ndarray:
    """SV-parallel scorer for small query batches (uses all CPU cores even for n_q=1)."""
    n_q = q_packed.shape[0]
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    chunk = (n_sv + n_chunks - 1) // n_chunks
    partials = np.zeros((n_chunks, n_q), dtype=np.float64)
    for t in prange(n_chunks):
        s0 = t * chunk
        s1 = min(s0 + chunk, n_sv)
        if s0 >= s1:
            continue
        for j in range(n_q):
            q = q_packed[j]
            acc = 0.0
            for i in range(s0, s1):
                d = q ^ sv_packed[i]
                acc += dual_coef[i] * exp_lut_h[_ctpop_u64((d | (d >> one)) & mask_even)]
            partials[t, j] = acc
    out = np.empty(n_q, dtype=np.float64)
    for j in range(n_q):
        s = intercept
        for t in range(n_chunks):
            s += partials[t, j]
        out[j] = s
    return out


@njit(parallel=True, cache=True)
def _score_rtreatment_packed_f64(
    q_packed: np.ndarray,
    q_nz: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    exp_lut: np.ndarray,
    intercept: float,
) -> np.ndarray:
    """Register-blocked (6 queries/block) single-POPCNT r_treatment RBF scorer.

    Uses disjoint even/odd bit packing: ``popcnt(mm | ((mm & qn & sn) << 1))``
    computes the exact squared Euclidean distance in one hardware POPCNT instruction,
    and derives ``sn`` on the fly in registers to save 33% memory bandwidth.
    """
    n_q = q_packed.shape[0]
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    out = np.empty(n_q, dtype=np.float64)

    n_blocks = n_q // 6
    for b in prange(n_blocks):
        j = b * 6
        q0 = q_packed[j]
        q1 = q_packed[j + 1]
        q2 = q_packed[j + 2]
        q3 = q_packed[j + 3]
        q4 = q_packed[j + 4]
        q5 = q_packed[j + 5]
        n0 = q_nz[j]
        n1 = q_nz[j + 1]
        n2 = q_nz[j + 2]
        n3 = q_nz[j + 3]
        n4 = q_nz[j + 4]
        n5 = q_nz[j + 5]
        a0 = intercept
        a1 = intercept
        a2 = intercept
        a3 = intercept
        a4 = intercept
        a5 = intercept
        for i in range(n_sv):
            sv = sv_packed[i]
            sn = ((sv | (sv >> one)) & mask_even) | one
            c = dual_coef[i]
            d0 = q0 ^ sv
            m0 = (d0 | (d0 >> one)) & mask_even
            a0 += c * exp_lut[_ctpop_u64(m0 | ((m0 & n0 & sn) << one))]
            d1 = q1 ^ sv
            m1 = (d1 | (d1 >> one)) & mask_even
            a1 += c * exp_lut[_ctpop_u64(m1 | ((m1 & n1 & sn) << one))]
            d2 = q2 ^ sv
            m2 = (d2 | (d2 >> one)) & mask_even
            a2 += c * exp_lut[_ctpop_u64(m2 | ((m2 & n2 & sn) << one))]
            d3 = q3 ^ sv
            m3 = (d3 | (d3 >> one)) & mask_even
            a3 += c * exp_lut[_ctpop_u64(m3 | ((m3 & n3 & sn) << one))]
            d4 = q4 ^ sv
            m4 = (d4 | (d4 >> one)) & mask_even
            a4 += c * exp_lut[_ctpop_u64(m4 | ((m4 & n4 & sn) << one))]
            d5 = q5 ^ sv
            m5 = (d5 | (d5 >> one)) & mask_even
            a5 += c * exp_lut[_ctpop_u64(m5 | ((m5 & n5 & sn) << one))]
        out[j] = a0
        out[j + 1] = a1
        out[j + 2] = a2
        out[j + 3] = a3
        out[j + 4] = a4
        out[j + 5] = a5

    for j in prange(n_blocks * 6, n_q):
        q = q_packed[j]
        qn = q_nz[j]
        acc = intercept
        for i in range(n_sv):
            sv = sv_packed[i]
            sn = ((sv | (sv >> one)) & mask_even) | one
            d = q ^ sv
            m = (d | (d >> one)) & mask_even
            acc += dual_coef[i] * exp_lut[_ctpop_u64(m | ((m & qn & sn) << one))]
        out[j] = acc
    return out


@njit(parallel=True, cache=True)
def _score_rtreatment_small_q_f64(
    q_packed: np.ndarray,
    q_nz: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    exp_lut: np.ndarray,
    intercept: float,
    n_chunks: int,
) -> np.ndarray:
    """SV-parallel r_treatment scorer for small query batches."""
    n_q = q_packed.shape[0]
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    chunk = (n_sv + n_chunks - 1) // n_chunks
    partials = np.zeros((n_chunks, n_q), dtype=np.float64)
    for t in prange(n_chunks):
        s0 = t * chunk
        s1 = min(s0 + chunk, n_sv)
        if s0 >= s1:
            continue
        for j in range(n_q):
            q = q_packed[j]
            qn = q_nz[j]
            acc = 0.0
            for i in range(s0, s1):
                sv = sv_packed[i]
                sn = ((sv | (sv >> one)) & mask_even) | one
                d = q ^ sv
                m = (d | (d >> one)) & mask_even
                acc += dual_coef[i] * exp_lut[_ctpop_u64(m | ((m & qn & sn) << one))]
            partials[t, j] = acc
    out = np.empty(n_q, dtype=np.float64)
    for j in range(n_q):
        s = intercept
        for t in range(n_chunks):
            s += partials[t, j]
        out[j] = s
    return out


@njit(parallel=True, cache=True)
def _score_onehot_multi_f64(
    q_packed: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    exp_lut_h: np.ndarray,
    intercept: float,
) -> np.ndarray:
    """Register-blocked (2 queries/block) multi-word 2-bit POPCNT scorer for onehot (L > 32)."""
    n_q, n_words = q_packed.shape
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    out = np.empty(n_q, dtype=np.float64)

    n_blocks = n_q // 2
    for b in prange(n_blocks):
        j = b * 2
        a0 = intercept
        a1 = intercept
        for i in range(n_sv):
            h0 = 0
            h1 = 0
            for w in range(n_words):
                sv = sv_packed[i, w]
                d0 = q_packed[j, w] ^ sv
                h0 += _ctpop_u64((d0 | (d0 >> one)) & mask_even)
                d1 = q_packed[j + 1, w] ^ sv
                h1 += _ctpop_u64((d1 | (d1 >> one)) & mask_even)
            c = dual_coef[i]
            a0 += c * exp_lut_h[h0]
            a1 += c * exp_lut_h[h1]
        out[j] = a0
        out[j + 1] = a1

    for j in prange(n_blocks * 2, n_q):
        acc = intercept
        for i in range(n_sv):
            h = 0
            for w in range(n_words):
                d = q_packed[j, w] ^ sv_packed[i, w]
                h += _ctpop_u64((d | (d >> one)) & mask_even)
            acc += dual_coef[i] * exp_lut_h[h]
        out[j] = acc
    return out


@njit(parallel=True, cache=True)
def _score_onehot_multi_small_q_f64(
    q_packed: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    exp_lut_h: np.ndarray,
    intercept: float,
    n_chunks: int,
) -> np.ndarray:
    """SV-parallel multi-word onehot scorer for small query batches (L > 32)."""
    n_q, n_words = q_packed.shape
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    chunk = (n_sv + n_chunks - 1) // n_chunks
    partials = np.zeros((n_chunks, n_q), dtype=np.float64)
    for t in prange(n_chunks):
        s0 = t * chunk
        s1 = min(s0 + chunk, n_sv)
        if s0 >= s1:
            continue
        for j in range(n_q):
            acc = 0.0
            for i in range(s0, s1):
                h = 0
                for w in range(n_words):
                    d = q_packed[j, w] ^ sv_packed[i, w]
                    h += _ctpop_u64((d | (d >> one)) & mask_even)
                acc += dual_coef[i] * exp_lut_h[h]
            partials[t, j] = acc
    out = np.empty(n_q, dtype=np.float64)
    for j in range(n_q):
        s = intercept
        for t in range(n_chunks):
            s += partials[t, j]
        out[j] = s
    return out


@njit(parallel=True, cache=True)
def _score_rtreatment_multi_f64(
    q_packed: np.ndarray,
    q_nz: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    exp_lut: np.ndarray,
    intercept: float,
) -> np.ndarray:
    """Register-blocked (2 queries/block) multi-word 2-bit POPCNT scorer for r_treatment (L > 32)."""
    n_q, n_words = q_packed.shape
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    out = np.empty(n_q, dtype=np.float64)

    n_blocks = n_q // 2
    for b in prange(n_blocks):
        j = b * 2
        a0 = intercept
        a1 = intercept
        for i in range(n_sv):
            sv0 = sv_packed[i, 0]
            sn0 = ((sv0 | (sv0 >> one)) & mask_even) | one
            d0 = q_packed[j, 0] ^ sv0
            m0 = (d0 | (d0 >> one)) & mask_even
            d2_0 = _ctpop_u64(m0 | ((m0 & q_nz[j, 0] & sn0) << one))
            d1 = q_packed[j + 1, 0] ^ sv0
            m1 = (d1 | (d1 >> one)) & mask_even
            d2_1 = _ctpop_u64(m1 | ((m1 & q_nz[j + 1, 0] & sn0) << one))
            for w in range(1, n_words):
                sv = sv_packed[i, w]
                sn = (sv | (sv >> one)) & mask_even
                d0 = q_packed[j, w] ^ sv
                m0 = (d0 | (d0 >> one)) & mask_even
                d2_0 += _ctpop_u64(m0 | ((m0 & q_nz[j, w] & sn) << one))
                d1 = q_packed[j + 1, w] ^ sv
                m1 = (d1 | (d1 >> one)) & mask_even
                d2_1 += _ctpop_u64(m1 | ((m1 & q_nz[j + 1, w] & sn) << one))
            c = dual_coef[i]
            a0 += c * exp_lut[d2_0]
            a1 += c * exp_lut[d2_1]
        out[j] = a0
        out[j + 1] = a1

    for j in prange(n_blocks * 2, n_q):
        acc = intercept
        for i in range(n_sv):
            sv0 = sv_packed[i, 0]
            sn0 = ((sv0 | (sv0 >> one)) & mask_even) | one
            d0 = q_packed[j, 0] ^ sv0
            m0 = (d0 | (d0 >> one)) & mask_even
            d2 = _ctpop_u64(m0 | ((m0 & q_nz[j, 0] & sn0) << one))
            for w in range(1, n_words):
                sv = sv_packed[i, w]
                sn = (sv | (sv >> one)) & mask_even
                d = q_packed[j, w] ^ sv
                m = (d | (d >> one)) & mask_even
                d2 += _ctpop_u64(m | ((m & q_nz[j, w] & sn) << one))
            acc += dual_coef[i] * exp_lut[d2]
        out[j] = acc
    return out


@njit(parallel=True, cache=True)
def _score_rtreatment_multi_small_q_f64(
    q_packed: np.ndarray,
    q_nz: np.ndarray,
    sv_packed: np.ndarray,
    dual_coef: np.ndarray,
    exp_lut: np.ndarray,
    intercept: float,
    n_chunks: int,
) -> np.ndarray:
    """SV-parallel multi-word r_treatment scorer for small query batches (L > 32)."""
    n_q, n_words = q_packed.shape
    n_sv = sv_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    chunk = (n_sv + n_chunks - 1) // n_chunks
    partials = np.zeros((n_chunks, n_q), dtype=np.float64)
    for t in prange(n_chunks):
        s0 = t * chunk
        s1 = min(s0 + chunk, n_sv)
        if s0 >= s1:
            continue
        for j in range(n_q):
            acc = 0.0
            for i in range(s0, s1):
                d2 = 0
                for w in range(n_words):
                    sv = sv_packed[i, w]
                    sn = (sv | (sv >> one)) & mask_even
                    if w == 0:
                        sn |= one
                    d = q_packed[j, w] ^ sv
                    m = (d | (d >> one)) & mask_even
                    d2 += _ctpop_u64(m | ((m & q_nz[j, w] & sn) << one))
                acc += dual_coef[i] * exp_lut[d2]
            partials[t, j] = acc
    out = np.empty(n_q, dtype=np.float64)
    for j in range(n_q):
        s = intercept
        for t in range(n_chunks):
            s += partials[t, j]
        out[j] = s
    return out


@njit(parallel=True, cache=True)
def _rbf_gram_onehot_packed_f64(
    a_packed: np.ndarray,
    b_packed: np.ndarray,
    exp_lut_h: np.ndarray,
) -> np.ndarray:
    n_a = a_packed.shape[0]
    n_b = b_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    out = np.empty((n_a, n_b), dtype=np.float64)
    for i in prange(n_a):
        ai = a_packed[i]
        for j in range(n_b):
            d = ai ^ b_packed[j]
            out[i, j] = exp_lut_h[_ctpop_u64((d | (d >> one)) & mask_even)]
    return out


@njit(parallel=True, cache=True)
def _rbf_gram_rtreatment_packed_f64(
    a_packed: np.ndarray,
    a_nz: np.ndarray,
    b_packed: np.ndarray,
    exp_lut: np.ndarray,
) -> np.ndarray:
    n_a = a_packed.shape[0]
    n_b = b_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    out = np.empty((n_a, n_b), dtype=np.float64)
    for i in prange(n_a):
        ai = a_packed[i]
        an = a_nz[i]
        for j in range(n_b):
            bj = b_packed[j]
            bn = ((bj | (bj >> one)) & mask_even) | one
            d = ai ^ bj
            m = (d | (d >> one)) & mask_even
            out[i, j] = exp_lut[_ctpop_u64(m | ((m & an & bn) << one))]
    return out


@njit(parallel=True, cache=True)
def _rbf_gram_onehot_multi_f64(
    a_packed: np.ndarray,
    b_packed: np.ndarray,
    exp_lut_h: np.ndarray,
) -> np.ndarray:
    """Multi-word 2-bit POPCNT RBF Gram matrix for onehot (L > 32)."""
    n_a, n_words = a_packed.shape
    n_b = b_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    out = np.empty((n_a, n_b), dtype=np.float64)
    for i in prange(n_a):
        for j in range(n_b):
            h = 0
            for w in range(n_words):
                d = a_packed[i, w] ^ b_packed[j, w]
                h += _ctpop_u64((d | (d >> one)) & mask_even)
            out[i, j] = exp_lut_h[h]
    return out


@njit(parallel=True, cache=True)
def _rbf_gram_rtreatment_multi_f64(
    a_packed: np.ndarray,
    a_nz: np.ndarray,
    b_packed: np.ndarray,
    exp_lut: np.ndarray,
) -> np.ndarray:
    """Multi-word 2-bit POPCNT RBF Gram matrix for r_treatment (L > 32)."""
    n_a, n_words = a_packed.shape
    n_b = b_packed.shape[0]
    mask_even = np.uint64(0x5555555555555555)
    one = np.uint64(1)
    out = np.empty((n_a, n_b), dtype=np.float64)
    for i in prange(n_a):
        for j in range(n_b):
            d2 = 0
            for w in range(n_words):
                bj = b_packed[j, w]
                bn = (bj | (bj >> one)) & mask_even
                if w == 0:
                    bn |= one
                d = a_packed[i, w] ^ bj
                m = (d | (d >> one)) & mask_even
                d2 += _ctpop_u64(m | ((m & a_nz[i, w] & bn) << one))
            out[i, j] = exp_lut[d2]
    return out


def rbf_gram_numba(
    a_codes: np.ndarray,
    b_codes: np.ndarray,
    gamma: float,
    encoding: EncodingType,
    *,
    a_packed: np.ndarray | None = None,
    b_packed: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact RBF kernel matrix ``K[len(a), len(b)]`` via Numba POPCNT/LUT kernels."""
    seq_len = a_codes.shape[1]
    if seq_len <= 32:
        if a_packed is None:
            a_packed = pack_2bit(a_codes)
        if b_packed is None:
            b_packed = pack_2bit(b_codes)
        if encoding == "onehot":
            exp_lut_h = np.exp(-2.0 * gamma * np.arange(seq_len + 1, dtype=np.float64))
            return _rbf_gram_onehot_packed_f64(a_packed, b_packed, exp_lut_h)
        if encoding == "r_treatment":
            a_nz = pack_nonzero_mask(a_packed, "r_treatment")
            exp_lut = build_exp_lut(gamma, seq_len, dtype=np.float64)
            return _rbf_gram_rtreatment_packed_f64(a_packed, a_nz, b_packed, exp_lut)
        raise ValueError(f"Unsupported encoding: {encoding!r}")

    if a_packed is None:
        a_packed = pack_2bit_multi(a_codes)
    if b_packed is None:
        b_packed = pack_2bit_multi(b_codes)
    if encoding == "onehot":
        exp_lut_h = np.exp(-2.0 * gamma * np.arange(seq_len + 1, dtype=np.float64))
        return _rbf_gram_onehot_multi_f64(a_packed, b_packed, exp_lut_h)
    if encoding == "r_treatment":
        a_nz = pack_nonzero_mask_multi(a_packed, "r_treatment")
        exp_lut = build_exp_lut(gamma, seq_len, dtype=np.float64)
        return _rbf_gram_rtreatment_multi_f64(a_packed, a_nz, b_packed, exp_lut)
    raise ValueError(f"Unsupported encoding: {encoding!r}")


def predict_numba(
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
    seq_len: int | None = None,
) -> np.ndarray:
    """Evaluate exact RBF SVR scores with parallel Numba hardware-POPCNT + LUT kernels.

    Always accumulates in ``float64`` (avoiding catastrophic cancellation on large-C
    HARPE models where ``sum(|dual_coef|) > 1e7``) at full speed, then casts the output
    to ``dtype``.
    """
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

    coef_f64 = np.ascontiguousarray(dual_coef, dtype=np.float64)
    n_sv = coef_f64.shape[0]
    _ = sv_nz  # Derived on-the-fly in registers for lower memory bandwidth
    n_chunks = min(64, max(1, int(get_num_threads()) * 2))

    if seq_len <= 32:
        if q_packed is None:
            assert query_codes is not None
            q_packed = pack_2bit(query_codes)
        if sv_packed is None:
            sv_packed = pack_2bit(sv_codes)

        use_sv_parallel = n_queries <= 16 and n_sv >= 4096

        if encoding == "onehot":
            exp_lut_h = np.exp(-2.0 * gamma * np.arange(seq_len + 1, dtype=np.float64))
            if use_sv_parallel:
                preds = _score_onehot_small_q_f64(
                    q_packed, sv_packed, coef_f64, exp_lut_h, float(intercept), n_chunks
                )
            else:
                preds = _score_onehot_packed_f64(
                    q_packed, sv_packed, coef_f64, exp_lut_h, float(intercept)
                )
        elif encoding == "r_treatment":
            q_nz = pack_nonzero_mask(q_packed, "r_treatment")
            exp_lut = build_exp_lut(gamma, seq_len, dtype=np.float64)
            if use_sv_parallel:
                preds = _score_rtreatment_small_q_f64(
                    q_packed, q_nz, sv_packed, coef_f64, exp_lut, float(intercept), n_chunks
                )
            else:
                preds = _score_rtreatment_packed_f64(
                    q_packed, q_nz, sv_packed, coef_f64, exp_lut, float(intercept)
                )
        else:
            raise ValueError(f"Unsupported encoding: {encoding!r}")
    else:
        if q_packed is None:
            assert query_codes is not None
            q_m = pack_2bit_multi(query_codes)
        else:
            q_m = q_packed
        sv_m = pack_2bit_multi(sv_codes) if sv_packed is None else sv_packed
        use_sv_parallel = n_queries <= 16 and n_sv >= 4096
        if encoding == "onehot":
            exp_lut_h = np.exp(-2.0 * gamma * np.arange(seq_len + 1, dtype=np.float64))
            if use_sv_parallel:
                preds = _score_onehot_multi_small_q_f64(
                    q_m, sv_m, coef_f64, exp_lut_h, float(intercept), n_chunks
                )
            else:
                preds = _score_onehot_multi_f64(q_m, sv_m, coef_f64, exp_lut_h, float(intercept))
        elif encoding == "r_treatment":
            q_nz_m = pack_nonzero_mask_multi(q_m, "r_treatment")
            exp_lut = build_exp_lut(gamma, seq_len, dtype=np.float64)
            if use_sv_parallel:
                preds = _score_rtreatment_multi_small_q_f64(
                    q_m, q_nz_m, sv_m, coef_f64, exp_lut, float(intercept), n_chunks
                )
            else:
                preds = _score_rtreatment_multi_f64(
                    q_m, q_nz_m, sv_m, coef_f64, exp_lut, float(intercept)
                )
        else:
            raise ValueError(f"Unsupported encoding: {encoding!r}")

    if y_scale != 1.0 or y_center != 0.0:
        preds = preds * float(y_scale) + float(y_center)
    return preds.astype(out_dtype, copy=False)
