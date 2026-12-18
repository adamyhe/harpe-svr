"""Tests for DNA encoding, bit-packing, and TSS-relative slicing."""

from __future__ import annotations

import numpy as np
import pytest

from harpe_svr.encoding import (
    build_pos_dist_table,
    decode_sv_matrix,
    decode_uint8,
    encode_features,
    encode_uint8,
    extract_sliding_windows,
    extract_sliding_windows_packed,
    extract_tss_window,
    pack_2bit,
    pack_2bit_multi,
    pack_nonzero_mask,
    pack_nonzero_mask_multi,
    reverse_complement,
    reverse_complement_uint8,
    tss_slice_bounds,
)


def test_tss_slice_bounds_all_official_windows() -> None:
    # Promoter of length 100 with +1 TSS at index 50
    assert tss_slice_bounds(-32, -21, 50) == (18, 30)  # TATA: 12 nt
    assert tss_slice_bounds(-4, 6, 50) == (46, 56)     # Inr10: 10 nt
    assert tss_slice_bounds(-5, 9, 50) == (45, 59)     # Inr14: 14 nt
    assert tss_slice_bounds(17, 35, 50) == (66, 85)    # DPR: 19 nt

    with pytest.raises(ValueError):
        tss_slice_bounds(0, 5, 50)
    with pytest.raises(ValueError):
        tss_slice_bounds(10, 5, 50)


def test_extract_tss_window() -> None:
    # Construct promoter where +1 TSS is at index 40
    seq = "A" * 8 + "TATATAAATATA" + "C" * 16 + "TCAC" + "ATTCGT" + "G" * 10 + "CGATCGATCGATCGATCGA" + "T" * 10
    assert extract_tss_window(seq, -32, -21, 40) == "TATATAAATATA"
    assert extract_tss_window(seq, -4, 6, 40) == "TCACATTCGT"
    assert extract_tss_window(seq, 17, 35, 40) == "CGATCGATCGATCGATCGA"


def test_encode_decode_uint8_and_ambiguous() -> None:
    seqs = ["ACGT", "tgca", "AAAA"]
    codes, mask = encode_uint8(seqs)
    assert codes.shape == (3, 4)
    assert np.all(mask)
    assert decode_uint8(codes) == ["ACGT", "TGCA", "AAAA"]

    with pytest.raises(ValueError):
        encode_uint8(["ACNT"])

    codes_amb, mask_amb = encode_uint8(["ACGT", "ACNT"], allow_ambiguous=True)
    assert list(mask_amb) == [True, False]
    assert codes_amb[1, 2] == 255


@pytest.mark.parametrize("encoding", ["onehot", "r_treatment"])
def test_feature_encode_and_sv_decode_roundtrip(encoding: str) -> None:
    rng = np.random.default_rng(123)
    codes = rng.integers(0, 4, size=(200, 19), dtype=np.uint8)
    feats = encode_features(codes, encoding=encoding, dtype=np.float64)
    expected_dim = 4 * 19 if encoding == "onehot" else 3 * 19 + 1
    assert feats.shape == (200, expected_dim)
    recovered = decode_sv_matrix(feats, encoding=encoding)
    np.testing.assert_array_equal(recovered, codes)


@pytest.mark.parametrize("encoding", ["onehot", "r_treatment"])
def test_bitpacked_squared_distance_matches_dense_features(encoding: str) -> None:
    rng = np.random.default_rng(7)
    a = rng.integers(0, 4, size=(40, 19), dtype=np.uint8)
    b = rng.integers(0, 4, size=(50, 19), dtype=np.uint8)

    fa = encode_features(a, encoding=encoding, dtype=np.float64)
    fb = encode_features(b, encoding=encoding, dtype=np.float64)
    dense_d2 = np.sum((fa[:, None, :] - fb[None, :, :]) ** 2, axis=2)

    pa = pack_2bit(a)
    pb = pack_2bit(b)
    mask_even = np.uint64(0x5555555555555555)

    def popcnt(x: np.uint64) -> int:
        return int(x).bit_count()

    if encoding == "onehot":
        packed_d2 = np.zeros((40, 50), dtype=np.float64)
        for i in range(40):
            for j in range(50):
                diff = pa[i] ^ pb[j]
                mm = (diff | (diff >> np.uint64(1))) & mask_even
                packed_d2[i, j] = 2 * popcnt(mm)
    else:
        nza = pack_nonzero_mask(pa, "r_treatment")
        nzb = pack_nonzero_mask(pb, "r_treatment")
        packed_d2 = np.zeros((40, 50), dtype=np.float64)
        for i in range(40):
            for j in range(50):
                diff = pa[i] ^ pb[j]
                mm = (diff | (diff >> np.uint64(1))) & mask_even
                packed_d2[i, j] = popcnt(mm) + popcnt(mm & nza[i] & nzb[j])

    np.testing.assert_array_equal(packed_d2, dense_d2)

    # Also verify pos_dist_table matches
    table = build_pos_dist_table(19, encoding)
    tab_d2 = np.zeros((40, 50), dtype=np.float64)
    for p in range(19):
        tab_d2 += table[p][a[:, p][:, None], b[:, p][None, :]]
    np.testing.assert_array_equal(tab_d2, dense_d2)


def test_reverse_complement_and_sliding_windows() -> None:
    assert reverse_complement("ACGTTN") == "NAACGT"
    assert reverse_complement("RYSWKMBDHVN") == "NBDHVKMWSRY"
    codes, valid, pos = extract_sliding_windows("ACGTNACGTA", window=4, stride=1)
    assert list(pos) == [0, 1, 2, 3, 4, 5, 6]
    assert list(valid) == [True, False, False, False, False, True, True]
    assert decode_uint8(codes[valid]) == ["ACGT", "ACGT", "CGTA"]
    rc_codes = reverse_complement_uint8(codes)
    assert decode_uint8(rc_codes[valid]) == ["ACGT", "ACGT", "TACG"]
    assert np.all(rc_codes[~valid].max(axis=1) == 255)


def test_encode_uint8_edge_cases_and_bytes_array() -> None:
    with pytest.raises(TypeError):
        encode_uint8("ACGT")  # type: ignore[arg-type]

    # NumPy S (ASCII bytes) array
    arr_s = np.array([b"ACGT", b"TGCA", b"AAAA"], dtype="S4")
    codes_s, mask_s = encode_uint8(arr_s)
    assert decode_uint8(codes_s) == ["ACGT", "TGCA", "AAAA"]
    assert np.all(mask_s)

    # Non-ASCII characters handled cleanly when allow_ambiguous=True
    codes_u, mask_u = encode_uint8(["ACGT", "ACéT"], allow_ambiguous=True)
    assert list(mask_u) == [True, False]
    assert codes_u[1, 2] == 255

    # Large pack_2bit (exercises Numba path) matches small-array NumPy path
    rng = np.random.default_rng(9)
    big = rng.integers(0, 4, size=(200, 19), dtype=np.uint8)
    packed_big = pack_2bit(big)
    for idx in (0, 50, 199):
        assert packed_big[idx] == pack_2bit(big[idx : idx + 1])[0]


@pytest.mark.parametrize("window", [10, 19, 32])
@pytest.mark.parametrize("stride", [1, 3])
def test_rolling_packed_sliding_windows_exact(window: int, stride: int) -> None:
    rng = np.random.default_rng(window * 10 + stride)
    dna_chars = np.array(list("ACGT"))[rng.integers(0, 4, size=120)]
    dna_chars[40] = "N"
    dna_chars[77] = "N"
    dna = "".join(dna_chars)

    codes, valid_ref, pos_ref = extract_sliding_windows(dna, window=window, stride=stride)
    fwd_ref = pack_2bit(codes)
    rev_ref = pack_2bit(reverse_complement_uint8(codes))

    fwd_p, rev_p, valid_p, pos_p = extract_sliding_windows_packed(
        dna, window=window, stride=stride, compute_rev=True
    )
    np.testing.assert_array_equal(pos_p, pos_ref)
    np.testing.assert_array_equal(valid_p, valid_ref)
    np.testing.assert_array_equal(fwd_p[valid_p], fwd_ref[valid_ref])
    np.testing.assert_array_equal(rev_p[valid_p], rev_ref[valid_ref])


@pytest.mark.parametrize("seq_len", [32, 33, 64, 65])
@pytest.mark.parametrize("encoding", ["onehot", "r_treatment"])
def test_pack_2bit_multi_boundaries_and_empty(seq_len: int, encoding: str) -> None:
    expected_words = (seq_len + 31) // 32
    empty = np.empty((0, seq_len), dtype=np.uint8)
    packed_empty = pack_2bit_multi(empty)
    assert packed_empty.shape == (0, expected_words)
    assert packed_empty.dtype == np.uint64
    nz_empty = pack_nonzero_mask_multi(packed_empty, encoding)
    assert nz_empty.shape == (0, expected_words)

    rng = np.random.default_rng(100 + seq_len)
    a = rng.integers(0, 4, size=(12, seq_len), dtype=np.uint8)
    b = rng.integers(0, 4, size=(15, seq_len), dtype=np.uint8)

    fa = encode_features(a, encoding=encoding, dtype=np.float64)
    fb = encode_features(b, encoding=encoding, dtype=np.float64)
    dense_d2 = np.sum((fa[:, None, :] - fb[None, :, :]) ** 2, axis=2)

    pa = pack_2bit_multi(a)
    pb = pack_2bit_multi(b)
    assert pa.shape == (12, expected_words)
    mask_even = np.uint64(0x5555555555555555)

    nza = pack_nonzero_mask_multi(pa, encoding)
    nzb = pack_nonzero_mask_multi(pb, encoding)
    packed_d2 = np.zeros((12, 15), dtype=np.float64)
    for i in range(12):
        for j in range(15):
            acc = 0
            for w in range(expected_words):
                diff = pa[i, w] ^ pb[j, w]
                mm = (diff | (diff >> np.uint64(1))) & mask_even
                if encoding == "onehot":
                    acc += 2 * int(mm).bit_count()
                else:
                    acc += int(mm).bit_count() + int(mm & nza[i, w] & nzb[j, w]).bit_count()
            packed_d2[i, j] = acc
    np.testing.assert_array_equal(packed_d2, dense_d2)


def test_extract_sliding_windows_non_ascii() -> None:
    codes, valid, pos = extract_sliding_windows("ACGTéACGTA", window=4, stride=1, allow_ambiguous=True)
    assert list(pos) == [0, 1, 2, 3, 4, 5, 6]
    assert list(valid) == [True, False, False, False, False, True, True]
    assert decode_uint8(codes[valid]) == ["ACGT", "ACGT", "CGTA"]
