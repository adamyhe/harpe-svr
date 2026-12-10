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
    extract_tss_window,
    pack_2bit,
    pack_nonzero_mask,
    reverse_complement,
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
    codes, valid, pos = extract_sliding_windows("ACGTNACGTA", window=4, stride=1)
    assert list(pos) == [0, 1, 2, 3, 4, 5, 6]
    assert list(valid) == [True, False, False, False, False, True, True]
    assert decode_uint8(codes[valid]) == ["ACGT", "ACGT", "CGTA"]
