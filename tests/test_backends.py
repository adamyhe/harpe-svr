"""Numerical equivalence tests across sklearn, NumPy, Numba, LUT, and CuPy backends."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.svm import SVR

from harpe_svr.backends import cupy_available, numba_available
from harpe_svr.encoding import decode_uint8, encode_features, reverse_complement
from harpe_svr.io import from_sklearn_svr
from harpe_svr.model import score_promoters


def _fit_reference_svr(seq_len: int, encoding: str, n_train: int = 300, seed: int = 42):
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 4, size=(n_train, seq_len), dtype=np.uint8)
    x = encode_features(codes, encoding=encoding, dtype=np.float64)
    # Smooth nonlinear target depending on motif positions and pairwise interactions
    y = (
        1.5 * (codes[:, 0] == 3)
        + 1.2 * (codes[:, 1] == 0)
        - 0.8 * (codes[:, -1] == 1)
        + 2.0 * ((codes[:, 2] == 2) & (codes[:, 3] == 1))
        + rng.normal(0.0, 0.25, size=n_train)
    )
    est = SVR(kernel="rbf", C=10.0, gamma=0.1, epsilon=0.1)
    est.fit(x, y)
    model = from_sklearn_svr(est, encoding=encoding, name=f"test_{encoding}_{seq_len}")
    return est, model


@pytest.mark.parametrize(
    ("encoding", "seq_len"),
    [
        ("onehot", 10),
        ("onehot", 14),
        ("r_treatment", 12),
        ("r_treatment", 19),
    ],
)
def test_backends_match_sklearn_exact(encoding: str, seq_len: int) -> None:
    est, model = _fit_reference_svr(seq_len=seq_len, encoding=encoding)
    rng = np.random.default_rng(999)
    q_codes = rng.integers(0, 4, size=(120, seq_len), dtype=np.uint8)
    # Include deliberate duplicates to exercise deduplication
    q_codes = np.vstack([q_codes, q_codes[:20]])
    q_seqs = decode_uint8(q_codes)

    expected = est.predict(encode_features(q_codes, encoding=encoding, dtype=np.float64))

    pred_np64 = model.predict(q_seqs, backend="numpy", dtype="float64")
    np.testing.assert_allclose(pred_np64, expected, rtol=1e-12, atol=1e-12)

    pred_np32 = model.predict(q_seqs, backend="numpy", dtype="float32")
    np.testing.assert_allclose(pred_np32, expected, rtol=1e-4, atol=1e-4)

    if numba_available():
        pred_nb64 = model.predict(q_seqs, backend="numba", dtype="float64")
        np.testing.assert_allclose(pred_nb64, expected, rtol=1e-12, atol=1e-12)

        pred_nb32 = model.predict(q_seqs, backend="numba", dtype="float32")
        np.testing.assert_allclose(pred_nb32, expected, rtol=1e-4, atol=1e-4)

    if cupy_available():
        pred_cp64 = model.predict(q_seqs, backend="cupy", dtype="float64")
        np.testing.assert_allclose(pred_cp64, expected, rtol=1e-12, atol=1e-12)

        pred_cp32 = model.predict(q_seqs, backend="cupy", dtype="float32")
        np.testing.assert_allclose(pred_cp32, expected, rtol=1e-4, atol=1e-4)


def test_long_sequence_fallback_numba_and_numpy() -> None:
    # L = 36 > 32 exercises the general uint8 distance-table Numba kernel
    est, model = _fit_reference_svr(seq_len=36, encoding="r_treatment", n_train=150)
    rng = np.random.default_rng(55)
    q_codes = rng.integers(0, 4, size=(40, 36), dtype=np.uint8)
    expected = est.predict(encode_features(q_codes, encoding="r_treatment", dtype=np.float64))

    pred_np = model.predict(q_codes, backend="numpy", dtype="float64")
    np.testing.assert_allclose(pred_np, expected, rtol=1e-12, atol=1e-12)

    if numba_available():
        pred_nb = model.predict(q_codes, backend="numba", dtype="float64")
        np.testing.assert_allclose(pred_nb, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("encoding", ["onehot", "r_treatment"])
def test_exact_lut_matches_direct_prediction(encoding: str) -> None:
    est, model = _fit_reference_svr(seq_len=6, encoding=encoding, n_train=120)
    model.build_lut(dtype="float64")
    assert model.has_lut

    rng = np.random.default_rng(321)
    q_codes = rng.integers(0, 4, size=(200, 6), dtype=np.uint8)
    expected = est.predict(encode_features(q_codes, encoding=encoding, dtype=np.float64))
    pred_lut = model.predict(q_codes, backend="lut", dtype="float64")
    np.testing.assert_allclose(pred_lut, expected, rtol=1e-12, atol=1e-12)


def test_ambiguous_bases_and_scan_both_strands() -> None:
    _, model = _fit_reference_svr(seq_len=10, encoding="onehot", n_train=100)
    scores = model.predict(["ACGTACGTAC", "ACGTNCGTAC"], allow_ambiguous=True)
    assert np.isfinite(scores[0])
    assert np.isnan(scores[1])

    dna = "ACGTACGTACGTNNTTGGCCAATTGGCCA"
    both = model.scan(dna, stride=1, strand="both", dtype="float64")
    pos_fwd, sc_fwd = both["+"]
    pos_rev, sc_rev = both["-"]
    assert len(pos_fwd) == len(dna) - 10 + 1
    assert np.array_equal(pos_fwd, pos_rev)

    # Verify forward and reverse scores at valid positions directly
    valid_p = 0
    direct_fwd = model.predict([dna[valid_p : valid_p + 10]], dtype="float64")[0]
    direct_rev = model.predict([reverse_complement(dna[valid_p : valid_p + 10])], dtype="float64")[0]
    assert np.isclose(sc_fwd[valid_p], direct_fwd, atol=1e-12)
    assert np.isclose(sc_rev[valid_p], direct_rev, atol=1e-12)
    # Windows overlapping 'NN' (indices 12, 13) must be NaN
    assert np.isnan(sc_fwd[5])
    assert np.isnan(sc_rev[5])


def test_score_promoters_multi_model() -> None:
    _, tata = _fit_reference_svr(seq_len=12, encoding="r_treatment", n_train=80, seed=1)
    tata.tss_start, tata.tss_end = -32, -21
    _, inr = _fit_reference_svr(seq_len=10, encoding="onehot", n_train=80, seed=2)
    inr.tss_start, inr.tss_end = -4, 6
    _, dpr = _fit_reference_svr(seq_len=19, encoding="r_treatment", n_train=80, seed=3)
    dpr.tss_start, dpr.tss_end = 17, 35

    rng = np.random.default_rng(10)
    promoters = decode_uint8(rng.integers(0, 4, size=(15, 100), dtype=np.uint8))
    res = score_promoters(
        promoters, tss_offset=50, models={"tata": tata, "inr": inr, "dpr": dpr}
    )
    assert set(res.keys()) == {"tata", "inr", "dpr"}
    for arr in res.values():
        assert arr.shape == (15,)
        assert np.all(np.isfinite(arr))
