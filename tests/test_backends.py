"""Numerical equivalence tests across sklearn, Numba, LUT, and CuPy backends."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.svm import SVR

from harpe_svr.backends import cupy_available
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

    pred_nb64 = model.predict(q_seqs, backend="numba", dtype="float64")
    np.testing.assert_allclose(pred_nb64, expected, rtol=1e-12, atol=1e-12)

    pred_nb32 = model.predict(q_seqs, backend="numba", dtype="float32")
    np.testing.assert_allclose(pred_nb32, expected, rtol=1e-4, atol=1e-4)

    if cupy_available():
        pred_cp64 = model.predict(q_seqs, backend="cupy", dtype="float64")
        np.testing.assert_allclose(pred_cp64, expected, rtol=1e-12, atol=1e-12)

        pred_cp32 = model.predict(q_seqs, backend="cupy", dtype="float32")
        np.testing.assert_allclose(pred_cp32, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("encoding", ["onehot", "r_treatment"])
@pytest.mark.parametrize("seq_len", [36, 64, 70, 300])
def test_long_sequence_multiword_numba_and_cupy(encoding: str, seq_len: int) -> None:
    # Covers 2-word (36, 64), 3-word (70), and >8-word fallback (300 -> 10 words)
    n_train = 40 if seq_len >= 200 else 100
    est, model = _fit_reference_svr(seq_len=seq_len, encoding=encoding, n_train=n_train)
    rng = np.random.default_rng(55 + seq_len)
    q_unique = rng.integers(0, 4, size=(20, seq_len), dtype=np.uint8)
    # Include duplicates to exercise multi-word deduplication
    q_codes = np.vstack([q_unique, q_unique[:6]])
    expected = est.predict(encode_features(q_codes, encoding=encoding, dtype=np.float64))

    pred_nb = model.predict(q_codes, backend="numba", dtype="float64", deduplicate=True)
    pred_nb_nodup = model.predict(q_codes, backend="numba", dtype="float64", deduplicate=False)
    np.testing.assert_allclose(pred_nb, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pred_nb_nodup, expected, rtol=1e-12, atol=1e-12)

    if cupy_available():
        pred_cp64 = model.predict(q_codes, backend="cupy", dtype="float64", deduplicate=True)
        np.testing.assert_allclose(pred_cp64, expected, rtol=1e-12, atol=1e-12)
        pred_cp32 = model.predict(q_codes, backend="cupy", dtype="float32", deduplicate=False)
        np.testing.assert_allclose(pred_cp32, expected, rtol=1e-4, atol=1e-4)

    if seq_len <= 70:
        # Verify chunked iter_scan with both strands, ambiguous N, and non-ASCII matches scan()
        long_dna = "ACGT" * (seq_len // 2) + "N" + "TGCA" * (seq_len // 2) + "é" + "ACGT" * (seq_len // 4 + 2)
        both = model.scan(long_dna, stride=3, strand="both", dtype="float64")
        pos_f, sc_f = both["+"]
        pos_r, sc_r = both["-"]
        np.testing.assert_array_equal(pos_r, pos_f)
        chunked = list(model.iter_scan(long_dna, stride=3, strand="both", dtype="float64", chunk_size=4))
        ch_f_pos = np.concatenate([p for st, p, _ in chunked if st == "+"])
        ch_f_sc = np.concatenate([s for st, _, s in chunked if st == "+"])
        ch_r_sc = np.concatenate([s for st, _, s in chunked if st == "-"])
        np.testing.assert_array_equal(ch_f_pos, pos_f)
        np.testing.assert_allclose(ch_f_sc, sc_f, rtol=1e-12, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(ch_r_sc, sc_r, rtol=1e-12, atol=1e-12, equal_nan=True)
        assert np.any(np.isnan(sc_f)) and np.any(np.isfinite(sc_f))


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


    # Verify stride > 1 alignment and small chunk_size consistency
    both_s3 = model.scan(dna, stride=3, strand="both", dtype="float64", chunk_size=2)
    pos_f3, sc_f3 = both_s3["+"]
    pos_r3, sc_r3 = both_s3["-"]
    assert np.array_equal(pos_f3, pos_r3)
    assert list(pos_f3) == list(range(0, len(dna) - 10 + 1, 3))
    for p, sf, sr in zip(pos_f3, sc_f3, sc_r3):
        win = dna[p : p + 10]
        if "N" in win:
            assert np.isnan(sf) and np.isnan(sr)
        else:
            assert np.isclose(sf, model.predict([win], dtype="float64")[0], atol=1e-12)
            assert np.isclose(
                sr, model.predict([reverse_complement(win)], dtype="float64")[0], atol=1e-12
            )

    if cupy_available():
        both_gpu = model.scan(dna, stride=3, strand="both", backend="cupy", dtype="float32", chunk_size=3)
        np.testing.assert_array_equal(both_gpu["+"][0], pos_f3)
        np.testing.assert_allclose(both_gpu["+"][1], sc_f3, rtol=1e-5, atol=1e-5, equal_nan=True)
        np.testing.assert_allclose(both_gpu["-"][1], sc_r3, rtol=1e-5, atol=1e-5, equal_nan=True)


@pytest.mark.parametrize("encoding", ["onehot", "r_treatment"])
@pytest.mark.parametrize("seq_len", [12, 40])
def test_numba_sv_parallel_small_batch_matches_large(encoding: str, seq_len: int) -> None:
    from harpe_svr.model import HarpeSVR

    rng = np.random.default_rng(77 + seq_len)
    n_sv = 4500  # >= 4096 triggers SV-parallel path for n_q <= 16
    model = HarpeSVR(
        sv_codes=rng.integers(0, 4, size=(n_sv, seq_len), dtype=np.uint8),
        dual_coef=rng.normal(0.0, 1.0, size=n_sv),
        intercept=0.25,
        gamma=0.1,
        encoding=encoding,
        seq_length=seq_len,
    )
    q = rng.integers(0, 4, size=(20, seq_len), dtype=np.uint8)
    p_large = model.predict(q, backend="numba", dtype="float64", deduplicate=False)
    p_small1 = model.predict(q[:1], backend="numba", dtype="float64", deduplicate=False)
    p_small5 = model.predict(q[:5], backend="numba", dtype="float64", deduplicate=False)
    np.testing.assert_allclose(p_small1, p_large[:1], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(p_small5, p_large[:5], rtol=1e-11, atol=1e-11)


def test_score_promoters_multi_model() -> None:
    _, tata = _fit_reference_svr(seq_len=12, encoding="r_treatment", n_train=80, seed=1)
    tata.tss_start, tata.tss_end = -32, -21
    _, inr = _fit_reference_svr(seq_len=10, encoding="onehot", n_train=80, seed=2)
    inr.tss_start, inr.tss_end = -4, 6
    _, dpr = _fit_reference_svr(seq_len=19, encoding="r_treatment", n_train=80, seed=3)
    dpr.tss_start, dpr.tss_end = 17, 35

    rng = np.random.default_rng(10)
    promoters = decode_uint8(rng.integers(0, 4, size=(15, 100), dtype=np.uint8))
    # Pass an iterator to verify it isn't exhausted after the first model
    res = score_promoters(
        (p for p in promoters), tss_offset=50, models={"tata": tata, "inr": inr, "dpr": dpr}
    )
    assert set(res.keys()) == {"tata", "inr", "dpr"}
    for arr in res.values():
        assert arr.shape == (15,)
        assert np.all(np.isfinite(arr))

    # Duplicate names in a sequence of models must raise ValueError
    with pytest.raises(ValueError, match="Duplicate model name"):
        score_promoters(promoters, tss_offset=50, models=[tata, tata])


def test_model_validation_auto_backend_and_gpu_cache() -> None:
    from harpe_svr.model import _AUTO_CUPY_WORK_THRESHOLD, HarpeSVR

    valid_sv = np.zeros((4, 6), dtype=np.uint8)
    valid_coef = np.ones(4, dtype=np.float64)

    with pytest.raises(ValueError, match="seq_length"):
        HarpeSVR(np.empty((4, 0), dtype=np.uint8), valid_coef, 0.0, 0.1, "onehot", 0)
    with pytest.raises(ValueError, match="valid nucleotide codes"):
        HarpeSVR(np.full((4, 6), 4, dtype=np.uint8), valid_coef, 0.0, 0.1, "onehot", 6)
    with pytest.raises(ValueError, match="gamma"):
        HarpeSVR(valid_sv, valid_coef, 0.0, -0.1, "onehot", 6)
    with pytest.raises(ValueError, match="gamma"):
        HarpeSVR(valid_sv, valid_coef, 0.0, float("nan"), "onehot", 6)
    with pytest.raises(ValueError, match="intercept"):
        HarpeSVR(valid_sv, valid_coef, float("inf"), 0.1, "onehot", 6)

    m = HarpeSVR(valid_sv, valid_coef, 0.0, 0.1, "onehot", 6)
    # Small work stays on numba; large work auto-selects cupy when available
    assert m._resolve_backend("auto", n_queries=10) == "numba"
    big_n = _AUTO_CUPY_WORK_THRESHOLD // m.n_support + 1
    assert m._resolve_backend("auto", n_queries=big_n) == ("cupy" if cupy_available() else "numba")

    if cupy_available():
        _ = m.predict(["ACGTAC"], backend="cupy")
        assert len(m._gpu_cache) > 0
        m.clear_gpu_cache()
        assert len(m._gpu_cache) == 0

    m.build_lut()
    assert m._resolve_backend("auto", n_queries=big_n) == "lut"


def test_score_variants_broadcast_and_paired() -> None:
    from harpe_svr import score_variants

    _, model = _fit_reference_svr(seq_len=10, encoding="onehot", n_train=80, seed=17)
    wt = "ACGTACGTAC"
    alts = ["ACGTACGTAC", "TCGTACGTAC", "ACGTACGTAT"]

    res = model.score_variants(wt, alts, dtype="float64")
    expected_wt = model.predict([wt], dtype="float64")[0]
    expected_alt = model.predict(alts, dtype="float64")
    np.testing.assert_allclose(res["wt"], np.full(3, expected_wt), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res["alt"], expected_alt, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res["delta"], expected_alt - expected_wt, rtol=1e-12, atol=1e-12)
    assert res["delta"][0] == pytest.approx(0.0, abs=1e-13)

    # Paired WT list + top-level helper + rounding
    wt_list = [wt, "TCGTACGTAC", wt]
    res_paired = score_variants(model, wt_list, alts, round_digits=3)
    assert res_paired["delta"][0] == 0.0
    assert res_paired["delta"][1] == 0.0
    assert res_paired["delta"][2] == pytest.approx(round(float(res["delta"][2]), 3))

    # Empty alt list with broadcast WT
    empty = model.score_variants(wt, [])
    assert empty["wt"].shape == (0,) and empty["delta"].shape == (0,)

    # Length mismatch must raise ValueError
    with pytest.raises(ValueError, match="wt_sequences length"):
        model.score_variants([wt, wt], alts)
