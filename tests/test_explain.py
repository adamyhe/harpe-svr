"""Tests for single-pass exact ISM and GkmExplain/DeepLIFT attribution."""

from __future__ import annotations

import numpy as np
import pytest

from harpe_svr import (
    HarpeSVR,
    baseline_score,
    cupy_available,
    dinuc_shuffle,
    explain,
    ism,
)
from harpe_svr.encoding import decode_uint8


def _make_model(
    seq_len: int,
    encoding: str,
    target_transform: str = "none",
    n_sv: int = 80,
    seed: int = 123,
) -> HarpeSVR:
    rng = np.random.default_rng(seed)
    return HarpeSVR(
        sv_codes=rng.integers(0, 4, size=(n_sv, seq_len), dtype=np.uint8),
        dual_coef=rng.normal(0.0, 0.4, size=n_sv),
        intercept=0.35,
        gamma=0.1,
        encoding=encoding,  # type: ignore[arg-type]
        seq_length=seq_len,
        y_center=0.15,
        y_scale=1.25,
        target_transform=target_transform,  # type: ignore[arg-type]
    )


def _brute_force_ism(model: HarpeSVR, codes: np.ndarray) -> np.ndarray:
    n_q, seq_len = codes.shape
    ref = model.predict(codes, backend="numba", dtype="float64", deduplicate=False)
    out = np.zeros((n_q, 4, seq_len), dtype=np.float64)
    for p in range(seq_len):
        for b in range(4):
            mut = codes.copy()
            mut[:, p] = b
            pred = model.predict(mut, backend="numba", dtype="float64", deduplicate=False)
            out[:, b, p] = pred - ref
    return out


@pytest.mark.parametrize("encoding", ["onehot", "r_treatment"])
@pytest.mark.parametrize("target_transform", ["none", "log1p"])
def test_ism_matches_bruteforce_all_backends(encoding: str, target_transform: str) -> None:
    model = _make_model(seq_len=10, encoding=encoding, target_transform=target_transform)
    rng = np.random.default_rng(7)
    q_codes = rng.integers(0, 4, size=(12, 10), dtype=np.uint8)
    q_seqs = decode_uint8(q_codes)

    expected = _brute_force_ism(model, q_codes)

    backends = ["numba"]
    if cupy_available():
        backends.append("cupy")

    for b in backends:
        got = model.ism(q_seqs, backend=b, dtype="float64")  # type: ignore[arg-type]
        assert got.shape == (12, 4, 10)
        np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-10)
        # Reference bases must be identically 0.0
        for i in range(12):
            for p in range(10):
                assert got[i, q_codes[i, p], p] == 0.0

    # Top-level helper matches method
    np.testing.assert_allclose(ism(model, q_seqs), expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("encoding", ["onehot", "r_treatment"])
@pytest.mark.parametrize("target_transform", ["none", "log1p"])
def test_explain_completeness_zero_mean_and_backends(
    encoding: str, target_transform: str
) -> None:
    model = _make_model(seq_len=12, encoding=encoding, target_transform=target_transform)
    rng = np.random.default_rng(99)
    q_codes = rng.integers(0, 4, size=(15, 12), dtype=np.uint8)
    q_seqs = decode_uint8(q_codes)

    preds = model.predict(q_seqs, backend="numba", dtype="float64", deduplicate=False)
    base = baseline_score(model, space="output")
    assert base == model.baseline_score(space="output")

    ref_hyp = model.explain(q_seqs, mode="hypothetical", backend="numba", dtype="float64")
    ref_imp = model.explain(q_seqs, mode="importance", backend="numba", dtype="float64")

    # 1. Exact completeness: sum of importance scores == f(x) - f_baseline
    np.testing.assert_allclose(ref_imp.sum(axis=(1, 2)), preds - base, rtol=1e-10, atol=1e-10)

    # 2. Exact zero-mean hypotheticals across A/C/G/T at every position
    np.testing.assert_allclose(ref_hyp.mean(axis=1), 0.0, atol=1e-12)

    # 3. Importance == hypothetical * onehot(seq)
    onehot = np.zeros((15, 4, 12), dtype=np.float64)
    for i in range(15):
        for p in range(12):
            onehot[i, q_codes[i, p], p] = 1.0
    np.testing.assert_allclose(ref_imp, ref_hyp * onehot, rtol=1e-12, atol=1e-12)

    # 4. Cross-backend exact equivalence (CuPy)
    if cupy_available():
        cp_hyp = explain(model, q_seqs, mode="hypothetical", backend="cupy")
        cp_imp = explain(model, q_seqs, mode="importance", backend="cupy")
        np.testing.assert_allclose(cp_hyp, ref_hyp, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(cp_imp, ref_imp, rtol=1e-11, atol=1e-11)


def test_explain_and_ism_long_sequence_fallback() -> None:
    model = _make_model(seq_len=36, encoding="r_treatment", n_sv=40)
    rng = np.random.default_rng(5)
    q = rng.integers(0, 4, size=(3, 36), dtype=np.uint8)
    imp = model.explain(q, mode="importance")
    preds = model.predict(q, dtype="float64")
    np.testing.assert_allclose(imp.sum(axis=(1, 2)), preds - model.baseline_score(), rtol=1e-10, atol=1e-10)
    deltas = model.ism(q)
    np.testing.assert_allclose(deltas, _brute_force_ism(model, q), rtol=1e-10, atol=1e-10)


def test_dinuc_shuffle_exact_dinucleotide_counts() -> None:
    seq = "TCGAGCCGAGCAGACGTGC"
    shufs = dinuc_shuffle(seq, n_shuffles=20, random_state=7)
    assert isinstance(shufs, list) and len(shufs) == 20
    # Deterministic with same seed
    assert shufs == dinuc_shuffle(seq, n_shuffles=20, random_state=7)

    def dinuc_hist(s: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for i in range(len(s) - 1):
            d = s[i : i + 2]
            counts[d] = counts.get(d, 0) + 1
        return counts

    orig_hist = dinuc_hist(seq)
    for s in shufs:
        assert len(s) == len(seq)
        assert s[0] == seq[0] and s[-1] == seq[-1]
        assert dinuc_hist(s) == orig_hist
    # Should produce multiple distinct shuffles
    assert len(set(shufs)) > 5


@pytest.mark.parametrize("encoding", ["onehot", "r_treatment"])
@pytest.mark.parametrize("target_transform", ["none", "log1p"])
def test_explain_concrete_reference_wt_vs_mutant_and_single_mut_equals_ism(
    encoding: str, target_transform: str
) -> None:
    model = _make_model(seq_len=12, encoding=encoding, target_transform=target_transform)
    wt = "TTATATAAGGGG"
    # Single-base mutant at pos 3 (A -> G) and multi-base mutant at pos 2, 5, 9
    mut_single = "TTAGATAAGGGG"
    mut_multi = "TTCACTAAGAGG"
    queries = [wt, mut_single, mut_multi]

    preds = model.predict(queries, backend="numba", dtype="float64", deduplicate=False)
    wt_pred = preds[0]

    imp_nb = model.explain(queries, mode="importance", reference=wt, backend="numba")
    hyp_nb = model.explain(queries, mode="hypothetical", reference=wt, backend="numba")

    # 1. Exact completeness: sum(imp) == f(query) - f(wt)
    np.testing.assert_allclose(imp_nb.sum(axis=(1, 2)), preds - wt_pred, rtol=1e-10, atol=1e-10)

    # 2. Query == WT gives identically zero importance everywhere
    np.testing.assert_allclose(imp_nb[0], 0.0, atol=1e-13)

    # 3. Unmutated positions have identically zero importance
    for p, (c_q, c_r) in enumerate(zip(mut_multi, wt)):
        if c_q == c_r:
            np.testing.assert_allclose(imp_nb[2, :, p], 0.0, atol=1e-13)

    # 4. Single-base mutant importance at the mutated base equals exact ISM delta!
    ism_wt = model.ism([wt], backend="numba")[0]
    assert imp_nb[1, 2, 3] == pytest.approx(ism_wt[2, 3], rel=1e-10, abs=1e-10)

    # 5. Cross-backend exactness (CuPy)
    if cupy_available():
        np.testing.assert_allclose(
            model.explain(queries, mode="importance", reference=wt, backend="cupy"),
            imp_nb,
            rtol=1e-11,
            atol=1e-11,
        )
        np.testing.assert_allclose(
            model.explain(queries, mode="hypothetical", reference=wt, backend="cupy"),
            hyp_nb,
            rtol=1e-11,
            atol=1e-11,
        )


@pytest.mark.parametrize("encoding", ["onehot", "r_treatment"])
@pytest.mark.parametrize("target_transform", ["none", "log1p"])
def test_explain_dinuc_shuffle_completeness_and_backends(
    encoding: str, target_transform: str
) -> None:
    model = _make_model(seq_len=14, encoding=encoding, target_transform=target_transform)
    rng = np.random.default_rng(11)
    q_seqs = decode_uint8(rng.integers(0, 4, size=(5, 14), dtype=np.uint8))

    shufs = dinuc_shuffle(q_seqs, n_shuffles=8, random_state=31)
    assert isinstance(shufs, list)
    preds = model.predict(q_seqs, backend="numba", dtype="float64", deduplicate=False)
    ref_means = np.array(
        [
            model.predict(shufs[i], backend="numba", dtype="float64", deduplicate=False).mean()
            for i in range(len(q_seqs))
        ]
    )

    imp_nb = model.explain(
        q_seqs,
        mode="importance",
        reference="dinuc_shuffle",
        n_shuffles=8,
        random_state=31,
        backend="numba",
    )
    # Exact completeness: sum(imp) == f(x) - mean(f(dinuc_shuffles))
    np.testing.assert_allclose(imp_nb.sum(axis=(1, 2)), preds - ref_means, rtol=1e-10, atol=1e-10)

    # Explicit nested reference list matches reference="dinuc_shuffle" bit-for-bit
    imp_explicit = model.explain(q_seqs, mode="importance", reference=shufs, backend="numba")
    np.testing.assert_allclose(imp_explicit, imp_nb, rtol=1e-13, atol=1e-13)

    if cupy_available():
        imp_cp = model.explain(
            q_seqs,
            mode="importance",
            reference="dinuc_shuffle",
            n_shuffles=8,
            random_state=31,
            backend="cupy",
        )
        np.testing.assert_allclose(imp_cp, imp_nb, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("encoding", ["onehot", "r_treatment"])
@pytest.mark.parametrize("seq_len", [64, 70, 300])
def test_explain_and_ism_multiword_numba_and_cupy(encoding: str, seq_len: int) -> None:
    # Covers exact 2-word (64), 3-word (70), and >8-word fallback (300 -> 10 words)
    n_sv = 30 if seq_len >= 200 else 60
    model = _make_model(seq_len=seq_len, encoding=encoding, target_transform="log1p", n_sv=n_sv)
    rng = np.random.default_rng(13 + seq_len)
    q = rng.integers(0, 4, size=(3, seq_len), dtype=np.uint8)
    r = rng.integers(0, 4, size=(3, seq_len), dtype=np.uint8)

    pq = model.predict(q, backend="numba", dtype="float64")
    pr = model.predict(r, backend="numba", dtype="float64")

    imp_unif = model.explain(q, mode="importance", backend="numba")
    np.testing.assert_allclose(
        imp_unif.sum(axis=(1, 2)), pq - model.baseline_score(), rtol=1e-10, atol=1e-10
    )

    imp_ref = model.explain(q, mode="importance", reference=r, backend="numba")
    np.testing.assert_allclose(imp_ref.sum(axis=(1, 2)), pq - pr, rtol=1e-10, atol=1e-10)

    ism_nb = model.ism(q[:1], backend="numba")
    if seq_len <= 70:
        np.testing.assert_allclose(ism_nb, _brute_force_ism(model, q[:1]), rtol=1e-10, atol=1e-10)
    else:
        # Spot-check start, middle, and final-word positions against direct prediction
        ref_score = pq[0]
        for pos in (0, 31, 32, 150, seq_len - 1):
            for b in range(4):
                mut = q[:1].copy()
                mut[0, pos] = b
                expected_delta = model.predict(mut, backend="numba", dtype="float64")[0] - ref_score
                assert ism_nb[0, b, pos] == pytest.approx(expected_delta, rel=1e-10, abs=1e-10)

    if cupy_available():
        np.testing.assert_allclose(
            model.explain(q, mode="importance", backend="cupy"), imp_unif, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            model.explain(q, mode="importance", reference=r, backend="cupy"),
            imp_ref,
            rtol=1e-11,
            atol=1e-11,
        )
        np.testing.assert_allclose(
            model.ism(q[:1], backend="cupy"), ism_nb, rtol=1e-11, atol=1e-11
        )


@pytest.mark.parametrize("encoding", ["onehot", "r_treatment"])
def test_explain_mode_both_reference_mode_and_explain_variants(encoding: str) -> None:
    from harpe_svr import explain_variants

    model = _make_model(seq_len=10, encoding=encoding, target_transform="log1p", n_sv=50, seed=41)
    rng = np.random.default_rng(88)
    q_seqs = decode_uint8(rng.integers(0, 4, size=(4, 10), dtype=np.uint8))
    ref_seqs = decode_uint8(rng.integers(0, 4, size=(4, 10), dtype=np.uint8))

    # 1. mode="both" (uniform & empty) matches separate calls identically
    imp_u, hyp_u = model.explain(q_seqs, mode="both", backend="numba")
    np.testing.assert_allclose(imp_u, model.explain(q_seqs, mode="importance", backend="numba"), atol=1e-13)
    np.testing.assert_allclose(hyp_u, model.explain(q_seqs, mode="hypothetical", backend="numba"), atol=1e-13)
    empty_imp, empty_hyp = model.explain([], mode="both")
    assert empty_imp.shape == (0, 4, 10) and empty_hyp.shape == (0, 4, 10)

    # 2. reference_mode disambiguates M == N (paired vs. broadcast panel)
    imp_paired, hyp_paired = model.explain(
        q_seqs, mode="both", reference=ref_seqs, reference_mode="paired", backend="numba"
    )
    imp_bcast = model.explain(
        q_seqs, mode="importance", reference=ref_seqs, reference_mode="broadcast", backend="numba"
    )
    pq = model.predict(q_seqs, backend="numba", dtype="float64")
    pr = model.predict(ref_seqs, backend="numba", dtype="float64")
    np.testing.assert_allclose(imp_paired.sum(axis=(1, 2)), pq - pr, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(imp_bcast.sum(axis=(1, 2)), pq - pr.mean(), rtol=1e-10, atol=1e-10)
    assert not np.allclose(imp_paired, imp_bcast)
    assert hyp_paired.shape == (4, 4, 10)

    # paired mode rejects mismatched counts
    with pytest.raises(ValueError, match="reference_mode='paired'"):
        model.explain(q_seqs, reference=ref_seqs[:2], reference_mode="paired")

    # 3. explain_variants (single WT broadcast & paired WT list)
    wt = q_seqs[0]
    ev_single = model.explain_variants(wt, q_seqs, backend="numba")
    np.testing.assert_allclose(ev_single.sum(axis=(1, 2)), pq - pq[0], rtol=1e-10, atol=1e-10)
    ev_paired = explain_variants(model, ref_seqs, q_seqs, backend="numba")
    np.testing.assert_allclose(ev_paired, imp_paired, rtol=1e-13, atol=1e-13)
    with pytest.raises(ValueError, match="reference_mode='paired'"):
        explain_variants(model, ref_seqs[:2], q_seqs)


@pytest.mark.parametrize("encoding", ["onehot", "r_treatment"])
@pytest.mark.parametrize("seq_len", [12, 40])
def test_explain_and_ism_cpu_sv_parallel_and_batching_parity(
    encoding: str, seq_len: int
) -> None:
    # n_sv = 4500 >= 4096 triggers CPU SV-parallel small-batch path for n_q <= 16
    model = _make_model(seq_len=seq_len, encoding=encoding, target_transform="log1p", n_sv=4500, seed=71)
    rng = np.random.default_rng(71 + seq_len)
    q = rng.integers(0, 4, size=(20, seq_len), dtype=np.uint8)
    r = rng.integers(0, 4, size=(20, seq_len), dtype=np.uint8)

    # Compare n_q=20 (query-parallel) against n_q=1 and n_q=3 (SV-parallel)
    imp_large = model.explain(q, mode="importance", backend="numba")
    imp_s1 = model.explain(q[:1], mode="importance", backend="numba")
    imp_s3 = model.explain(q[:3], mode="importance", backend="numba")
    np.testing.assert_allclose(imp_s1, imp_large[:1], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(imp_s3, imp_large[:3], rtol=1e-11, atol=1e-11)

    ref_large = model.explain(q, mode="importance", reference=r, reference_mode="paired", backend="numba")
    ref_s2 = model.explain(q[:2], mode="importance", reference=r[:2], reference_mode="paired", backend="numba")
    np.testing.assert_allclose(ref_s2, ref_large[:2], rtol=1e-11, atol=1e-11)

    ism_large = model.ism(q, backend="numba")
    ism_s2 = model.ism(q[:2], backend="numba")
    np.testing.assert_allclose(ism_s2, ism_large[:2], rtol=1e-11, atol=1e-11)

    # Verify explicit small batch_size (including batch_size < n_shuffles) matches unbatched
    if cupy_available():
        e_full = model.explain(q[:7], mode="both", backend="cupy")
        e_batched = model.explain(q[:7], mode="both", backend="cupy", batch_size=3)
        np.testing.assert_allclose(e_batched[0], e_full[0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(e_batched[1], e_full[1], rtol=1e-12, atol=1e-12)

        shuf_full = model.explain(
            q[:4], reference="dinuc_shuffle", n_shuffles=5, random_state=9, backend="cupy"
        )
        shuf_batched = model.explain(
            q[:4], reference="dinuc_shuffle", n_shuffles=5, random_state=9, backend="cupy", batch_size=3
        )
        np.testing.assert_allclose(shuf_batched, shuf_full, rtol=1e-12, atol=1e-12)

        ism_full = model.ism(q[:7], backend="cupy")
        ism_batched = model.ism(q[:7], backend="cupy", batch_size=3)
        np.testing.assert_allclose(ism_batched, ism_full, rtol=1e-12, atol=1e-12)


def test_gpu_cache_shared_between_predict_and_explain() -> None:
    if not cupy_available():
        pytest.skip("CuPy GPU unavailable")
    import cupy as cp

    model = _make_model(seq_len=12, encoding="onehot", n_sv=64, seed=5)
    q = ["ACGTACGTACGT"]
    _ = model.predict(q, backend="cupy", dtype="float64")
    _ = model.explain(q, backend="cupy")
    dev_id = int(cp.cuda.Device().id)
    shared = model._gpu_cache[(dev_id, "sv_coef_f64")]
    pred_entry = model._gpu_cache[(dev_id, "onehot", "f64")]
    assert pred_entry[0] is shared[0]
    assert pred_entry[1] is shared[1]
    assert (dev_id, "attr_sv_coef_f64") not in model._gpu_cache


def test_explain_and_ism_allow_ambiguous_and_space_validation() -> None:
    model = _make_model(seq_len=10, encoding="r_treatment", target_transform="log1p", n_sv=60, seed=17)
    seqs = ["ACGTACGTAC", "ACGTNCGTAC", "TTTTCCCCAA"]

    with pytest.raises(ValueError, match="space must be"):
        baseline_score(model, space="raw")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="space must be"):
        model.ism(seqs[:1], space="raw")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="space must be"):
        model.explain(seqs[:1], space="raw")  # type: ignore[arg-type]

    # ISM with allow_ambiguous=True
    ism_amb = model.ism(seqs, allow_ambiguous=True)
    ism_ref = model.ism([seqs[0], seqs[2]])
    assert ism_amb.shape == (3, 4, 10)
    assert np.all(np.isnan(ism_amb[1]))
    np.testing.assert_allclose(ism_amb[0], ism_ref[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ism_amb[2], ism_ref[1], rtol=1e-12, atol=1e-12)

    # Uniform explain mode='both' with allow_ambiguous=True
    imp_amb, hyp_amb = model.explain(seqs, mode="both", allow_ambiguous=True)
    imp_ref, hyp_ref = model.explain([seqs[0], seqs[2]], mode="both")
    assert np.all(np.isnan(imp_amb[1])) and np.all(np.isnan(hyp_amb[1]))
    np.testing.assert_allclose(imp_amb[0], imp_ref[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(hyp_amb[2], hyp_ref[1], rtol=1e-12, atol=1e-12)

    # Dinuc shuffle with allow_ambiguous=True
    shuf_amb = model.explain(seqs, reference="dinuc_shuffle", n_shuffles=4, allow_ambiguous=True)
    assert np.all(np.isnan(shuf_amb[1]))
    assert np.all(np.isfinite(shuf_amb[0])) and np.all(np.isfinite(shuf_amb[2]))

    # Paired explain_variants with ambiguous WT or Alt
    wt = ["ACGTACGTAC", "ACGTACGTAC", "NNNNNNNNNN"]
    alt = ["TCGTACGTAC", "ACGTNCGTAC", "TTTTCCCCAA"]
    var_amb = model.explain_variants(wt, alt, allow_ambiguous=True)
    assert np.all(np.isfinite(var_amb[0]))
    assert np.all(np.isnan(var_amb[1])) and np.all(np.isnan(var_amb[2]))

    # All-ambiguous batch returns all-NaN cleanly
    all_bad = model.explain(["NNNNNNNNNN"], allow_ambiguous=True)
    assert all_bad.shape == (1, 4, 10) and np.all(np.isnan(all_bad))
