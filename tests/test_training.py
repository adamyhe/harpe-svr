"""Tests for sklearn and Nyström RBF training backends and grid search."""

from __future__ import annotations

import numpy as np
import pytest

from harpe_svr.backends import cupy_available
from harpe_svr.encoding import decode_uint8
from harpe_svr.model import HarpeSVR
from harpe_svr.training import grid_search_svr, sample_balanced_harpe, train_svr


def _make_synthetic_harpe(n: int = 1200, seq_len: int = 10, seed: int = 0):
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 4, size=(n, seq_len), dtype=np.uint8)
    seqs = decode_uint8(codes)
    # Synthetic core promoter motif landscape with pairwise epistasis
    y = (
        2.0 * (codes[:, 4] == 0)  # A at +1
        + 1.5 * (codes[:, 3] == 1)  # C at -1
        + 1.8 * ((codes[:, 3] == 1) & (codes[:, 4] == 0))  # CA initiator synergy
        - 1.0 * (codes[:, 5] == 2)
        + 0.7 * (codes[:, 6] == 3)
        + rng.normal(0.0, 0.2, size=n)
    )
    return seqs, y


@pytest.mark.parametrize("backend", ["sklearn", "nystrom"])
@pytest.mark.parametrize("encoding", ["onehot", "r_treatment"])
def test_train_svr_backends(backend: str, encoding: str, tmp_path) -> None:
    seqs, y = _make_synthetic_harpe(n=800, seq_len=10)
    res = train_svr(
        seqs,
        y,
        backend=backend,
        encoding=encoding,
        C=10.0,
        gamma=0.1,
        epsilon=0.1,
        n_landmarks=250,
        alpha=0.5,
        val_fraction=0.2,
        random_state=42,
        tss_start=-4,
        tss_end=6,
        name=f"synth_{backend}",
    )
    assert res.backend == backend
    assert res.val_r2 is not None and res.val_r2 > 0.85
    assert res.val_pearson is not None and res.val_pearson > 0.92
    assert res.val_spearman is not None and res.val_spearman > 0.90
    assert res.model.tss_start == -4 and res.model.tss_end == 6

    # Save and reload roundtrip
    out = res.model.save(tmp_path / f"{backend}_{encoding}.npz")
    reloaded = HarpeSVR.load(out)
    p1 = res.model.predict(seqs[:30])
    p2 = reloaded.predict(seqs[:30])
    np.testing.assert_allclose(p1, p2, rtol=1e-12, atol=1e-12)


def test_grid_search_nystrom() -> None:
    seqs, y = _make_synthetic_harpe(n=600, seq_len=10)
    best, table = grid_search_svr(
        seqs,
        y,
        backend="nystrom",
        gammas=(0.05, 0.15),
        alphas=(0.1, 1.0),
        n_landmarks=200,
        val_fraction=0.2,
    )
    assert len(table) == 4
    assert best.val_r2 is not None and best.val_r2 > 0.85
    assert "val_spearman" in table[0]

    with pytest.raises(ValueError, match="val_fraction"):
        grid_search_svr(seqs, y, backend="nystrom", val_fraction=0.0)


def test_train_svr_scale_y_and_nystrom_dedup_landmarks() -> None:
    seqs, y = _make_synthetic_harpe(n=400, seq_len=10, seed=11)
    y_scaled = y * 50.0 + 100.0
    res = train_svr(
        seqs,
        y_scaled,
        backend="sklearn",
        encoding="onehot",
        C=10.0,
        gamma=0.1,
        epsilon=0.1,
        scale_y=True,
        val_fraction=0.2,
    )
    assert res.model.y_scale > 10.0
    assert res.val_r2 is not None and res.val_r2 > 0.85

    # Duplicate sequences must be deduplicated when choosing Nyström landmarks
    dup_seqs = seqs[:100] * 3
    dup_y = np.tile(y[:100], 3)
    res_ny = train_svr(dup_seqs, dup_y, backend="nystrom", n_landmarks=150)
    assert res_ny.model.n_support <= 100


def test_sample_balanced_harpe_stratify_bins_and_gpu_nystrom() -> None:
    seqs, y = _make_synthetic_harpe(n=1000, seq_len=10, seed=5)
    idx = sample_balanced_harpe(y, 200, active_threshold=2.0, active_fraction=0.5, random_state=1)
    assert idx.shape == (200,)
    assert len(np.unique(idx)) == 200
    assert abs((y[idx] >= 2.0).mean() - 0.5) <= 0.01

    res_cpu = train_svr(
        seqs,
        y,
        backend="nystrom",
        encoding="r_treatment",
        n_landmarks=250,
        alpha=0.5,
        val_fraction=0.2,
        stratify_bins=10,
        use_gpu=False,
        random_state=42,
    )
    assert res_cpu.val_r2 is not None and res_cpu.val_r2 > 0.85

    if cupy_available():
        res_gpu = train_svr(
            seqs,
            y,
            backend="nystrom",
            encoding="r_treatment",
            n_landmarks=250,
            alpha=0.5,
            val_fraction=0.2,
            stratify_bins=10,
            use_gpu=True,
            random_state=42,
        )
        assert res_gpu.params["use_gpu"] is True
        p_gpu = res_gpu.model.predict(seqs[:50], backend="cupy", dtype="float64")
        p_cpu = res_cpu.model.predict(seqs[:50], backend="numba", dtype="float64")
        np.testing.assert_allclose(p_gpu, p_cpu, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("encoding", ["onehot", "r_treatment"])
def test_nystrom_multiword_long_sequence_cpu_gpu_parity(encoding: str) -> None:
    seqs, y = _make_synthetic_harpe(n=600, seq_len=70, seed=29)
    res_cpu = train_svr(
        seqs,
        y,
        backend="nystrom",
        encoding=encoding,
        gamma=0.005,
        n_landmarks=250,
        alpha=0.1,
        val_fraction=0.2,
        use_gpu=False,
        random_state=42,
    )
    assert res_cpu.val_r2 is not None and res_cpu.val_r2 > 0.25
    if cupy_available():
        res_gpu = train_svr(
            seqs,
            y,
            backend="nystrom",
            encoding=encoding,
            gamma=0.005,
            n_landmarks=250,
            alpha=0.1,
            val_fraction=0.2,
            use_gpu=True,
            random_state=42,
        )
        p_cpu = res_cpu.model.predict(seqs[:40], backend="numba", dtype="float64")
        p_gpu = res_gpu.model.predict(seqs[:40], backend="cupy", dtype="float64")
        np.testing.assert_allclose(p_gpu, p_cpu, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("backend", ["sklearn", "nystrom"])
def test_train_svr_log1p_transform_roundtrip_and_lut(backend: str, tmp_path) -> None:
    seqs, y_lin = _make_synthetic_harpe(n=800, seq_len=7, seed=19)
    # Heavy-tailed positive HARPE-like activities (realistic ~0..35 range)
    y_pos = np.expm1(np.maximum(0.45 * y_lin + 0.8, 0.0))
    res = train_svr(
        seqs,
        y_pos,
        backend=backend,
        encoding="onehot",
        C=10.0,
        gamma=0.1,
        epsilon=0.05,
        n_landmarks=400,
        alpha=0.1,
        target_transform="log1p",
        val_fraction=0.2,
        random_state=42,
    )
    assert res.model.target_transform == "log1p"
    assert res.val_r2 is not None and res.val_r2 > 0.80
    assert res.val_spearman is not None and res.val_spearman > 0.90

    # Save/load roundtrip preserves target_transform and exact predictions
    out = res.model.save(tmp_path / f"{backend}_log1p.npz")
    loaded = HarpeSVR.load(out)
    assert loaded.target_transform == "log1p"
    p_orig = res.model.predict(seqs[:30], dtype="float64")
    p_load = loaded.predict(seqs[:30], dtype="float64")
    np.testing.assert_allclose(p_load, p_orig, rtol=1e-12, atol=1e-12)

    # Exhaustive LUT also applies expm1 identically
    loaded.build_lut(dtype="float64")
    p_lut = loaded.predict(seqs[:30], backend="lut", dtype="float64")
    np.testing.assert_allclose(p_lut, p_orig, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("use_gpu", [False, True])
def test_grid_search_nystrom_alpha_reuse_matches_standalone(use_gpu: bool) -> None:
    if use_gpu and not cupy_available():
        pytest.skip("CuPy GPU unavailable")
    seqs, y_lin = _make_synthetic_harpe(n=500, seq_len=10, seed=31)
    y_pos = np.expm1(np.maximum(0.4 * y_lin + 0.6, 0.0))

    best, table = grid_search_svr(
        seqs,
        y_pos,
        backend="nystrom",
        encoding="r_treatment",
        gammas=(0.05, 0.15),
        alphas=(0.1, 1.0, 10.0),
        n_landmarks=150,
        target_transform="log1p",
        val_fraction=0.2,
        use_gpu=use_gpu,
        random_state=42,
    )
    assert len(table) == 6
    # Every (gamma, alpha) in grid_search_svr must match standalone train_svr identically
    for row in table:
        single = train_svr(
            seqs,
            y_pos,
            backend="nystrom",
            encoding="r_treatment",
            gamma=row["gamma"],
            alpha=row["alpha"],
            n_landmarks=150,
            target_transform="log1p",
            val_fraction=0.2,
            use_gpu=use_gpu,
            random_state=42,
        )
        assert row["val_r2"] == pytest.approx(single.val_r2, rel=1e-11, abs=1e-11)
        assert row["train_r2"] == pytest.approx(single.train_r2, rel=1e-11, abs=1e-11)
    assert best.val_r2 == max(r["val_r2"] for r in table)


def test_grid_search_nystrom_linear_o_m2_train_r2_and_param_validation() -> None:
    seqs, y = _make_synthetic_harpe(n=400, seq_len=10, seed=41)
    best, table = grid_search_svr(
        seqs,
        y,
        backend="nystrom",
        encoding="onehot",
        gammas=(0.1,),
        alphas=(0.1, 1.0),
        n_landmarks=120,
        target_transform="none",
        val_fraction=0.2,
        use_gpu=False,
        random_state=42,
    )
    for row in table:
        single = train_svr(
            seqs,
            y,
            backend="nystrom",
            encoding="onehot",
            gamma=row["gamma"],
            alpha=row["alpha"],
            n_landmarks=120,
            target_transform="none",
            val_fraction=0.2,
            use_gpu=False,
            random_state=42,
        )
        assert row["train_r2"] == pytest.approx(single.train_r2, rel=1e-9, abs=1e-9)
        assert row["val_r2"] == pytest.approx(single.val_r2, rel=1e-11, abs=1e-11)
    assert np.isfinite(best.train_pearson) and np.isfinite(best.train_spearman)

    with pytest.raises(ValueError, match="gamma"):
        train_svr(seqs, y, backend="nystrom", gamma=-0.1)
    with pytest.raises(ValueError, match="n_landmarks"):
        train_svr(seqs, y, backend="nystrom", n_landmarks=0)
    with pytest.raises(ValueError, match="chunk_size"):
        train_svr(seqs, y, backend="nystrom", chunk_size=0)
    with pytest.raises(ValueError, match="C must be"):
        train_svr(seqs, y, backend="sklearn", C=0.0)
