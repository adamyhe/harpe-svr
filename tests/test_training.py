"""Tests for sklearn and Nyström RBF training backends and grid search."""

from __future__ import annotations

import numpy as np
import pytest

from harpe_svr.encoding import decode_uint8
from harpe_svr.model import HarpeSVR
from harpe_svr.training import grid_search_svr, train_svr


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
