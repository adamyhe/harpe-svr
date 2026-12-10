"""Unified training backends for HARPE-derived RBF SVR / Kernel Ridge models.

All training backends export directly to the portable :class:`~harpe_svr.model.HarpeSVR`
format so inference always runs on the accelerated Numba / CuPy / LUT engines.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from harpe_svr.backends.cupy_backend import cupy_available
from harpe_svr.encoding import encode_features, encode_uint8
from harpe_svr.io import from_sklearn_svr
from harpe_svr.model import HarpeSVR
from harpe_svr.registry import EncodingType

TrainBackend = Literal["auto", "sklearn", "cuml", "nystrom"]


def cuml_available() -> bool:
    """Return True if RAPIDS cuML is importable."""
    try:
        import cuml.svm  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


@dataclass
class TrainResult:
    """Output container returned by :func:`train_svr`."""

    model: HarpeSVR
    backend: str
    fit_seconds: float
    n_train: int
    n_val: int
    train_r2: float
    train_pearson: float
    val_r2: float | None = None
    val_pearson: float | None = None
    params: dict[str, Any] = field(default_factory=dict)


def _r2_and_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((y_t - y_p) ** 2))
    ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("nan")
    if np.std(y_t) == 0.0 or np.std(y_p) == 0.0:
        r = float("nan")
    else:
        r = float(np.corrcoef(y_t, y_p)[0, 1])
    return r2, r


def _select_landmarks(
    codes: np.ndarray,
    targets: np.ndarray,
    n_landmarks: int,
    strategy: Literal["stratified", "random"],
    rng: np.random.Generator,
) -> np.ndarray:
    """Select landmark indices (deduplicated) for Nyström RBF Kernel Ridge."""
    n = codes.shape[0]
    m = min(n_landmarks, n)
    if m == n:
        return np.arange(n, dtype=np.int64)

    if strategy == "random":
        return np.sort(rng.choice(n, size=m, replace=False))

    if strategy == "stratified":
        # Sample evenly across target quantiles so strong/weak extremes are well covered
        order = np.argsort(targets)
        bins = np.array_split(order, min(20, m))
        per_bin = m // len(bins)
        rem = m % len(bins)
        chosen = []
        for idx, b in enumerate(bins):
            k = min(len(b), per_bin + (1 if idx < rem else 0))
            chosen.append(rng.choice(b, size=k, replace=False))
        return np.sort(np.concatenate(chosen))

    raise ValueError(f"Unknown landmark strategy: {strategy!r}")


def _fit_nystrom_krr(
    codes: np.ndarray,
    targets: np.ndarray,
    *,
    encoding: EncodingType,
    gamma: float,
    alpha: float,
    n_landmarks: int,
    landmark_strategy: Literal["stratified", "random"],
    chunk_size: int,
    use_gpu: bool,
    rng: np.random.Generator,
    tss_start: int | None,
    tss_end: int | None,
    name: str,
) -> HarpeSVR:
    """Fit an RBF Nyström Kernel Ridge model in NumPy or CuPy and export to HarpeSVR.

    Solves ``(K_Nm^T K_Nm + alpha * K_mm + jitter * I) w = K_Nm^T (y - y_mean)``,
    yielding ``y_hat(x) = sum_j w_j exp(-gamma ||x_j - x||^2) + y_mean``.
    """
    n, seq_len = codes.shape
    lm_idx = _select_landmarks(codes, targets, n_landmarks, landmark_strategy, rng)
    lm_codes = np.ascontiguousarray(codes[lm_idx], dtype=np.uint8)
    m = lm_codes.shape[0]

    y_mean = float(np.mean(targets))
    y_centered = np.asarray(targets - y_mean, dtype=np.float64)

    if use_gpu and cupy_available():
        import cupy as cp

        lm_feat = cp.asarray(encode_features(lm_codes, encoding=encoding, dtype=np.float32))
        lm_norm2 = cp.sum(lm_feat * lm_feat, axis=1)

        # Landmark Gram matrix K_mm in float64 for stable linear solve
        d2_mm = lm_norm2[:, None] + lm_norm2[None, :] - 2.0 * (lm_feat @ lm_feat.T)
        cp.maximum(d2_mm, 0.0, out=d2_mm)
        k_mm = cp.exp(-gamma * d2_mm.astype(cp.float64))

        ata = cp.zeros((m, m), dtype=cp.float64)
        aty = cp.zeros((m,), dtype=cp.float64)

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            x_b = cp.asarray(encode_features(codes[start:end], encoding=encoding, dtype=np.float32))
            y_b = cp.asarray(y_centered[start:end], dtype=cp.float64)
            x_norm2 = cp.sum(x_b * x_b, axis=1)
            d2 = x_norm2[:, None] + lm_norm2[None, :] - 2.0 * (x_b @ lm_feat.T)
            cp.maximum(d2, 0.0, out=d2)
            k_b = cp.exp(-gamma * d2.astype(cp.float64))
            ata += k_b.T @ k_b
            aty += k_b.T @ y_b

        lhs = ata + float(alpha) * k_mm
        lhs[cp.arange(m), cp.arange(m)] += 1e-8
        weights = cp.asnumpy(cp.linalg.solve(lhs, aty))
    else:
        lm_feat = encode_features(lm_codes, encoding=encoding, dtype=np.float64)
        lm_norm2 = np.sum(lm_feat * lm_feat, axis=1)

        d2_mm = lm_norm2[:, None] + lm_norm2[None, :] - 2.0 * (lm_feat @ lm_feat.T)
        np.maximum(d2_mm, 0.0, out=d2_mm)
        k_mm = np.exp(-gamma * d2_mm)

        ata = np.zeros((m, m), dtype=np.float64)
        aty = np.zeros((m,), dtype=np.float64)

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            x_b = encode_features(codes[start:end], encoding=encoding, dtype=np.float64)
            y_b = y_centered[start:end]
            x_norm2 = np.sum(x_b * x_b, axis=1)
            d2 = x_norm2[:, None] + lm_norm2[None, :] - 2.0 * (x_b @ lm_feat.T)
            np.maximum(d2, 0.0, out=d2)
            k_b = np.exp(-gamma * d2)
            ata += k_b.T @ k_b
            aty += k_b.T @ y_b

        lhs = ata + float(alpha) * k_mm
        lhs[np.arange(m), np.arange(m)] += 1e-8
        weights = np.linalg.solve(lhs, aty)

    return HarpeSVR(
        sv_codes=lm_codes,
        dual_coef=weights,
        intercept=y_mean,
        gamma=gamma,
        encoding=encoding,
        seq_length=seq_len,
        tss_start=tss_start,
        tss_end=tss_end,
        name=name,
        metadata={
            "source_format": "nystrom_krr",
            "n_landmarks": m,
            "alpha": float(alpha),
            "gamma": float(gamma),
        },
    )


def train_svr(
    sequences: Sequence[str] | np.ndarray,
    targets: Sequence[float] | np.ndarray,
    *,
    backend: TrainBackend = "auto",
    encoding: EncodingType = "onehot",
    C: float = 10.0,
    gamma: float = 0.1,
    epsilon: float = 0.5,
    cache_size: float = 2000.0,
    # Nyström-specific options
    n_landmarks: int = 8192,
    alpha: float = 1.0,
    landmark_strategy: Literal["stratified", "random"] = "stratified",
    chunk_size: int = 8192,
    use_gpu: bool = True,
    # Evaluation & metadata
    val_fraction: float = 0.0,
    random_state: int = 42,
    tss_start: int | None = None,
    tss_end: int | None = None,
    name: str = "custom_harpe_svr",
) -> TrainResult:
    """Train a HARPE RBF-SVR (or Nyström RBF Kernel Ridge) model and return a :class:`TrainResult`.

    Parameters
    ----------
    sequences : Sequence[str] | np.ndarray
        Fixed-length DNA strings or pre-encoded ``uint8[N, L]`` array.
    targets : Sequence[float] | np.ndarray
        Continuous transcription strength / activity values of length ``N``.
    backend : {"auto", "sklearn", "cuml", "nystrom"}
        - ``"auto"``: selects ``"cuml"`` if RAPIDS cuML is installed, otherwise ``"sklearn"``.
        - ``"cuml"``: exact GPU RBF epsilon-SVR via ``cuml.svm.SVR``.
        - ``"sklearn"``: exact CPU RBF epsilon-SVR via ``sklearn.svm.SVR``.
        - ``"nystrom"``: fast CuPy (GPU) / NumPy (CPU) Nyström RBF Kernel Ridge approximation
          that exports into the exact same :class:`HarpeSVR` inference representation.
    encoding : {"onehot", "r_treatment"}
        Sequence feature encoding (``"onehot"`` recommended for new models, matching 2026 Inr models).
    C, gamma, epsilon : float
        RBF epsilon-SVR hyperparameters (``gamma=0.1, C=10.0, epsilon=0.5`` are typical HARPE defaults).
    """
    codes, _ = encode_uint8(sequences, allow_ambiguous=False)
    y = np.asarray(targets, dtype=np.float64).ravel()
    if codes.shape[0] != y.shape[0]:
        raise ValueError(f"Number of sequences ({codes.shape[0]}) != number of targets ({y.shape[0]}).")
    if codes.shape[0] < 2:
        raise ValueError("At least 2 sequences are required for training.")

    rng = np.random.default_rng(random_state)
    n_total = codes.shape[0]

    if val_fraction > 0.0:
        if not (0.0 < val_fraction < 1.0):
            raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}.")
        perm = rng.permutation(n_total)
        n_val = max(1, round(n_total * val_fraction))
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]
        train_codes, train_y = codes[train_idx], y[train_idx]
        val_codes, val_y = codes[val_idx], y[val_idx]
    else:
        train_codes, train_y = codes, y
        val_codes, val_y = None, None

    resolved = backend
    if resolved == "auto":
        resolved = "cuml" if cuml_available() else "sklearn"

    t0 = time.perf_counter()
    if resolved == "sklearn":
        from sklearn.svm import SVR

        x_train = encode_features(train_codes, encoding=encoding, dtype=np.float64)
        est = SVR(
            kernel="rbf",
            C=float(C),
            gamma=float(gamma),
            epsilon=float(epsilon),
            cache_size=float(cache_size),
        )
        est.fit(x_train, train_y)
        model = from_sklearn_svr(est, encoding=encoding, name=name)
        model.tss_start = tss_start
        model.tss_end = tss_end
        params = {"C": C, "gamma": gamma, "epsilon": epsilon, "encoding": encoding}
    elif resolved == "cuml":
        if not cuml_available():
            raise ImportError(
                "backend='cuml' requires RAPIDS cuML (Linux/WSL2 + NVIDIA GPU). "
                "See https://docs.rapids.ai/install for installation instructions."
            )
        from cuml.svm import SVR as CuSVR

        x_train = encode_features(train_codes, encoding=encoding, dtype=np.float32)
        est = CuSVR(
            kernel="rbf",
            C=float(C),
            gamma=float(gamma),
            epsilon=float(epsilon),
            cache_size=float(cache_size),
        )
        est.fit(x_train, train_y.astype(np.float32))
        model = from_sklearn_svr(est, encoding=encoding, name=name)
        model.tss_start = tss_start
        model.tss_end = tss_end
        model.metadata["source_format"] = "cuml_svr"
        params = {"C": C, "gamma": gamma, "epsilon": epsilon, "encoding": encoding}
    elif resolved == "nystrom":
        model = _fit_nystrom_krr(
            train_codes,
            train_y,
            encoding=encoding,
            gamma=gamma,
            alpha=alpha,
            n_landmarks=n_landmarks,
            landmark_strategy=landmark_strategy,
            chunk_size=chunk_size,
            use_gpu=use_gpu,
            rng=rng,
            tss_start=tss_start,
            tss_end=tss_end,
            name=name,
        )
        params = {
            "gamma": gamma,
            "alpha": alpha,
            "n_landmarks": model.n_support,
            "encoding": encoding,
            "use_gpu": bool(use_gpu and cupy_available()),
        }
    else:
        raise ValueError(f"Unknown training backend: {resolved!r}")
    fit_seconds = time.perf_counter() - t0

    train_pred = model.predict(train_codes, deduplicate=False)
    train_r2, train_pearson = _r2_and_pearson(train_y, train_pred)

    val_r2: float | None = None
    val_pearson: float | None = None
    n_val_out = 0
    if val_codes is not None and val_y is not None:
        n_val_out = val_codes.shape[0]
        val_pred = model.predict(val_codes, deduplicate=False)
        val_r2, val_pearson = _r2_and_pearson(val_y, val_pred)

    return TrainResult(
        model=model,
        backend=resolved,
        fit_seconds=fit_seconds,
        n_train=train_codes.shape[0],
        n_val=n_val_out,
        train_r2=train_r2,
        train_pearson=train_pearson,
        val_r2=val_r2,
        val_pearson=val_pearson,
        params=params,
    )


def grid_search_svr(
    sequences: Sequence[str] | np.ndarray,
    targets: Sequence[float] | np.ndarray,
    *,
    backend: TrainBackend = "auto",
    encoding: EncodingType = "onehot",
    gammas: Sequence[float] = (0.05, 0.1, 0.2),
    C_values: Sequence[float] = (1.0, 10.0, 100.0),
    epsilons: Sequence[float] = (0.1, 0.5),
    alphas: Sequence[float] = (0.1, 1.0, 10.0),
    n_landmarks: int = 8192,
    val_fraction: float = 0.1,
    random_state: int = 42,
    name: str = "custom_harpe_svr",
) -> tuple[TrainResult, list[dict[str, Any]]]:
    """Run a hyperparameter grid search over validation R² and return ``(best_result, table)``."""
    codes, _ = encode_uint8(sequences, allow_ambiguous=False)
    y = np.asarray(targets, dtype=np.float64).ravel()

    resolved = backend
    if resolved == "auto":
        resolved = "cuml" if cuml_available() else "sklearn"

    records: list[dict[str, Any]] = []
    best: TrainResult | None = None

    if resolved == "nystrom":
        grid = [{"gamma": g, "alpha": a} for g in gammas for a in alphas]
    else:
        grid = [
            {"C": c, "gamma": g, "epsilon": e}
            for c in C_values
            for g in gammas
            for e in epsilons
        ]

    for hp in grid:
        res = train_svr(
            codes,
            y,
            backend=resolved,
            encoding=encoding,
            C=hp.get("C", 10.0),
            gamma=hp["gamma"],
            epsilon=hp.get("epsilon", 0.5),
            alpha=hp.get("alpha", 1.0),
            n_landmarks=n_landmarks,
            val_fraction=val_fraction,
            random_state=random_state,
            name=name,
        )
        row = {
            **hp,
            "val_r2": res.val_r2,
            "val_pearson": res.val_pearson,
            "train_r2": res.train_r2,
            "n_support": res.model.n_support,
            "fit_seconds": res.fit_seconds,
        }
        records.append(row)
        if best is None or (res.val_r2 is not None and (best.val_r2 is None or res.val_r2 > best.val_r2)):
            best = res

    assert best is not None
    return best, records
