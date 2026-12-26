"""Unified training backends for HARPE-derived RBF SVR / Kernel Ridge models.

All training backends export directly to the portable :class:`~harpe_svr.model.HarpeSVR`
format so inference always runs on the accelerated Numba / CuPy / LUT engines.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from harpe_svr.backends.cupy_backend import cupy_available, rbf_gram_cupy
from harpe_svr.backends.numba_backend import rbf_gram_numba
from harpe_svr.encoding import (
    build_exp_lut,
    encode_features,
    encode_uint8,
    pack_2bit,
    pack_2bit_multi,
)
from harpe_svr.io import from_sklearn_svr
from harpe_svr.model import HarpeSVR, TargetTransform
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
    train_spearman: float = float("nan")
    val_r2: float | None = None
    val_pearson: float | None = None
    val_spearman: float | None = None
    params: dict[str, Any] = field(default_factory=dict)


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """Return ``(R^2, Pearson r, Spearman rho)``."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((y_t - y_p) ** 2))
    ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("nan")
    if np.std(y_t) == 0.0 or np.std(y_p) == 0.0:
        r = float("nan")
        rho = float("nan")
    else:
        r = float(np.corrcoef(y_t, y_p)[0, 1])
        from scipy.stats import spearmanr

        rho = float(spearmanr(y_t, y_p).statistic)
    return r2, r, rho


def _select_landmarks(
    codes: np.ndarray,
    targets: np.ndarray,
    n_landmarks: int,
    strategy: Literal["stratified", "random"],
    rng: np.random.Generator,
) -> np.ndarray:
    """Select deduplicated landmark indices for Nyström RBF Kernel Ridge."""
    _, seq_len = codes.shape
    if seq_len <= 32:
        _, uniq_idx = np.unique(pack_2bit(codes), return_index=True)
    else:
        packed = pack_2bit_multi(codes)
        row_view = packed.view(
            np.dtype((np.void, packed.shape[1] * packed.dtype.itemsize))
        ).ravel()
        _, uniq_idx = np.unique(row_view, return_index=True)

    n_uniq = uniq_idx.shape[0]
    m = min(n_landmarks, n_uniq)
    if m == n_uniq:
        return np.sort(uniq_idx)

    if strategy == "random":
        chosen = rng.choice(uniq_idx, size=m, replace=False)
        return np.sort(chosen)

    if strategy == "stratified":
        # Sample evenly across target quantiles of unique sequences so extremes are well covered
        order = uniq_idx[np.argsort(targets[uniq_idx])]
        bins = np.array_split(order, min(20, m))
        per_bin = m // len(bins)
        rem = m % len(bins)
        chosen_parts = []
        for idx, b in enumerate(bins):
            k = min(len(b), per_bin + (1 if idx < rem else 0))
            chosen_parts.append(rng.choice(b, size=k, replace=False))
        return np.sort(np.concatenate(chosen_parts))

    raise ValueError(f"Unknown landmark strategy: {strategy!r}")


def _solve_spd(lhs: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve symmetric positive-definite linear system using Cholesky with adaptive jitter."""
    from scipy.linalg import LinAlgError, cho_factor, cho_solve

    m = lhs.shape[0]
    diag = np.arange(m)
    for jitter in (0.0, 1e-6, 1e-4, 1e-2):
        try:
            mat = lhs if jitter == 0.0 else lhs.copy()
            if jitter > 0.0:
                mat[diag, diag] += jitter
            c, lower = cho_factor(mat, overwrite_a=False, check_finite=False)
            return cho_solve((c, lower), rhs, check_finite=False)
        except LinAlgError:
            continue
    mat = lhs.copy()
    mat[diag, diag] += 1e-1
    try:
        return np.linalg.solve(mat, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(lhs, rhs, rcond=None)[0]


def _is_better_val_r2(cand: float | None, current_best: float | None) -> bool:
    if cand is None or not np.isfinite(cand):
        return False
    if current_best is None or not np.isfinite(current_best):
        return True
    return cand > current_best


def _accumulate_nystrom_system(
    codes: np.ndarray,
    targets: np.ndarray,
    *,
    encoding: EncodingType,
    gamma: float,
    n_landmarks: int,
    landmark_strategy: Literal["stratified", "random"],
    chunk_size: int,
    use_gpu: bool,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, bool]:
    """Build centered Nyström normal-equation matrices reusable across L2 ``alpha`` values.

    Returns ``(lm_codes, ata_centered, aty, k_mean, k_mm, y_mean, used_gpu)``.
    """
    n, seq_len = codes.shape
    lm_idx = _select_landmarks(codes, targets, n_landmarks, landmark_strategy, rng)
    lm_codes = np.ascontiguousarray(codes[lm_idx], dtype=np.uint8)
    m = lm_codes.shape[0]

    y_mean = float(np.mean(targets))
    y_centered = np.asarray(targets - y_mean, dtype=np.float64)

    used_gpu = bool(use_gpu and cupy_available())
    if used_gpu:
        import cupy as cp
        from cupy.cuda import cublas, device

        is_multi = seq_len > 32
        lm_packed_host = pack_2bit_multi(lm_codes) if is_multi else pack_2bit(lm_codes)
        all_packed = pack_2bit_multi(codes) if is_multi else pack_2bit(codes)
        d_lm_p = cp.asarray(lm_packed_host, dtype=cp.uint64)
        if encoding == "onehot":
            lut_f64 = np.exp(-2.0 * gamma * np.arange(seq_len + 1, dtype=np.float64))
            d_lm_nz = None
        else:
            lut_f64 = build_exp_lut(gamma, seq_len, dtype=np.float64)
            mask_even = cp.uint64(0x5555555555555555)
            one = cp.uint64(1)
            d_lm_nz = (d_lm_p | (d_lm_p >> one)) & mask_even
            if is_multi:
                if m > 0 and d_lm_nz.shape[1] > 0:
                    d_lm_nz[:, 0] |= one
            else:
                d_lm_nz |= one
        d_lut = cp.asarray(lut_f64, dtype=cp.float64)
        k_mm = cp.asnumpy(
            rbf_gram_cupy(
                d_lm_p, d_lm_p, seq_len, gamma, encoding, d_a_nz=d_lm_nz, d_b_nz=d_lm_nz, d_lut=d_lut
            )
        )

        # Fortran-ordered lower-triangle accumulation via cuBLAS DSYRK (half the flops of DGEMM)
        ata_gpu = cp.zeros((m, m), dtype=cp.float64, order="F")
        aty_gpu = cp.zeros((m,), dtype=cp.float64)
        k_sum_gpu = cp.zeros((m,), dtype=cp.float64)
        cublas_handle = device.get_cublas_handle()
        one_f64 = np.array(1.0, dtype=np.float64)

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            b_n = end - start
            d_x_p = cp.asarray(all_packed[start:end], dtype=cp.uint64)
            k_b = rbf_gram_cupy(
                d_x_p, d_lm_p, seq_len, gamma, encoding, d_b_nz=d_lm_nz, d_lut=d_lut
            )
            # C-contiguous k_b (b_n, m) is column-major (m, b_n) = K_b^T
            cublas.dsyrk(
                cublas_handle,
                cublas.CUBLAS_FILL_MODE_LOWER,
                cublas.CUBLAS_OP_N,
                m,
                b_n,
                one_f64.ctypes.data,
                k_b.data.ptr,
                m,
                one_f64.ctypes.data,
                ata_gpu.data.ptr,
                m,
            )
            y_b = cp.asarray(y_centered[start:end], dtype=cp.float64)
            aty_gpu += k_b.T @ y_b
            k_sum_gpu += cp.sum(k_b, axis=0)

        ata = cp.asnumpy(ata_gpu)
        i_upper = np.triu_indices(m, k=1)
        ata[i_upper] = ata.T[i_upper]
        aty = cp.asnumpy(aty_gpu)
        k_mean = cp.asnumpy(k_sum_gpu) / float(n)
    else:
        from scipy.linalg.blas import dsyrk

        lm_packed = pack_2bit(lm_codes) if seq_len <= 32 else pack_2bit_multi(lm_codes)
        all_packed = pack_2bit(codes) if seq_len <= 32 else pack_2bit_multi(codes)
        k_mm = rbf_gram_numba(
            lm_codes, lm_codes, gamma, encoding, a_packed=lm_packed, b_packed=lm_packed
        )

        # Fortran-ordered lower-triangle accumulation via BLAS DSYRK (half the flops of DGEMM)
        ata = np.zeros((m, m), dtype=np.float64, order="F")
        aty = np.zeros((m,), dtype=np.float64)
        k_sum = np.zeros((m,), dtype=np.float64)

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            y_b = y_centered[start:end]
            k_b = rbf_gram_numba(
                codes[start:end],
                lm_codes,
                gamma,
                encoding,
                a_packed=all_packed[start:end],
                b_packed=lm_packed,
            )
            ata = dsyrk(1.0, k_b.T, beta=1.0, c=ata, lower=1, trans=0, overwrite_c=1)
            aty += k_b.T @ y_b
            k_sum += np.sum(k_b, axis=0)

        # Mirror lower triangle to upper triangle for full symmetric LHS
        i_upper = np.triu_indices(m, k=1)
        ata[i_upper] = ata.T[i_upper]
        k_mean = k_sum / float(n)

    ata_centered = ata - float(n) * np.outer(k_mean, k_mean)
    return lm_codes, ata_centered, aty, k_mean, k_mm, y_mean, used_gpu


def _solve_nystrom_from_system(
    lm_codes: np.ndarray,
    ata_centered: np.ndarray,
    aty: np.ndarray,
    k_mean: np.ndarray,
    k_mm: np.ndarray,
    y_mean: float,
    *,
    encoding: EncodingType,
    gamma: float,
    alpha: float,
    target_transform: TargetTransform,
    tss_start: int | None,
    tss_end: int | None,
    name: str,
) -> HarpeSVR:
    """Solve centered Nyström normal equations for a given ``alpha`` and construct ``HarpeSVR``."""
    m, seq_len = lm_codes.shape
    lhs = ata_centered + float(alpha) * k_mm
    lhs[np.arange(m), np.arange(m)] += 1e-8
    weights = _solve_spd(lhs, aty)
    intercept = y_mean - float(np.dot(k_mean, weights))

    return HarpeSVR(
        sv_codes=lm_codes,
        dual_coef=weights,
        intercept=intercept,
        gamma=gamma,
        encoding=encoding,
        seq_length=seq_len,
        target_transform=target_transform,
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
    target_transform: TargetTransform,
    tss_start: int | None,
    tss_end: int | None,
    name: str,
) -> HarpeSVR:
    """Fit an RBF Nyström Kernel Ridge model with exact unpenalized intercept.

    Minimizes ``||K_Nm w + b 1 - y||_2^2 + alpha * w^T K_mm w`` jointly over ``(w, b)``:
    eliminating ``b = y_mean - k_mean^T w`` gives the exact centered normal equations
    ``(K_Nm^T K_Nm - N k_mean k_mean^T + alpha K_mm + jitter I) w = K_Nm^T (y - y_mean)``,
    yielding ``y_hat(x) = sum_j w_j exp(-gamma ||x_j - x||^2) + b``.
    """
    lm_codes, ata_centered, aty, k_mean, k_mm, y_mean, _ = _accumulate_nystrom_system(
        codes,
        targets,
        encoding=encoding,
        gamma=gamma,
        n_landmarks=n_landmarks,
        landmark_strategy=landmark_strategy,
        chunk_size=chunk_size,
        use_gpu=use_gpu,
        rng=rng,
    )
    return _solve_nystrom_from_system(
        lm_codes,
        ata_centered,
        aty,
        k_mean,
        k_mm,
        y_mean,
        encoding=encoding,
        gamma=gamma,
        alpha=alpha,
        target_transform=target_transform,
        tss_start=tss_start,
        tss_end=tss_end,
        name=name,
    )


def sample_balanced_harpe(
    targets: Sequence[float] | np.ndarray,
    n_samples: int,
    *,
    active_threshold: float = 1.0,
    active_fraction: float = 0.5,
    random_state: int = 42,
) -> np.ndarray:
    """Return Kadonaga-style balanced active/inactive indices for HARPE SVR training or testing.

    In Vo ngoc et al. (2020, 2023), ~50% of the 200,000 DPR training sequences have
    activity ``>= 1.0`` and ~50% have activity ``< 1.0`` so high-activity promoters
    are well represented rather than drowned out by inactive background variants.
    """
    y = np.asarray(targets, dtype=np.float64).ravel()
    n_total = y.shape[0]
    if n_samples <= 0 or n_samples > n_total:
        raise ValueError(f"n_samples ({n_samples}) must be in [1, {n_total}].")
    if not (0.0 <= active_fraction <= 1.0):
        raise ValueError(f"active_fraction must be in [0, 1], got {active_fraction}.")

    rng = np.random.default_rng(random_state)
    act_idx = np.where(y >= active_threshold)[0]
    inact_idx = np.where(y < active_threshold)[0]

    want_act = round(n_samples * active_fraction)
    n_act = min(want_act, act_idx.shape[0])
    n_inact = min(n_samples - n_act, inact_idx.shape[0])
    # Top up from whichever pool still has room if one side was smaller than requested
    rem = n_samples - (n_act + n_inact)
    if rem > 0:
        if act_idx.shape[0] - n_act >= rem:
            n_act += rem
        else:
            n_inact += rem

    chosen = np.concatenate(
        [
            rng.choice(act_idx, size=n_act, replace=False) if n_act > 0 else np.empty(0, dtype=np.int64),
            rng.choice(inact_idx, size=n_inact, replace=False) if n_inact > 0 else np.empty(0, dtype=np.int64),
        ]
    )
    rng.shuffle(chosen)
    return chosen


def _split_train_val(
    y: np.ndarray,
    val_fraction: float,
    stratify_bins: int | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(train_idx, val_idx)`` using uniform random or quantile-stratified splitting."""
    n_total = y.shape[0]
    if stratify_bins is None or stratify_bins <= 1:
        perm = rng.permutation(n_total)
        n_val = max(1, round(n_total * val_fraction))
        return perm[n_val:], perm[:n_val]

    order = np.argsort(y)
    bins = np.array_split(order, min(int(stratify_bins), n_total))
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    for b in bins:
        if len(b) == 0:
            continue
        perm_b = rng.permutation(b)
        nv = min(len(b) - 1, max(1, round(len(b) * val_fraction))) if len(b) > 1 else 0
        val_parts.append(perm_b[:nv])
        train_parts.append(perm_b[nv:])
    train_idx = np.concatenate(train_parts)
    val_idx = np.concatenate(val_parts)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def train_svr(
    sequences: Sequence[str] | np.ndarray,
    targets: Sequence[float] | np.ndarray,
    *,
    backend: TrainBackend = "auto",
    encoding: EncodingType = "onehot",
    C: float = 10.0,
    gamma: float = 0.1,
    epsilon: float = 0.5,
    scale_y: bool = False,
    target_transform: TargetTransform = "none",
    cache_size: float = 2000.0,
    # Nyström-specific options
    n_landmarks: int = 8192,
    alpha: float = 1.0,
    landmark_strategy: Literal["stratified", "random"] = "stratified",
    chunk_size: int = 8192,
    use_gpu: bool = True,
    # Evaluation & metadata
    val_fraction: float = 0.0,
    stratify_bins: int | None = None,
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
        - ``"nystrom"``: fast CuPy (GPU) / Numba-CPU Nyström RBF Kernel Ridge approximation
          that exports into the exact same :class:`HarpeSVR` inference representation.
    encoding : {"onehot", "r_treatment"}
        Sequence feature encoding (``"onehot"`` recommended for new models, matching 2026 Inr models).
    C, gamma, epsilon : float
        RBF epsilon-SVR hyperparameters (``gamma=0.1, C=10.0, epsilon=0.5`` are typical HARPE defaults;
        2020/2023 R models used ``epsilon=0.1`` with ``encoding="r_treatment"``).
    scale_y : bool
        If True, standardize training targets before fitting ``sklearn`` / ``cuml`` SVR and store
        ``y_center`` / ``y_scale`` on the returned :class:`HarpeSVR`.
    target_transform : {"none", "log1p"}
        Optional variance-stabilizing target transform applied during fitting and inverted
        automatically via ``expm1`` during prediction (``"log1p"`` substantially improves
        accuracy on heavy-tailed HARPE score distributions).
    """
    if target_transform not in ("none", "log1p"):
        raise ValueError(f"Unsupported target_transform: {target_transform!r}")
    if gamma < 0.0 or not np.isfinite(gamma):
        raise ValueError(f"gamma must be finite and >= 0, got {gamma!r}.")
    if C <= 0.0 or not np.isfinite(C):
        raise ValueError(f"C must be finite and > 0, got {C!r}.")
    if epsilon < 0.0 or not np.isfinite(epsilon):
        raise ValueError(f"epsilon must be finite and >= 0, got {epsilon!r}.")
    if alpha < 0.0 or not np.isfinite(alpha):
        raise ValueError(f"alpha must be finite and >= 0, got {alpha!r}.")
    if n_landmarks < 1:
        raise ValueError(f"n_landmarks must be >= 1, got {n_landmarks}.")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
    codes, _ = encode_uint8(sequences, allow_ambiguous=False)
    y = np.asarray(targets, dtype=np.float64).ravel()
    if codes.shape[0] != y.shape[0]:
        raise ValueError(f"Number of sequences ({codes.shape[0]}) != number of targets ({y.shape[0]}).")
    if codes.shape[0] < 2:
        raise ValueError("At least 2 sequences are required for training.")

    rng = np.random.default_rng(random_state)

    if val_fraction > 0.0:
        if not (0.0 < val_fraction < 1.0):
            raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}.")
        train_idx, val_idx = _split_train_val(y, val_fraction, stratify_bins, rng)
        train_codes, train_y = codes[train_idx], y[train_idx]
        val_codes, val_y = codes[val_idx], y[val_idx]
    else:
        train_codes, train_y = codes, y
        val_codes, val_y = None, None

    resolved = backend
    if resolved == "auto":
        resolved = "cuml" if cuml_available() else "sklearn"

    if target_transform == "log1p":
        if np.any(train_y <= -1.0):
            raise ValueError("target_transform='log1p' requires all training targets > -1.0.")
        fit_y = np.log1p(train_y)
    else:
        fit_y = train_y

    y_center = 0.0
    y_scale = 1.0
    if scale_y and resolved in ("sklearn", "cuml"):
        y_center = float(np.mean(fit_y))
        std = float(np.std(fit_y, ddof=1)) if fit_y.shape[0] > 1 else 1.0
        y_scale = std if std > 0.0 else 1.0
        fit_y = (fit_y - y_center) / y_scale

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
        est.fit(x_train, fit_y)
        model = from_sklearn_svr(est, encoding=encoding, name=name)
        model.y_center = y_center
        model.y_scale = y_scale
        model.target_transform = target_transform
        model.tss_start = tss_start
        model.tss_end = tss_end
        params = {
            "C": C,
            "gamma": gamma,
            "epsilon": epsilon,
            "encoding": encoding,
            "scale_y": scale_y,
            "target_transform": target_transform,
        }
    elif resolved == "cuml":
        if not cuml_available():
            raise ImportError(
                "backend='cuml' requires RAPIDS cuML (Linux/WSL2 + NVIDIA GPU). "
                "Install with `pip install \"harpe-svr[gpu,cuml]\"`."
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
        est.fit(x_train, fit_y.astype(np.float32))
        model = from_sklearn_svr(est, encoding=encoding, name=name)
        model.y_center = y_center
        model.y_scale = y_scale
        model.target_transform = target_transform
        model.tss_start = tss_start
        model.tss_end = tss_end
        model.metadata["source_format"] = "cuml_svr"
        params = {
            "C": C,
            "gamma": gamma,
            "epsilon": epsilon,
            "encoding": encoding,
            "scale_y": scale_y,
            "target_transform": target_transform,
        }
    elif resolved == "nystrom":
        model = _fit_nystrom_krr(
            train_codes,
            fit_y,
            encoding=encoding,
            gamma=gamma,
            alpha=alpha,
            n_landmarks=n_landmarks,
            landmark_strategy=landmark_strategy,
            chunk_size=chunk_size,
            use_gpu=use_gpu,
            rng=rng,
            target_transform=target_transform,
            tss_start=tss_start,
            tss_end=tss_end,
            name=name,
        )
        params = {
            "gamma": gamma,
            "alpha": alpha,
            "n_landmarks": model.n_support,
            "encoding": encoding,
            "target_transform": target_transform,
            "use_gpu": bool(use_gpu and cupy_available()),
        }
    else:
        raise ValueError(f"Unknown training backend: {resolved!r}")
    fit_seconds = time.perf_counter() - t0

    eval_backend = "numba" if (resolved == "nystrom" and not use_gpu) else "auto"
    train_pred = model.predict(train_codes, backend=eval_backend, deduplicate=False)
    train_r2, train_pearson, train_spearman = _eval_metrics(train_y, train_pred)

    val_r2: float | None = None
    val_pearson: float | None = None
    val_spearman: float | None = None
    n_val_out = 0
    if val_codes is not None and val_y is not None:
        n_val_out = val_codes.shape[0]
        val_pred = model.predict(val_codes, backend=eval_backend, deduplicate=False)
        val_r2, val_pearson, val_spearman = _eval_metrics(val_y, val_pred)

    return TrainResult(
        model=model,
        backend=resolved,
        fit_seconds=fit_seconds,
        n_train=train_codes.shape[0],
        n_val=n_val_out,
        train_r2=train_r2,
        train_pearson=train_pearson,
        train_spearman=train_spearman,
        val_r2=val_r2,
        val_pearson=val_pearson,
        val_spearman=val_spearman,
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
    landmark_strategy: Literal["stratified", "random"] = "stratified",
    chunk_size: int = 8192,
    use_gpu: bool = True,
    scale_y: bool = False,
    target_transform: TargetTransform = "none",
    cache_size: float = 2000.0,
    val_fraction: float = 0.1,
    stratify_bins: int | None = None,
    random_state: int = 42,
    tss_start: int | None = None,
    tss_end: int | None = None,
    name: str = "custom_harpe_svr",
) -> tuple[TrainResult, list[dict[str, Any]]]:
    """Run a hyperparameter grid search over validation R² and return ``(best_result, table)``."""
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"grid_search_svr requires val_fraction in (0, 1), got {val_fraction}.")

    codes, _ = encode_uint8(sequences, allow_ambiguous=False)
    y = np.asarray(targets, dtype=np.float64).ravel()

    resolved = backend
    if resolved == "auto":
        resolved = "cuml" if cuml_available() else "sklearn"

    records: list[dict[str, Any]] = []
    best: TrainResult | None = None

    if resolved == "nystrom":
        gamma_list = list(gammas)
        alpha_list = list(alphas)
        if not gamma_list or not alpha_list:
            raise ValueError("Hyperparameter grid is empty.")
        if target_transform not in ("none", "log1p"):
            raise ValueError(f"Unsupported target_transform: {target_transform!r}")
        if n_landmarks < 1:
            raise ValueError(f"n_landmarks must be >= 1, got {n_landmarks}.")
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
        if any(g < 0.0 or not np.isfinite(g) for g in gamma_list):
            raise ValueError("All gamma values must be finite and >= 0.")
        if any(a < 0.0 or not np.isfinite(a) for a in alpha_list):
            raise ValueError("All alpha values must be finite and >= 0.")
        if codes.shape[0] != y.shape[0]:
            raise ValueError(
                f"Number of sequences ({codes.shape[0]}) != number of targets ({y.shape[0]})."
            )
        if codes.shape[0] < 2:
            raise ValueError("At least 2 sequences are required for training.")

        rng = np.random.default_rng(random_state)
        train_idx, val_idx = _split_train_val(y, val_fraction, stratify_bins, rng)
        train_codes, train_y = codes[train_idx], y[train_idx]
        val_codes, val_y = codes[val_idx], y[val_idx]
        if target_transform == "log1p":
            if np.any(train_y <= -1.0):
                raise ValueError("target_transform='log1p' requires all training targets > -1.0.")
            fit_y = np.log1p(train_y)
        else:
            fit_y = train_y

        y_train_ss_tot = float(np.sum((train_y - np.mean(train_y)) ** 2))
        eval_backend = "numba" if not use_gpu else "auto"
        for g in gamma_list:
            t_accum0 = time.perf_counter()
            lm_codes, ata_centered, aty, k_mean, k_mm, y_mean, used_gpu = (
                _accumulate_nystrom_system(
                    train_codes,
                    fit_y,
                    encoding=encoding,
                    gamma=float(g),
                    n_landmarks=n_landmarks,
                    landmark_strategy=landmark_strategy,
                    chunk_size=chunk_size,
                    use_gpu=use_gpu,
                    rng=copy.deepcopy(rng),
                )
            )
            accum_s = time.perf_counter() - t_accum0
            for idx_a, a in enumerate(alpha_list):
                t_solve0 = time.perf_counter()
                model = _solve_nystrom_from_system(
                    lm_codes,
                    ata_centered,
                    aty,
                    k_mean,
                    k_mm,
                    y_mean,
                    encoding=encoding,
                    gamma=float(g),
                    alpha=float(a),
                    target_transform=target_transform,
                    tss_start=tss_start,
                    tss_end=tss_end,
                    name=name,
                )
                solve_s = time.perf_counter() - t_solve0
                fit_s = accum_s + solve_s if idx_a == 0 else solve_s
                if target_transform == "none":
                    # Exact O(m^2) training R^2 from cached normal equations without re-scoring N sequences
                    w = model.dual_coef
                    ss_res = float(w @ (ata_centered @ w) - 2.0 * np.dot(w, aty) + y_train_ss_tot)
                    train_r2 = 1.0 - ss_res / y_train_ss_tot if y_train_ss_tot > 0.0 else float("nan")
                    train_pearson = float("nan")
                    train_spearman = float("nan")
                else:
                    train_pred = model.predict(train_codes, backend=eval_backend, deduplicate=False)
                    train_r2, train_pearson, train_spearman = _eval_metrics(train_y, train_pred)
                val_pred = model.predict(val_codes, backend=eval_backend, deduplicate=False)
                val_r2, val_pearson, val_spearman = _eval_metrics(val_y, val_pred)
                res = TrainResult(
                    model=model,
                    backend="nystrom",
                    fit_seconds=fit_s,
                    n_train=train_codes.shape[0],
                    n_val=val_codes.shape[0],
                    train_r2=train_r2,
                    train_pearson=train_pearson,
                    train_spearman=train_spearman,
                    val_r2=val_r2,
                    val_pearson=val_pearson,
                    val_spearman=val_spearman,
                    params={
                        "gamma": g,
                        "alpha": a,
                        "n_landmarks": model.n_support,
                        "encoding": encoding,
                        "target_transform": target_transform,
                        "use_gpu": used_gpu,
                    },
                )
                records.append(
                    {
                        "gamma": g,
                        "alpha": a,
                        "val_r2": res.val_r2,
                        "val_pearson": res.val_pearson,
                        "val_spearman": res.val_spearman,
                        "train_r2": res.train_r2,
                        "n_support": res.model.n_support,
                        "fit_seconds": res.fit_seconds,
                    }
                )
                if best is None or _is_better_val_r2(res.val_r2, best.val_r2):
                    best = res
        assert best is not None
        if target_transform == "none":
            best_train_pred = best.model.predict(
                train_codes, backend=eval_backend, deduplicate=False
            )
            best.train_r2, best.train_pearson, best.train_spearman = _eval_metrics(
                train_y, best_train_pred
            )
        return best, records

    grid = [
        {"C": c, "gamma": g, "epsilon": e}
        for c in C_values
        for g in gammas
        for e in epsilons
    ]
    if not grid:
        raise ValueError("Hyperparameter grid is empty.")

    for hp in grid:
        res = train_svr(
            codes,
            y,
            backend=resolved,
            encoding=encoding,
            C=hp.get("C", 10.0),
            gamma=hp["gamma"],
            epsilon=hp.get("epsilon", 0.5),
            scale_y=scale_y,
            target_transform=target_transform,
            cache_size=cache_size,
            alpha=hp.get("alpha", 1.0),
            n_landmarks=n_landmarks,
            landmark_strategy=landmark_strategy,
            chunk_size=chunk_size,
            use_gpu=use_gpu,
            val_fraction=val_fraction,
            stratify_bins=stratify_bins,
            random_state=random_state,
            tss_start=tss_start,
            tss_end=tss_end,
            name=name,
        )
        row = {
            **hp,
            "val_r2": res.val_r2,
            "val_pearson": res.val_pearson,
            "val_spearman": res.val_spearman,
            "train_r2": res.train_r2,
            "n_support": res.model.n_support,
            "fit_seconds": res.fit_seconds,
        }
        records.append(row)
        if best is None or _is_better_val_r2(res.val_r2, best.val_r2):
            best = res

    assert best is not None
    return best, records
