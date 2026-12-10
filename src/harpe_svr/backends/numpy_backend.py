"""Pure-NumPy chunked BLAS inference backend (zero-compilation fallback)."""

from __future__ import annotations

import numpy as np

from harpe_svr.encoding import encode_features
from harpe_svr.registry import EncodingType


def predict_numpy(
    query_codes: np.ndarray,
    sv_codes: np.ndarray,
    dual_coef: np.ndarray,
    intercept: float,
    gamma: float,
    encoding: EncodingType,
    y_center: float = 0.0,
    y_scale: float = 1.0,
    dtype: np.dtype | type = np.float64,
    batch_size: int = 512,
    sv_features: np.ndarray | None = None,
    sv_norm2: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate exact RBF SVR scores using chunked NumPy BLAS matrix multiplication.

    Always accumulates in ``float64`` to avoid catastrophic cancellation on large-C
    HARPE models (where ``sum(|dual_coef|)`` can exceed ``1e7``), then casts the
    final predictions to ``dtype``.
    """
    n_queries = query_codes.shape[0]
    out_dtype = np.dtype(dtype)
    if n_queries == 0:
        return np.empty((0,), dtype=out_dtype)

    if sv_features is None:
        sv_features = encode_features(sv_codes, encoding=encoding, dtype=np.float64)
    else:
        sv_features = np.asarray(sv_features, dtype=np.float64)

    if sv_norm2 is None:
        sv_norm2 = np.sum(sv_features * sv_features, axis=1)
    else:
        sv_norm2 = np.asarray(sv_norm2, dtype=np.float64)

    coef = np.asarray(dual_coef, dtype=np.float64)
    neg_gamma = float(-gamma)

    preds = np.empty(n_queries, dtype=np.float64)
    for start in range(0, n_queries, batch_size):
        end = min(start + batch_size, n_queries)
        q_feat = encode_features(query_codes[start:end], encoding=encoding, dtype=np.float64)
        q_norm2 = np.sum(q_feat * q_feat, axis=1)
        d2 = q_norm2[:, None] + sv_norm2[None, :] - 2.0 * (q_feat @ sv_features.T)
        np.maximum(d2, 0.0, out=d2)
        d2 *= neg_gamma
        np.exp(d2, out=d2)
        preds[start:end] = d2 @ coef + float(intercept)

    if y_scale != 1.0 or y_center != 0.0:
        preds = preds * float(y_scale) + float(y_center)
    return preds.astype(out_dtype, copy=False)
