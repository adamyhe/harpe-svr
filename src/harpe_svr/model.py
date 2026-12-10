"""Unified HarpeSVR model class for fast, exact core promoter SVR scoring."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from harpe_svr.backends import (
    cupy_available,
    numba_available,
    predict_cupy,
    predict_numba,
    predict_numpy,
)
from harpe_svr.encoding import (
    encode_uint8,
    extract_sliding_windows,
    extract_tss_window,
    pack_2bit,
    pack_nonzero_mask,
    reverse_complement,
)
from harpe_svr.registry import EncodingType

BackendName = Literal["auto", "numpy", "numba", "cupy", "lut"]


@dataclass
class HarpeSVR:
    """Unified, backend-agnostic representation of a HARPE RBF-kernel SVR model.

    All official R (``e1071``) and Python (``scikit-learn``) Kadonaga lab models,
    as well as newly trained models (``sklearn``, ``cuml``, ``nystrom``), share this
    exact compact representation (``uint8`` support vectors + dual coefficients).
    """

    sv_codes: np.ndarray
    dual_coef: np.ndarray
    intercept: float
    gamma: float
    encoding: EncodingType
    seq_length: int
    y_center: float = 0.0
    y_scale: float = 1.0
    tss_start: int | None = None
    tss_end: int | None = None
    name: str = "custom"
    metadata: dict[str, Any] = field(default_factory=dict)

    # Lazily cached derived arrays (not serialized unless LUT is explicitly saved)
    _sv_packed: np.ndarray | None = field(default=None, init=False, repr=False)
    _sv_nz: np.ndarray | None = field(default=None, init=False, repr=False)
    _gpu_cache: dict[tuple[str, str], tuple] = field(default_factory=dict, init=False, repr=False)
    _lut: np.ndarray | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.sv_codes = np.ascontiguousarray(self.sv_codes, dtype=np.uint8)
        self.dual_coef = np.ascontiguousarray(self.dual_coef, dtype=np.float64).ravel()
        if self.sv_codes.ndim != 2:
            raise ValueError(f"sv_codes must be 2D (n_sv, L), got shape {self.sv_codes.shape}.")
        if self.sv_codes.shape[0] != self.dual_coef.shape[0]:
            raise ValueError(
                f"sv_codes rows ({self.sv_codes.shape[0]}) != dual_coef length ({self.dual_coef.shape[0]})."
            )
        if self.sv_codes.shape[1] != self.seq_length:
            raise ValueError(
                f"sv_codes width ({self.sv_codes.shape[1]}) != seq_length ({self.seq_length})."
            )
        if self.encoding not in ("onehot", "r_treatment"):
            raise ValueError(f"Unsupported encoding: {self.encoding!r}")
        self.intercept = float(self.intercept)
        self.gamma = float(self.gamma)
        self.y_center = float(self.y_center)
        self.y_scale = float(self.y_scale)

    @property
    def n_support(self) -> int:
        """Number of support vectors (or Nyström landmarks)."""
        return int(self.sv_codes.shape[0])

    @property
    def has_lut(self) -> bool:
        """Return True if an exhaustive 4^L exact lookup table is loaded."""
        return self._lut is not None

    def _ensure_packed(self) -> tuple[np.ndarray, np.ndarray | None]:
        if self._sv_packed is None:
            self._sv_packed = pack_2bit(self.sv_codes)
        if self.encoding == "r_treatment" and self._sv_nz is None:
            self._sv_nz = pack_nonzero_mask(self._sv_packed, "r_treatment")
        return self._sv_packed, self._sv_nz

    def _resolve_backend(self, backend: BackendName) -> str:
        if backend == "auto":
            if self._lut is not None:
                return "lut"
            if numba_available():
                return "numba"
            return "numpy"
        if backend == "lut" and self._lut is None:
            raise RuntimeError(
                "backend='lut' requested, but no lookup table has been built. "
                "Call model.build_lut() first."
            )
        if backend == "cupy" and not cupy_available():
            raise RuntimeError(
                "backend='cupy' requested, but CuPy / CUDA GPU is unavailable. "
                "Install with `pip install harpe-svr[gpu]` on a CUDA-capable machine."
            )
        if backend == "numba" and not numba_available():
            raise RuntimeError("backend='numba' requested, but Numba is not installed.")
        if backend not in ("numpy", "numba", "cupy", "lut"):
            raise ValueError(f"Unknown backend: {backend!r}")
        return backend

    def predict(
        self,
        sequences: Sequence[str] | np.ndarray,
        *,
        backend: BackendName = "auto",
        dtype: str | np.dtype | type = np.float64,
        allow_ambiguous: bool = False,
        deduplicate: bool = True,
        round_digits: int | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Predict SVR transcription-strength scores for fixed-length DNA sequences.

        Parameters
        ----------
        sequences : Sequence[str] | np.ndarray
            Iterable of DNA strings of length ``self.seq_length``, or a pre-encoded
            ``uint8[N, L]`` array.
        backend : {"auto", "numpy", "numba", "cupy", "lut"}
            Execution backend. ``"auto"`` uses an exhaustive LUT if built, otherwise
            parallel Numba (falling back to NumPy).
        dtype : np.dtype | str
            Computation precision (``np.float64`` for bit-exact equivalence with
            LIBSVM/e1071/sklearn, ``np.float32`` for maximum throughput).
        allow_ambiguous : bool
            If True, sequences containing non-ACGT bases (e.g., ``N``) return ``NaN``
            instead of raising ``ValueError``.
        deduplicate : bool
            If True (default), score unique sequences once and scatter back.
        round_digits : int | None
            Optional decimal rounding (the original Kadonaga scripts round to 2).
        batch_size : int | None
            Optional batch size override for ``numpy`` or ``cupy`` backends.
        """
        codes, valid_mask = encode_uint8(
            sequences, expected_length=self.seq_length, allow_ambiguous=allow_ambiguous
        )
        out_dtype = np.dtype(dtype)
        n_total = codes.shape[0]
        if n_total == 0:
            return np.empty((0,), dtype=out_dtype)

        all_valid = bool(np.all(valid_mask))
        valid_codes = codes if all_valid else codes[valid_mask]

        resolved = self._resolve_backend(backend)
        if valid_codes.shape[0] == 0:
            scores = np.full(n_total, np.nan, dtype=out_dtype)
            return scores

        if resolved == "lut":
            packed = pack_2bit(valid_codes)
            valid_scores = self._lut[packed].astype(out_dtype, copy=False)  # type: ignore[index]
        else:
            if deduplicate and self.seq_length <= 32 and valid_codes.shape[0] > 1:
                packed_q = pack_2bit(valid_codes)
                _, first_idx, inv_idx = np.unique(
                    packed_q, return_index=True, return_inverse=True
                )
                if first_idx.shape[0] < valid_codes.shape[0]:
                    uniq_scores = self._predict_core(
                        valid_codes[first_idx], resolved, out_dtype, batch_size
                    )
                    valid_scores = uniq_scores[inv_idx]
                else:
                    valid_scores = self._predict_core(valid_codes, resolved, out_dtype, batch_size)
            else:
                valid_scores = self._predict_core(valid_codes, resolved, out_dtype, batch_size)

        if all_valid:
            scores = valid_scores
        else:
            scores = np.full(n_total, np.nan, dtype=out_dtype)
            scores[valid_mask] = valid_scores

        if round_digits is not None:
            scores = np.round(scores, round_digits)
        return scores

    def _predict_core(
        self,
        codes: np.ndarray,
        backend: str,
        dtype: np.dtype,
        batch_size: int | None,
    ) -> np.ndarray:
        if backend == "numba":
            sv_packed, sv_nz = (
                self._ensure_packed() if self.seq_length <= 32 else (None, None)
            )
            return predict_numba(
                codes,
                self.sv_codes,
                self.dual_coef,
                self.intercept,
                self.gamma,
                self.encoding,
                y_center=self.y_center,
                y_scale=self.y_scale,
                dtype=dtype,
                sv_packed=sv_packed,
                sv_nz=sv_nz,
            )
        if backend == "cupy":
            sv_packed, sv_nz = self._ensure_packed()
            kwargs: dict[str, Any] = {}
            if batch_size is not None:
                kwargs["batch_size"] = batch_size
            return predict_cupy(
                codes,
                self.sv_codes,
                self.dual_coef,
                self.intercept,
                self.gamma,
                self.encoding,
                y_center=self.y_center,
                y_scale=self.y_scale,
                dtype=dtype,
                sv_packed=sv_packed,
                sv_nz=sv_nz,
                gpu_cache=self._gpu_cache,
                **kwargs,
            )
        if backend == "numpy":
            kwargs = {}
            if batch_size is not None:
                kwargs["batch_size"] = batch_size
            return predict_numpy(
                codes,
                self.sv_codes,
                self.dual_coef,
                self.intercept,
                self.gamma,
                self.encoding,
                y_center=self.y_center,
                y_scale=self.y_scale,
                dtype=dtype,
                **kwargs,
            )
        raise ValueError(f"Unsupported backend: {backend!r}")

    def scan(
        self,
        sequence: str,
        *,
        stride: int = 1,
        strand: Literal["+", "-", "both"] = "+",
        backend: BackendName = "auto",
        dtype: str | np.dtype | type = np.float32,
        deduplicate: bool = True,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]] | tuple[np.ndarray, np.ndarray]:
        """Score sliding windows of length ``self.seq_length`` across a DNA sequence.

        Windows containing ambiguous bases (e.g. ``N``) receive ``NaN``.
        When ``strand="both"``, returns ``{"+": (pos, scores), "-": (pos, scores)}``
        where ``"-"`` scores are aligned to the 0-based forward-strand window start.
        """
        if strand not in ("+", "-", "both"):
            raise ValueError(f"strand must be '+', '-', or 'both', got {strand!r}.")

        def _scan_one(seq_str: str) -> tuple[np.ndarray, np.ndarray]:
            codes, valid_mask, positions = extract_sliding_windows(
                seq_str, window=self.seq_length, stride=stride, allow_ambiguous=True
            )
            if codes.shape[0] == 0:
                return positions, np.empty((0,), dtype=np.dtype(dtype))
            scores = self.predict(
                codes,
                backend=backend,
                dtype=dtype,
                allow_ambiguous=True,
                deduplicate=deduplicate,
            )
            scores[~valid_mask] = np.nan
            return positions, scores

        if strand == "+":
            return _scan_one(sequence)
        if strand == "-":
            rc_seq = reverse_complement(sequence)
            pos_rc, scores_rc = _scan_one(rc_seq)
            n = len(sequence)
            # Forward-strand 0-based start of each reverse-complement window
            fwd_pos = (n - self.seq_length - pos_rc)[::-1]
            return fwd_pos, scores_rc[::-1]
        pos_fwd, sc_fwd = _scan_one(sequence)
        rc_seq = reverse_complement(sequence)
        pos_rc, sc_rc = _scan_one(rc_seq)
        n = len(sequence)
        fwd_pos_rc = (n - self.seq_length - pos_rc)[::-1]
        return {"+": (pos_fwd, sc_fwd), "-": (fwd_pos_rc, sc_rc[::-1])}

    def build_lut(
        self,
        *,
        backend: BackendName = "auto",
        dtype: str | np.dtype | type = np.float32,
        max_length: int = 12,
        chunk_size: int = 262144,
    ) -> np.ndarray:
        """Precompute an exact exhaustive 4^L lookup table for O(1) scoring.

        Practical for ``Inr10`` (4^10 = 1,048,576 entries, 4 MB in float32) and
        ``TATA`` (4^12 = 16,777,216 entries, 64 MB in float32).
        """
        if self.seq_length > max_length:
            raise ValueError(
                f"Model seq_length={self.seq_length} exceeds max_length={max_length} "
                f"(4^{self.seq_length} = {4**self.seq_length:,} entries). "
                "Increase max_length only if you have sufficient memory."
            )
        out_dtype = np.dtype(dtype)
        total = 4**self.seq_length
        # Temporarily bypass any existing LUT during build
        compute_backend = backend
        if compute_backend in ("auto", "lut"):
            compute_backend = "cupy" if cupy_available() else ("numba" if numba_available() else "numpy")

        lut = np.empty(total, dtype=out_dtype)
        shifts = (2 * np.arange(self.seq_length, dtype=np.uint64))[None, :]
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            idx = np.arange(start, end, dtype=np.uint64)[:, None]
            codes = ((idx >> shifts) & np.uint64(3)).astype(np.uint8)
            lut[start:end] = self._predict_core(codes, compute_backend, out_dtype, batch_size=None)

        self._lut = lut
        return lut

    def clear_lut(self) -> None:
        """Release the cached exhaustive lookup table from memory."""
        self._lut = None

    def save(self, path: str | Path, *, include_lut: bool = False) -> Path:
        """Save this model to a portable compressed ``.npz`` archive."""
        from harpe_svr.io import save_model

        return save_model(self, path, include_lut=include_lut)

    @classmethod
    def load(
        cls,
        name_or_path: str | Path,
        *,
        cache_dir: str | Path | None = None,
        download: bool = True,
    ) -> HarpeSVR:
        """Load a model from a local ``.npz``/``.model.gz``/``.SVR`` file or official GEO name."""
        from harpe_svr.hub import load_model

        return load_model(name_or_path, cache_dir=cache_dir, download=download)


def score_promoters(
    promoters: Sequence[str],
    tss_offset: int,
    models: Mapping[str, HarpeSVR] | Sequence[HarpeSVR],
    *,
    backend: BackendName = "auto",
    dtype: str | np.dtype | type = np.float64,
    allow_ambiguous: bool = False,
    round_digits: int | None = None,
) -> dict[str, np.ndarray]:
    """Score aligned promoter sequences across multiple core promoter models at once.

    Each model slices its own TSS-relative coordinate window ``[tss_start, tss_end]``
    around ``tss_offset`` (the 0-based index of the ``+1`` TSS in each string).
    """
    model_map: dict[str, HarpeSVR]
    if isinstance(models, Mapping):
        model_map = dict(models)
    else:
        model_map = {m.name: m for m in models}

    results: dict[str, np.ndarray] = {}
    for label, model in model_map.items():
        if model.tss_start is None or model.tss_end is None:
            raise ValueError(
                f"Model {label!r} does not define tss_start/tss_end coordinates; "
                "extract its window manually and call model.predict()."
            )
        windows = [
            extract_tss_window(seq, model.tss_start, model.tss_end, tss_offset)
            for seq in promoters
        ]
        results[label] = model.predict(
            windows,
            backend=backend,
            dtype=dtype,
            allow_ambiguous=allow_ambiguous,
            round_digits=round_digits,
        )
    return results
