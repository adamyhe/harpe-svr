"""Unified HarpeSVR model class for fast, exact core promoter SVR scoring."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from harpe_svr.backends import (
    cupy_available,
    predict_cupy,
    predict_numba,
)
from harpe_svr.encoding import (
    encode_uint8,
    extract_sliding_windows,
    extract_sliding_windows_packed,
    extract_tss_window,
    pack_2bit,
    pack_2bit_multi,
    reverse_complement_uint8,
)
from harpe_svr.registry import EncodingType

BackendName = Literal["auto", "numba", "cupy", "lut"]
TargetTransform = Literal["none", "log1p"]

# Auto-dispatch threshold (n_queries * n_support) for selecting CuPy GPU over Numba CPU.
_AUTO_CUPY_WORK_THRESHOLD = 10_000_000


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
    target_transform: TargetTransform = "none"
    tss_start: int | None = None
    tss_end: int | None = None
    name: str = "custom"
    metadata: dict[str, Any] = field(default_factory=dict)

    # Lazily cached derived arrays (not serialized unless LUT is explicitly saved)
    _sv_packed: np.ndarray | None = field(default=None, init=False, repr=False)
    _gpu_cache: dict[tuple[Any, ...], tuple] = field(default_factory=dict, init=False, repr=False)
    _lut: np.ndarray | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.sv_codes = np.ascontiguousarray(self.sv_codes, dtype=np.uint8)
        self.dual_coef = np.ascontiguousarray(self.dual_coef, dtype=np.float64).ravel()
        if self.seq_length < 1:
            raise ValueError(f"seq_length must be >= 1, got {self.seq_length}.")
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
        if self.sv_codes.size > 0 and int(self.sv_codes.max()) >= 4:
            raise ValueError("sv_codes must contain only valid nucleotide codes in 0..3 (A/C/G/T).")
        if self.encoding not in ("onehot", "r_treatment"):
            raise ValueError(f"Unsupported encoding: {self.encoding!r}")
        if self.target_transform not in ("none", "log1p"):
            raise ValueError(f"Unsupported target_transform: {self.target_transform!r}")
        self.intercept = float(self.intercept)
        self.gamma = float(self.gamma)
        self.y_center = float(self.y_center)
        self.y_scale = float(self.y_scale)
        if not np.isfinite(self.gamma) or self.gamma < 0.0:
            raise ValueError(f"gamma must be finite and >= 0, got {self.gamma!r}.")
        if not np.isfinite(self.intercept):
            raise ValueError(f"intercept must be finite, got {self.intercept!r}.")
        if not np.isfinite(self.y_center) or not np.isfinite(self.y_scale):
            raise ValueError(
                f"y_center and y_scale must be finite, got ({self.y_center!r}, {self.y_scale!r})."
            )

    @property
    def n_support(self) -> int:
        """Number of support vectors (or Nyström landmarks)."""
        return int(self.sv_codes.shape[0])

    @property
    def has_lut(self) -> bool:
        """Return True if an exhaustive 4^L exact lookup table is loaded."""
        return self._lut is not None

    def _ensure_packed(self) -> np.ndarray:
        if self._sv_packed is None:
            self._sv_packed = (
                pack_2bit(self.sv_codes)
                if self.seq_length <= 32
                else pack_2bit_multi(self.sv_codes)
            )
        return self._sv_packed

    def _resolve_backend(self, backend: BackendName, n_queries: int | None = None) -> str:
        if backend == "auto":
            if self._lut is not None:
                return "lut"
            if (
                n_queries is not None
                and n_queries * self.n_support >= _AUTO_CUPY_WORK_THRESHOLD
                and cupy_available()
            ):
                return "cupy"
            return "numba"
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
        if backend not in ("numba", "cupy", "lut"):
            raise ValueError(f"Unknown backend: {backend!r}")
        return backend

    def predict(
        self,
        sequences: Sequence[str] | np.ndarray,
        *,
        backend: BackendName = "auto",
        dtype: str | np.dtype | type = np.float64,
        allow_ambiguous: bool = False,
        deduplicate: bool | Literal["auto"] = "auto",
        round_digits: int | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Predict SVR transcription-strength scores for fixed-length DNA sequences.

        Parameters
        ----------
        sequences : Sequence[str] | np.ndarray
            Iterable of DNA strings of length ``self.seq_length``, or a pre-encoded
            ``uint8[N, L]`` array.
        backend : {"auto", "numba", "cupy", "lut"}
            Execution backend. ``"auto"`` uses an exhaustive LUT if built, CuPy GPU
            when available and ``n_queries * n_support >= 10_000_000``, and parallel
            Numba CPU otherwise.
        dtype : np.dtype | str
            Computation precision (``np.float64`` for bit-exact equivalence with
            LIBSVM/e1071/sklearn, ``np.float32`` for maximum throughput).
        allow_ambiguous : bool
            If True, sequences containing non-ACGT bases (e.g., ``N``) return ``NaN``
            instead of raising ``ValueError``.
        deduplicate : bool | "auto"
            If True, score unique sequences once and scatter back. ``"auto"`` (default)
            deduplicates on CPU and on large-SV GPU models, while skipping CPU sorting
            on small-SV GPU calls where direct scoring is faster than ``np.unique``.
        round_digits : int | None
            Optional decimal rounding (the original Kadonaga scripts round to 2).
        batch_size : int | None
            Optional batch size override for the ``cupy`` backend.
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

        if valid_codes.shape[0] == 0:
            self._resolve_backend(backend)
            return np.full(n_total, np.nan, dtype=out_dtype)

        if backend == "lut" or (backend == "auto" and self._lut is not None):
            resolved = self._resolve_backend(backend)
            packed = pack_2bit(valid_codes)
            valid_scores = self._lut[packed].astype(out_dtype, copy=False)  # type: ignore[index]
        else:
            if deduplicate == "auto":
                probe_backend = self._resolve_backend(backend, n_queries=int(valid_codes.shape[0]))
                do_dedup = not (
                    probe_backend == "cupy"
                    and valid_codes.shape[0] >= 50_000
                    and self.n_support <= 25_000
                )
            elif isinstance(deduplicate, bool):
                do_dedup = deduplicate
            else:
                raise ValueError(
                    f"deduplicate must be True, False, or 'auto', got {deduplicate!r}."
                )

            if do_dedup and valid_codes.shape[0] > 1:
                if self.seq_length <= 32:
                    packed_q = pack_2bit(valid_codes)
                    uniq_packed, first_idx, inv_idx = np.unique(
                        packed_q, return_index=True, return_inverse=True
                    )
                    if first_idx.shape[0] < valid_codes.shape[0]:
                        resolved = self._resolve_backend(backend, n_queries=int(first_idx.shape[0]))
                        uniq_scores = self._predict_core(
                            valid_codes[first_idx],
                            resolved,
                            out_dtype,
                            batch_size,
                            q_packed=uniq_packed,
                        )
                        valid_scores = uniq_scores[inv_idx]
                    else:
                        resolved = self._resolve_backend(
                            backend, n_queries=int(valid_codes.shape[0])
                        )
                        valid_scores = self._predict_core(
                            valid_codes,
                            resolved,
                            out_dtype,
                            batch_size,
                            q_packed=packed_q,
                        )
                else:
                    packed_q = pack_2bit_multi(valid_codes)
                    row_view = packed_q.view(
                        np.dtype((np.void, packed_q.shape[1] * packed_q.dtype.itemsize))
                    ).ravel()
                    _, first_idx, inv_idx = np.unique(
                        row_view, return_index=True, return_inverse=True
                    )
                    if first_idx.shape[0] < valid_codes.shape[0]:
                        resolved = self._resolve_backend(backend, n_queries=int(first_idx.shape[0]))
                        uniq_scores = self._predict_core(
                            valid_codes[first_idx],
                            resolved,
                            out_dtype,
                            batch_size,
                            q_packed=np.ascontiguousarray(packed_q[first_idx]),
                        )
                        valid_scores = uniq_scores[inv_idx]
                    else:
                        resolved = self._resolve_backend(
                            backend, n_queries=int(valid_codes.shape[0])
                        )
                        valid_scores = self._predict_core(
                            valid_codes,
                            resolved,
                            out_dtype,
                            batch_size,
                            q_packed=packed_q,
                        )
            else:
                resolved = self._resolve_backend(backend, n_queries=int(valid_codes.shape[0]))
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
        codes: np.ndarray | None,
        backend: str,
        dtype: np.dtype,
        batch_size: int | None,
        *,
        q_packed: np.ndarray | None = None,
        apply_transform: bool = True,
    ) -> np.ndarray:
        compute_dtype = (
            np.dtype(np.float64) if (apply_transform and self.target_transform != "none") else dtype
        )
        if backend == "numba":
            sv_packed = self._ensure_packed()
            preds = predict_numba(
                codes,
                self.sv_codes,
                self.dual_coef,
                self.intercept,
                self.gamma,
                self.encoding,
                y_center=self.y_center,
                y_scale=self.y_scale,
                dtype=compute_dtype,
                sv_packed=sv_packed,
                q_packed=q_packed,
                seq_len=self.seq_length,
            )
        elif backend == "cupy":
            sv_packed = self._ensure_packed()
            kwargs: dict[str, Any] = {}
            if batch_size is not None:
                kwargs["batch_size"] = batch_size
            preds = predict_cupy(
                codes,
                self.sv_codes,
                self.dual_coef,
                self.intercept,
                self.gamma,
                self.encoding,
                y_center=self.y_center,
                y_scale=self.y_scale,
                dtype=compute_dtype,
                sv_packed=sv_packed,
                q_packed=q_packed,
                gpu_cache=self._gpu_cache,
                seq_len=self.seq_length,
                **kwargs,
            )
        else:
            raise ValueError(f"Unsupported backend: {backend!r}")

        if apply_transform and self.target_transform == "log1p":
            preds = np.expm1(preds).astype(dtype, copy=False)
        return preds

    def _score_packed_array(
        self,
        packed: np.ndarray,
        valid_mask: np.ndarray,
        resolved: str,
        out_dtype: np.dtype,
        deduplicate: bool | Literal["auto"],
    ) -> np.ndarray:
        """Score a pre-packed ``uint64[M]`` array directly (zero 2D code materialization)."""
        n_total = packed.shape[0]
        if n_total == 0:
            return np.empty((0,), dtype=out_dtype)
        all_valid = bool(np.all(valid_mask))
        valid_packed = packed if all_valid else packed[valid_mask]
        if valid_packed.shape[0] == 0:
            return np.full(n_total, np.nan, dtype=out_dtype)

        if deduplicate == "auto":
            # On GPU sliding-window scans, direct evaluation avoids expensive CPU np.unique sorts
            do_dedup = resolved != "cupy"
        elif isinstance(deduplicate, bool):
            do_dedup = deduplicate
        else:
            raise ValueError(f"deduplicate must be True, False, or 'auto', got {deduplicate!r}.")

        if resolved == "lut":
            valid_scores = self._lut[valid_packed].astype(out_dtype, copy=False)  # type: ignore[index]
        elif do_dedup and valid_packed.shape[0] > 1:
            uniq_packed, first_idx, inv_idx = np.unique(
                valid_packed, return_index=True, return_inverse=True
            )
            if first_idx.shape[0] < valid_packed.shape[0]:
                uniq_scores = self._predict_core(
                    None, resolved, out_dtype, batch_size=None, q_packed=uniq_packed
                )
                valid_scores = uniq_scores[inv_idx]
            else:
                valid_scores = self._predict_core(
                    None, resolved, out_dtype, batch_size=None, q_packed=valid_packed
                )
        else:
            valid_scores = self._predict_core(
                None, resolved, out_dtype, batch_size=None, q_packed=valid_packed
            )

        if all_valid:
            return valid_scores
        out = np.full(n_total, np.nan, dtype=out_dtype)
        out[valid_mask] = valid_scores
        return out

    def iter_scan(
        self,
        sequence: str,
        *,
        stride: int = 1,
        strand: Literal["+", "-", "both"] = "+",
        backend: BackendName = "auto",
        dtype: str | np.dtype | type = np.float32,
        deduplicate: bool | Literal["auto"] = "auto",
        chunk_size: int = 500_000,
    ) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
        """Stream sliding-window scores in bounded-memory chunks of ``chunk_size`` windows.

        Yields ``(strand_label, positions, scores)`` tuples where ``positions`` are 0-based
        forward-strand window start coordinates and windows containing ambiguous bases
        receive ``NaN``. Peak working memory is bounded by ``chunk_size`` regardless of
        chromosome length (for both ``seq_length <= 32`` and ``seq_length > 32``).
        """
        if strand not in ("+", "-", "both"):
            raise ValueError(f"strand must be '+', '-', or 'both', got {strand!r}.")
        if stride <= 0:
            raise ValueError("stride must be a positive integer.")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")

        out_dtype = np.dtype(dtype)
        n = len(sequence)
        if n < self.seq_length:
            self._resolve_backend(backend)
            return

        total_windows = (n - self.seq_length) // stride + 1
        resolved = self._resolve_backend(backend, n_queries=min(total_windows, chunk_size))
        need_fwd = strand in ("+", "both")
        need_rev = strand in ("-", "both")

        for w_start in range(0, total_windows, chunk_size):
            w_end = min(w_start + chunk_size, total_windows)
            seq_start = w_start * stride
            seq_end = (w_end - 1) * stride + self.seq_length
            chunk_seq = sequence[seq_start:seq_end]
            chunk_pos = np.arange(seq_start, seq_end - self.seq_length + 1, stride, dtype=np.int64)

            if self.seq_length <= 32:
                fwd_p, rev_p, valid_m, _ = extract_sliding_windows_packed(
                    chunk_seq,
                    window=self.seq_length,
                    stride=stride,
                    compute_rev=need_rev,
                )
                if need_fwd:
                    sc_f = self._score_packed_array(fwd_p, valid_m, resolved, out_dtype, deduplicate)
                    yield "+", chunk_pos, sc_f
                if need_rev:
                    sc_r = self._score_packed_array(rev_p, valid_m, resolved, out_dtype, deduplicate)
                    yield "-", chunk_pos, sc_r
            else:
                codes, valid_m, _ = extract_sliding_windows(
                    chunk_seq, window=self.seq_length, stride=stride, allow_ambiguous=True
                )
                all_valid = bool(np.all(valid_m))
                valid_codes = codes if all_valid else codes[valid_m]
                eff_dedup = (resolved != "cupy") if deduplicate == "auto" else deduplicate
                if need_fwd:
                    if valid_codes.shape[0] == 0:
                        sc_f = np.full(codes.shape[0], np.nan, dtype=out_dtype)
                    else:
                        valid_sc_f = self.predict(
                            valid_codes,
                            backend=resolved,  # type: ignore[arg-type]
                            dtype=out_dtype,
                            allow_ambiguous=False,
                            deduplicate=eff_dedup,
                        )
                        if all_valid:
                            sc_f = valid_sc_f
                        else:
                            sc_f = np.full(codes.shape[0], np.nan, dtype=out_dtype)
                            sc_f[valid_m] = valid_sc_f
                    yield "+", chunk_pos, sc_f
                if need_rev:
                    if valid_codes.shape[0] == 0:
                        sc_r = np.full(codes.shape[0], np.nan, dtype=out_dtype)
                    else:
                        valid_sc_r = self.predict(
                            reverse_complement_uint8(valid_codes),
                            backend=resolved,  # type: ignore[arg-type]
                            dtype=out_dtype,
                            allow_ambiguous=False,
                            deduplicate=eff_dedup,
                        )
                        if all_valid:
                            sc_r = valid_sc_r
                        else:
                            sc_r = np.full(codes.shape[0], np.nan, dtype=out_dtype)
                            sc_r[valid_m] = valid_sc_r
                    yield "-", chunk_pos, sc_r

    def scan(
        self,
        sequence: str,
        *,
        stride: int = 1,
        strand: Literal["+", "-", "both"] = "+",
        backend: BackendName = "auto",
        dtype: str | np.dtype | type = np.float32,
        deduplicate: bool | Literal["auto"] = "auto",
        chunk_size: int = 500_000,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]] | tuple[np.ndarray, np.ndarray]:
        """Score sliding windows of length ``self.seq_length`` across a DNA sequence.

        Windows containing ambiguous bases (e.g. ``N``) receive ``NaN``.
        When ``strand="both"``, returns ``{"+": (pos, scores), "-": (pos, scores)}``
        where ``"-"`` scores are aligned to the exact same 0-based forward-strand
        window start positions for any ``stride``.

        For whole-chromosome scanning with bounded host RAM, use :meth:`iter_scan`.
        """
        if strand not in ("+", "-", "both"):
            raise ValueError(f"strand must be '+', '-', or 'both', got {strand!r}.")
        if stride <= 0:
            raise ValueError("stride must be a positive integer.")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")

        out_dtype = np.dtype(dtype)
        n = len(sequence)
        if n < self.seq_length:
            self._resolve_backend(backend)
            empty_pos = np.empty((0,), dtype=np.int64)
            empty_sc = np.empty((0,), dtype=out_dtype)
            if strand == "both":
                return {"+": (empty_pos, empty_sc), "-": (empty_pos.copy(), empty_sc.copy())}
            return empty_pos, empty_sc

        total_windows = (n - self.seq_length) // stride + 1
        positions = np.arange(0, n - self.seq_length + 1, stride, dtype=np.int64)
        sc_fwd = np.empty(total_windows, dtype=out_dtype) if strand in ("+", "both") else None
        sc_rev = np.empty(total_windows, dtype=out_dtype) if strand in ("-", "both") else None

        pos_f = 0
        pos_r = 0
        for st, _, chunk_scores in self.iter_scan(
            sequence,
            stride=stride,
            strand=strand,
            backend=backend,
            dtype=out_dtype,
            deduplicate=deduplicate,
            chunk_size=chunk_size,
        ):
            m = chunk_scores.shape[0]
            if st == "+":
                assert sc_fwd is not None
                sc_fwd[pos_f : pos_f + m] = chunk_scores
                pos_f += m
            else:
                assert sc_rev is not None
                sc_rev[pos_r : pos_r + m] = chunk_scores
                pos_r += m

        if strand == "+":
            assert sc_fwd is not None
            return positions, sc_fwd
        if strand == "-":
            assert sc_rev is not None
            return positions, sc_rev
        assert sc_fwd is not None and sc_rev is not None
        return {"+": (positions, sc_fwd), "-": (positions.copy(), sc_rev)}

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
            compute_backend = "cupy" if cupy_available() else "numba"

        lut = np.empty(total, dtype=out_dtype)
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            idx = np.arange(start, end, dtype=np.uint64)
            lut[start:end] = self._predict_core(
                None, compute_backend, out_dtype, batch_size=None, q_packed=idx
            )

        self._lut = lut
        return lut

    def clear_lut(self) -> None:
        """Release the cached exhaustive lookup table from memory."""
        self._lut = None

    def clear_gpu_cache(self) -> None:
        """Release device-resident support vectors cached on GPU(s) for this model."""
        self._gpu_cache.clear()

    def baseline_score(self, *, space: Literal["output", "linear"] = "output") -> float:
        """Return the exact uniform-sequence baseline score used by :meth:`explain`."""
        from harpe_svr.explain import baseline_score

        return baseline_score(self, space=space)

    def ism(
        self,
        sequences: Sequence[str] | np.ndarray,
        *,
        backend: BackendName = "auto",
        space: Literal["output", "linear"] = "output",
        dtype: str | np.dtype | type = np.float64,
        allow_ambiguous: bool = False,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Compute exact single-base In-Silico Mutagenesis deltas ``[N, 4, L]`` in one pass."""
        from harpe_svr.explain import ism

        return ism(
            self,
            sequences,
            backend=backend,
            space=space,
            dtype=dtype,
            allow_ambiguous=allow_ambiguous,
            batch_size=batch_size,
        )

    def explain(
        self,
        sequences: Sequence[str] | np.ndarray,
        *,
        mode: Literal["importance", "hypothetical", "both"] = "importance",
        reference: str | Sequence[str] | Sequence[Sequence[str]] | np.ndarray | None = "uniform",
        reference_mode: Literal["auto", "paired", "broadcast"] = "auto",
        n_shuffles: int = 10,
        random_state: int = 42,
        backend: BackendName = "auto",
        space: Literal["output", "linear"] = "output",
        dtype: str | np.dtype | type = np.float64,
        allow_ambiguous: bool = False,
        batch_size: int | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Compute exact GkmExplain/DeepLIFT base attributions ``[N, 4, L]`` in one pass.

        Parameters
        ----------
        mode : {"importance", "hypothetical", "both"}
            ``"importance"`` returns ``[N, 4, L]`` actual base importances, ``"hypothetical"``
            returns ``[N, 4, L]`` hypothetical scores, and ``"both"`` returns
            ``(importance, hypothetical)`` from a single support-vector pass.
        reference : "uniform" | "dinuc_shuffle" | str | Sequence[str] | ndarray | None
            Baseline to attribute against: ``"uniform"`` (default, exact analytical
            uniform-base expectation), ``"dinuc_shuffle"`` (average over ``n_shuffles``
            exact Altschul–Erickson dinucleotide shuffles per sequence), a single DNA
            reference string broadcast to all queries (e.g., WT vs. mutants), or paired /
            per-query reference sequences.
        reference_mode : {"auto", "paired", "broadcast"}
            Disambiguates flat reference lists / 2D arrays: ``"paired"`` requires 1-to-1
            alignment (``len(ref) == len(sequences)``), ``"broadcast"`` averages all
            references as a shared background panel for every query, and ``"auto"`` pairs
            when lengths match and broadcasts otherwise.
        batch_size : int | None
            Optional batch size override for bounded-memory GPU/host accumulation.
        """
        from harpe_svr.explain import explain

        return explain(
            self,
            sequences,
            mode=mode,
            reference=reference,
            reference_mode=reference_mode,
            n_shuffles=n_shuffles,
            random_state=random_state,
            backend=backend,
            space=space,
            dtype=dtype,
            allow_ambiguous=allow_ambiguous,
            batch_size=batch_size,
        )

    def score_variants(
        self,
        wt_sequences: str | Sequence[str] | np.ndarray,
        alt_sequences: Sequence[str] | np.ndarray,
        *,
        backend: BackendName = "auto",
        dtype: str | np.dtype | type = np.float64,
        allow_ambiguous: bool = False,
        round_digits: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Score WT vs. alternate DNA sequences and return ``{"wt", "alt", "delta"}``."""
        return score_variants(
            self,
            wt_sequences,
            alt_sequences,
            backend=backend,
            dtype=dtype,
            allow_ambiguous=allow_ambiguous,
            round_digits=round_digits,
        )

    def explain_variants(
        self,
        wt_sequences: str | Sequence[str] | np.ndarray,
        alt_sequences: Sequence[str] | np.ndarray,
        *,
        mode: Literal["importance", "hypothetical", "both"] = "importance",
        backend: BackendName = "auto",
        space: Literal["output", "linear"] = "output",
        dtype: str | np.dtype | type = np.float64,
        allow_ambiguous: bool = False,
        batch_size: int | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Decompose ``f(alt) - f(wt)`` across mutated positions via exact DeepLIFT."""
        from harpe_svr.explain import explain_variants

        return explain_variants(
            self,
            wt_sequences,
            alt_sequences,
            mode=mode,
            backend=backend,
            space=space,
            dtype=dtype,
            allow_ambiguous=allow_ambiguous,
            batch_size=batch_size,
        )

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
    promoter_list = list(promoters)
    model_map: dict[str, HarpeSVR]
    if isinstance(models, Mapping):
        model_map = dict(models)
    else:
        model_map = {}
        for m in models:
            if m.name in model_map:
                raise ValueError(
                    f"Duplicate model name {m.name!r} in models sequence; "
                    "pass a mapping {label: model} instead."
                )
            model_map[m.name] = m

    results: dict[str, np.ndarray] = {}
    for label, model in model_map.items():
        if model.tss_start is None or model.tss_end is None:
            raise ValueError(
                f"Model {label!r} does not define tss_start/tss_end coordinates; "
                "extract its window manually and call model.predict()."
            )
        windows = [
            extract_tss_window(seq, model.tss_start, model.tss_end, tss_offset)
            for seq in promoter_list
        ]
        results[label] = model.predict(
            windows,
            backend=backend,
            dtype=dtype,
            allow_ambiguous=allow_ambiguous,
            round_digits=round_digits,
        )
    return results


def score_variants(
    model: HarpeSVR,
    wt_sequences: str | Sequence[str] | np.ndarray,
    alt_sequences: Sequence[str] | np.ndarray,
    *,
    backend: BackendName = "auto",
    dtype: str | np.dtype | type = np.float64,
    allow_ambiguous: bool = False,
    round_digits: int | None = None,
) -> dict[str, np.ndarray]:
    """Score wild-type vs. alternate sequences and return ``{"wt", "alt", "delta"}``.

    ``wt_sequences`` may be a single DNA string (broadcast across all ``alt_sequences``)
    or a paired sequence collection of the same length as ``alt_sequences``.
    """
    out_dtype = np.dtype(dtype)
    alt_scores = model.predict(
        alt_sequences,
        backend=backend,
        dtype=out_dtype,
        allow_ambiguous=allow_ambiguous,
    )
    n_alt = alt_scores.shape[0]

    if isinstance(wt_sequences, str):
        if n_alt == 0:
            empty = np.empty((0,), dtype=out_dtype)
            return {"wt": empty, "alt": empty.copy(), "delta": empty.copy()}
        wt_val = model.predict(
            [wt_sequences],
            backend=backend,
            dtype=out_dtype,
            allow_ambiguous=allow_ambiguous,
        )[0]
        wt_scores = np.full(n_alt, wt_val, dtype=out_dtype)
    else:
        wt_scores = model.predict(
            wt_sequences,
            backend=backend,
            dtype=out_dtype,
            allow_ambiguous=allow_ambiguous,
        )
        if wt_scores.shape[0] != n_alt:
            raise ValueError(
                f"wt_sequences length ({wt_scores.shape[0]}) != alt_sequences length ({n_alt})."
            )

    delta = (alt_scores - wt_scores).astype(out_dtype, copy=False)
    if round_digits is not None:
        wt_scores = np.round(wt_scores, round_digits)
        alt_scores = np.round(alt_scores, round_digits)
        delta = np.round(delta, round_digits)
    return {"wt": wt_scores, "alt": alt_scores, "delta": delta}
