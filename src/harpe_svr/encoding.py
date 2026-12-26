"""Fast DNA sequence encoding, bit-packing, and TSS-relative slicing utilities."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numba import njit as _njit
from numba import prange as _prange

from harpe_svr.registry import EncodingType

# Lookup table mapping ASCII byte -> {0: A, 1: C, 2: G, 3: T, 255: invalid}
_ASCII_TO_INT = np.full(256, 255, dtype=np.uint8)
_ASCII_TO_INT[ord("A")] = 0
_ASCII_TO_INT[ord("a")] = 0
_ASCII_TO_INT[ord("C")] = 1
_ASCII_TO_INT[ord("c")] = 1
_ASCII_TO_INT[ord("G")] = 2
_ASCII_TO_INT[ord("g")] = 2
_ASCII_TO_INT[ord("T")] = 3
_ASCII_TO_INT[ord("t")] = 3

_INT_TO_CHAR = np.array(list("ACGT"), dtype="U1")
_RC_TABLE = str.maketrans(
    "ACGTRYKMSWBDHVNacgtrykmswbdhvn",
    "TGCAYRMKSWVHDBNtgcayrmkswvhdbn",
)

# Even-bit mask (bits 0, 2, 4, ..., 62) for 2-bit-packed uint64 sequences
MASK_EVEN_U64 = np.uint64(0x5555555555555555)


@_njit(cache=True)
def _pack_2bit_numba(codes: np.ndarray) -> np.ndarray:
    n, length = codes.shape
    out = np.empty(n, dtype=np.uint64)
    three = np.uint64(3)
    for i in range(n):
        acc = np.uint64(0)
        for p in range(length):
            acc |= (np.uint64(codes[i, p]) & three) << np.uint64(2 * p)
        out[i] = acc
    return out


@_njit(cache=True)
def _pack_2bit_multi_numba(codes: np.ndarray) -> np.ndarray:
    n, length = codes.shape
    n_words = (length + 31) // 32
    out = np.zeros((n, n_words), dtype=np.uint64)
    three = np.uint64(3)
    for i in range(n):
        for w in range(n_words):
            p0 = w * 32
            p1 = min(p0 + 32, length)
            acc = np.uint64(0)
            for p in range(p0, p1):
                acc |= (np.uint64(codes[i, p]) & three) << np.uint64(2 * (p - p0))
            out[i, w] = acc
    return out


@_njit(cache=True)
def _rolling_pack_2bit_numba(
    mapped: np.ndarray, window: int, stride: int, compute_rev: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = mapped.shape[0]
    n_win = (n - window) // stride + 1
    fwd_out = np.empty(n_win, dtype=np.uint64)
    rev_out = np.empty(n_win if compute_rev else 0, dtype=np.uint64)
    valid_out = np.empty(n_win, dtype=np.bool_)

    mask = (
        np.uint64(0xFFFFFFFFFFFFFFFF)
        if window == 32
        else (np.uint64(1) << np.uint64(2 * window)) - np.uint64(1)
    )
    shift_top = np.uint64(2 * (window - 1))
    two = np.uint64(2)
    three = np.uint64(3)

    fwd = np.uint64(0)
    rev = np.uint64(0)
    bad = 0
    for p in range(window):
        v = mapped[p]
        if v >= 4:
            bad += 1
            b = np.uint64(0)
        else:
            b = np.uint64(v)
        fwd |= b << np.uint64(2 * p)
        if compute_rev:
            rev = ((rev << two) | (three - b)) & mask

    fwd_out[0] = fwd
    if compute_rev:
        rev_out[0] = rev
    valid_out[0] = bad == 0

    out_idx = 1
    next_emit = stride
    for start in range(1, n - window + 1):
        old_v = mapped[start - 1]
        if old_v >= 4:
            bad -= 1
        new_v = mapped[start + window - 1]
        if new_v >= 4:
            bad += 1
            b = np.uint64(0)
        else:
            b = np.uint64(new_v)
        fwd = (fwd >> two) | (b << shift_top)
        if compute_rev:
            rev = ((rev << two) | (three - b)) & mask
        if start == next_emit:
            fwd_out[out_idx] = fwd
            if compute_rev:
                rev_out[out_idx] = rev
            valid_out[out_idx] = bad == 0
            out_idx += 1
            next_emit += stride

    return fwd_out, rev_out, valid_out


def reverse_complement(seq: str) -> str:
    """Return the reverse complement of a DNA sequence."""
    return seq.translate(_RC_TABLE)[::-1]


def tss_slice_bounds(tss_start: int, tss_end: int, tss_offset: int) -> tuple[int, int]:
    """Convert 1-based biological TSS coordinates (no position 0) to a 0-based Python slice.

    Parameters
    ----------
    tss_start, tss_end : int
        Inclusive 1-based positions relative to the +1 TSS (e.g. ``(-32, -21)``,
        ``(-4, 6)``, ``(-5, 9)``, ``(17, 35)``). Position 0 is invalid.
    tss_offset : int
        0-based index of the ``+1`` transcription start site nucleotide in a promoter string.

    Returns
    -------
    tuple[int, int]
        ``(start, stop)`` suitable for ``seq[start:stop]``.
    """
    if tss_start == 0 or tss_end == 0:
        raise ValueError("Biological TSS coordinates have no position 0.")
    if tss_start > tss_end:
        raise ValueError(f"tss_start ({tss_start}) must be <= tss_end ({tss_end}).")

    start = tss_offset + (tss_start - 1 if tss_start > 0 else tss_start)
    stop = tss_offset + (tss_end if tss_end > 0 else tss_end + 1)
    return start, stop


def extract_tss_window(seq: str, tss_start: int, tss_end: int, tss_offset: int) -> str:
    """Extract an inclusive 1-based TSS-relative window from a promoter sequence."""
    start, stop = tss_slice_bounds(tss_start, tss_end, tss_offset)
    if start < 0 or stop > len(seq):
        raise ValueError(
            f"Requested window [{tss_start}, {tss_end}] -> slice [{start}:{stop}] "
            f"is out of bounds for sequence of length {len(seq)} (tss_offset={tss_offset})."
        )
    return seq[start:stop]


def reverse_complement_uint8(codes: np.ndarray) -> np.ndarray:
    """Return the reverse complement of a ``uint8[N, L]`` nucleotide-code array.

    Valid bases ``A=0, C=1, G=2, T=3`` map via ``3 - code``; ambiguous codes
    (``>= 4``, e.g. ``255``) are preserved as ``255``.
    """
    rev = codes[:, ::-1]
    rc = np.where(rev < 4, np.uint8(3) - rev, np.uint8(255))
    return np.ascontiguousarray(rc, dtype=np.uint8)


def encode_uint8(
    sequences: Sequence[str] | np.ndarray,
    expected_length: int | None = None,
    allow_ambiguous: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode fixed-length DNA strings into a ``uint8`` array of shape ``(N, L)``.

    Values are ``A=0, C=1, G=2, T=3``, and ``255`` for ambiguous characters when
    ``allow_ambiguous=True``.

    Returns
    -------
    codes : np.ndarray
        ``uint8`` array of shape ``(N, L)``.
    valid_mask : np.ndarray
        ``bool`` array of shape ``(N,)`` indicating rows containing only ``A/C/G/T``.
    """
    if isinstance(sequences, (str, bytes)):
        raise TypeError(
            "Expected a sequence of DNA strings (e.g. ['ACGT']), got a single str/bytes."
        )

    if isinstance(sequences, np.ndarray):
        if sequences.dtype == np.uint8 and sequences.ndim == 2:
            codes = np.ascontiguousarray(sequences)
            if expected_length is not None and codes.shape[1] != expected_length:
                raise ValueError(
                    f"Expected sequence length {expected_length}, got {codes.shape[1]}."
                )
            valid_mask = np.all(codes < 4, axis=1)
            if not allow_ambiguous and not np.all(valid_mask):
                bad_idx = int(np.argmax(~valid_mask))
                raise ValueError(f"Invalid nucleotide code at sequence index {bad_idx}.")
            return codes, valid_mask
        if sequences.dtype.kind == "S" and sequences.ndim == 1:
            n = sequences.shape[0]
            length = expected_length if expected_length is not None else sequences.dtype.itemsize
            if n == 0:
                return np.empty((0, length), dtype=np.uint8), np.empty((0,), dtype=bool)
            if sequences.dtype.itemsize != length:
                seq_list = [s.decode("latin-1") for s in sequences]
            else:
                raw_arr = np.ascontiguousarray(sequences).view(np.uint8).reshape(n, length)
                # Ensure no NUL-padded shorter strings slipped in
                if not np.any(raw_arr == 0):
                    codes = _ASCII_TO_INT[raw_arr]
                    valid_mask = np.all(codes < 4, axis=1)
                    if not allow_ambiguous and not np.all(valid_mask):
                        bad_idx = int(np.argmax(~valid_mask))
                        raise ValueError(
                            f"Sequence at index {bad_idx} contains non-ACGT characters."
                        )
                    return np.ascontiguousarray(codes), valid_mask
                seq_list = [s.decode("latin-1") for s in sequences]
        else:
            seq_list = list(sequences)
    else:
        seq_list = list(sequences)

    n = len(seq_list)
    if n == 0:
        length = expected_length or 0
        return np.empty((0, length), dtype=np.uint8), np.empty((0,), dtype=bool)

    length = expected_length if expected_length is not None else len(seq_list[0])
    # Fast C-level join + encode when all strings have uniform length
    if all(len(s) == length for s in seq_list):
        joined = "".join(seq_list)
        try:
            raw_bytes = joined.encode("ascii")
        except UnicodeEncodeError:
            raw_bytes = joined.encode("latin-1", errors="replace")
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n, length)
    else:
        for idx, seq in enumerate(seq_list):
            if len(seq) != length:
                raise ValueError(
                    f"Sequence at index {idx} has length {len(seq)}, expected {length}."
                )
        raise AssertionError("Unreachable")  # pragma: no cover

    codes = _ASCII_TO_INT[arr]
    valid_mask = np.all(codes < 4, axis=1)

    if not allow_ambiguous and not np.all(valid_mask):
        bad_idx = int(np.argmax(~valid_mask))
        raise ValueError(
            f"Sequence at index {bad_idx} ({seq_list[bad_idx]!r}) contains non-ACGT characters."
        )
    return np.ascontiguousarray(codes), valid_mask


def decode_uint8(codes: np.ndarray) -> list[str]:
    """Decode a ``uint8`` array of shape ``(N, L)`` back into DNA strings."""
    chars = _INT_TO_CHAR[codes]
    return ["".join(row) for row in chars]


def pack_2bit(codes: np.ndarray) -> np.ndarray:
    """Bit-pack a ``uint8`` array of shape ``(N, L)`` (L <= 32) into ``uint64[N]``.

    Position ``p`` occupies bits ``2*p`` and ``2*p + 1`` (A=00, C=01, G=10, T=11).
    """
    if codes.ndim != 2:
        raise ValueError(f"Expected 2D uint8 array, got shape {codes.shape}.")
    n, length = codes.shape
    if length > 32:
        raise ValueError(f"2-bit uint64 packing supports L <= 32, got L={length}.")
    if n == 0:
        return np.empty((0,), dtype=np.uint64)
    return _pack_2bit_numba(np.ascontiguousarray(codes, dtype=np.uint8))


def pack_nonzero_mask(packed: np.ndarray, encoding: EncodingType) -> np.ndarray:
    """Precompute the per-position non-A even-bit mask for ``r_treatment`` distances.

    Bit ``2*p`` is 1 iff base at position ``p`` is in ``{C, G, T}``.
    For ``r_treatment``, bit 0 (position 0) is forced to 1 because position 0 has
    all 4 dummy columns (``V1A, V1C, V1G, V1T``), so any mismatch at position 0
    contributes squared Euclidean distance 2.
    """
    nz = (packed | (packed >> np.uint64(1))) & MASK_EVEN_U64
    if encoding == "r_treatment":
        nz |= np.uint64(1)
    return nz


def pack_2bit_multi(codes: np.ndarray) -> np.ndarray:
    """Bit-pack a ``uint8`` array of shape ``(N, L)`` (any ``L``) into ``uint64[N, ceil(L/32)]``.

    Word ``w`` stores positions ``32*w .. min(32*(w+1), L) - 1`` at 2 bits per base
    (``A=00, C=01, G=10, T=11``); unused high bit pairs in the final word are zero.
    """
    if codes.ndim != 2:
        raise ValueError(f"Expected 2D uint8 array, got shape {codes.shape}.")
    n, length = codes.shape
    n_words = (length + 31) // 32
    if n == 0:
        return np.empty((0, n_words), dtype=np.uint64)
    return _pack_2bit_multi_numba(np.ascontiguousarray(codes, dtype=np.uint8))


def pack_nonzero_mask_multi(packed: np.ndarray, encoding: EncodingType) -> np.ndarray:
    """Precompute per-word non-A even-bit mask ``uint64[N, W]`` for multi-word sequences.

    Under ``r_treatment``, only word 0, bit 0 (position 0) is forced to 1; unused tail
    bits in the final word remain 0.
    """
    nz = (packed | (packed >> np.uint64(1))) & MASK_EVEN_U64
    if encoding == "r_treatment" and nz.shape[0] > 0 and nz.shape[1] > 0:
        nz[:, 0] |= np.uint64(1)
    return nz


@_njit(parallel=True, cache=True)
def _encode_onehot_numba(codes: np.ndarray, out: np.ndarray) -> None:
    n, length = codes.shape
    for i in _prange(n):
        for p in range(length):
            out[i, 4 * p + codes[i, p]] = 1.0


@_njit(parallel=True, cache=True)
def _encode_rtreatment_numba(codes: np.ndarray, out: np.ndarray) -> None:
    n, length = codes.shape
    for i in _prange(n):
        out[i, codes[i, 0]] = 1.0
        for p in range(1, length):
            b = codes[i, p]
            if b > 0:
                out[i, 4 + 3 * (p - 1) + (b - 1)] = 1.0


def encode_features(
    codes: np.ndarray,
    encoding: EncodingType = "onehot",
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Encode ``uint8[N, L]`` sequences into a dense 0/1 feature matrix.

    - ``"onehot"``: ``(N, 4 * L)`` with columns ``[0_A, 0_C, 0_G, 0_T, 1_A, ...]``
      (matching ``GSE314877_SVRpredict.py``).
    - ``"r_treatment"``: ``(N, 3 * L + 1)`` with ``V1A, V1C, V1G, V1T`` at position 0
      and ``VpC, VpG, VpT`` (reference level ``A``) for positions ``p = 1 .. L-1``
      (matching R's ``e1071::svm`` formula ``model.matrix`` in ``GSE139635`` / ``GSE225570``).
    """
    codes_u8 = np.ascontiguousarray(codes, dtype=np.uint8)
    n, length = codes_u8.shape
    out_dtype = np.dtype(dtype)
    if encoding == "onehot":
        out = np.zeros((n, 4 * length), dtype=out_dtype)
        if n > 0 and length > 0:
            _encode_onehot_numba(codes_u8, out)
        return out
    if encoding == "r_treatment":
        out = np.zeros((n, 3 * length + 1), dtype=out_dtype)
        if n > 0 and length > 0:
            _encode_rtreatment_numba(codes_u8, out)
        return out
    raise ValueError(f"Unsupported encoding: {encoding!r}")


def decode_sv_matrix(sv_matrix: np.ndarray, encoding: EncodingType) -> np.ndarray:
    """Decode a 0/1 support-vector matrix back into exact ``uint8[n_sv, L]`` nucleotide codes."""
    sv = np.asarray(sv_matrix)
    if sv.ndim != 2:
        raise ValueError(f"Expected 2D support vector matrix, got shape {sv.shape}.")
    n_sv, n_feat = sv.shape

    if encoding == "onehot":
        if n_feat % 4 != 0:
            raise ValueError(f"One-hot feature dimension {n_feat} is not divisible by 4.")
        length = n_feat // 4
        reshaped = sv.reshape(n_sv, length, 4)
        # Verify binary 1-hot structure
        if not np.all((reshaped == 0) | (reshaped == 1)):
            raise ValueError("One-hot support vector matrix contains non-binary values.")
        if not np.all(reshaped.sum(axis=2) == 1):
            raise ValueError("One-hot support vector matrix does not have exactly one 1 per position.")
        return np.argmax(reshaped, axis=2).astype(np.uint8)

    if encoding == "r_treatment":
        if (n_feat - 1) % 3 != 0 or n_feat < 4:
            raise ValueError(f"r_treatment feature dimension {n_feat} must satisfy (d - 1) % 3 == 0.")
        length = (n_feat - 1) // 3
        if not np.all((sv == 0) | (sv == 1)):
            raise ValueError("r_treatment support vector matrix contains non-binary values.")
        codes = np.zeros((n_sv, length), dtype=np.uint8)
        # Position 0: 4 columns (A, C, G, T)
        pos0 = sv[:, :4]
        if not np.all(pos0.sum(axis=1) == 1):
            raise ValueError("Position 0 in r_treatment SV matrix must be strictly one-hot.")
        codes[:, 0] = np.argmax(pos0, axis=1).astype(np.uint8)
        # Positions 1..L-1: 3 columns (C, G, T), all-zero -> A (0)
        rest = sv[:, 4:].reshape(n_sv, length - 1, 3)
        sums = rest.sum(axis=2)
        if not np.all((sums == 0) | (sums == 1)):
            raise ValueError("Positions 1..L-1 in r_treatment SV matrix must have sum 0 or 1.")
        # Where sum == 1, argmax gives 0->C(1), 1->G(2), 2->T(3); where sum == 0 -> A(0)
        codes[:, 1:] = np.where(sums == 1, np.argmax(rest, axis=2) + 1, 0).astype(np.uint8)
        return codes

    raise ValueError(f"Unsupported encoding: {encoding!r}")


def build_exp_lut(gamma: float, seq_length: int, dtype: np.dtype | type = np.float64) -> np.ndarray:
    """Build the exact ``exp(-gamma * d2)`` lookup table for integer squared distances ``0..2*L``."""
    d2 = np.arange(2 * seq_length + 1, dtype=np.float64)
    return np.exp(-gamma * d2).astype(dtype)


def build_pos_dist_table(seq_length: int, encoding: EncodingType) -> np.ndarray:
    """Build exact ``uint8[L, 4, 4]`` per-position squared Euclidean distance table."""
    table = np.zeros((seq_length, 4, 4), dtype=np.uint8)
    for p in range(seq_length):
        for a in range(4):
            for b in range(4):
                if a == b:
                    table[p, a, b] = 0
                elif encoding == "onehot" or p == 0:
                    table[p, a, b] = 2
                else:
                    # r_treatment for p >= 1: A (0) is all-zeros, C/G/T have single 1
                    table[p, a, b] = 1 if (a == 0 or b == 0) else 2
    return table


def extract_sliding_windows_packed(
    seq: str,
    window: int,
    stride: int = 1,
    compute_rev: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract strided 2-bit packed ``uint64`` windows directly via an O(N) rolling shift register.

    Avoids materializing a 2D ``uint8[M, window]`` array (saving ``window``× RAM on
    chromosome-scale scans) and simultaneously produces aligned reverse-complement
    packed windows when ``compute_rev=True``.

    Returns ``(fwd_packed, rev_packed, valid_mask, positions)``.
    """
    n = len(seq)
    if window <= 0 or stride <= 0:
        raise ValueError("window and stride must be positive integers.")
    if window > 32:
        raise ValueError(f"2-bit packed sliding windows support window <= 32, got {window}.")
    if n < window:
        return (
            np.empty((0,), dtype=np.uint64),
            np.empty((0,), dtype=np.uint64),
            np.empty((0,), dtype=bool),
            np.empty((0,), dtype=np.int64),
        )
    try:
        raw_bytes = seq.encode("ascii")
    except UnicodeEncodeError:
        raw_bytes = seq.encode("latin-1", errors="replace")
    mapped = _ASCII_TO_INT[np.frombuffer(raw_bytes, dtype=np.uint8)]
    positions = np.arange(0, n - window + 1, stride, dtype=np.int64)
    fwd, rev, valid = _rolling_pack_2bit_numba(mapped, window, stride, compute_rev)
    return fwd, rev, valid, positions


def extract_sliding_windows(
    seq: str,
    window: int,
    stride: int = 1,
    allow_ambiguous: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract strided windows of length ``window`` from a single DNA sequence.

    Returns
    -------
    codes : np.ndarray
        ``uint8[M, window]`` array of windows (zero-copy strided view copied to contiguous).
    valid_mask : np.ndarray
        ``bool[M]`` indicating windows with only A/C/G/T.
    positions : np.ndarray
        ``int64[M]`` 0-based start positions in ``seq``.
    """
    n = len(seq)
    if window <= 0 or stride <= 0:
        raise ValueError("window and stride must be positive integers.")
    if n < window:
        return (
            np.empty((0, window), dtype=np.uint8),
            np.empty((0,), dtype=bool),
            np.empty((0,), dtype=np.int64),
        )
    try:
        raw_bytes = seq.encode("ascii")
    except UnicodeEncodeError:
        raw_bytes = seq.encode("latin-1", errors="replace")
    raw = np.frombuffer(raw_bytes, dtype=np.uint8)
    mapped = _ASCII_TO_INT[raw]
    # Strided sliding window view
    all_windows = np.lib.stride_tricks.sliding_window_view(mapped, window)[::stride]
    codes = np.ascontiguousarray(all_windows)
    positions = np.arange(0, n - window + 1, stride, dtype=np.int64)
    valid_mask = np.all(codes < 4, axis=1)
    if not allow_ambiguous and not np.all(valid_mask):
        bad_pos = int(positions[int(np.argmax(~valid_mask))])
        raise ValueError(f"Ambiguous nucleotide found in window starting at {bad_pos}.")
    return codes, valid_mask, positions
