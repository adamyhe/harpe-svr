# Architecture & Accelerated Backends

This document describes the internal data representation, bit-packed POPCNT kernels, model conversion pipeline, and streaming scanner used by `harpe-svr`.

---

## 1. Unified Model Representation & Encodings

All official R (`e1071`) models, Python (`scikit-learn`) models, and newly trained models (`sklearn`, `cuml`, `nystrom`) are stored in a single portable `.npz` format (`HarpeSVR`):

- `sv_codes`: `uint8[n_sv, L]` with `A=0, C=1, G=2, T=3`.
- `dual_coef`: `float64[n_sv]`.
- `intercept`, `gamma`, `y_center`, `y_scale`, `encoding`, `target_transform`.

Two feature encodings are supported to match the exact training pipelines of the Kadonaga lab papers:

| Encoding | Papers | Feature Dim | Per-Position Squared Distance $d_p(b, a)$ |
| :--- | :--- | :---: | :--- |
| `onehot` | `GSE314877` (2026, Python `sklearn`) | $4L$ | $2 \cdot \mathbb{1}[b \neq a]$ at every position |
| `r_treatment` | `GSE139635` (2020), `GSE225570` (2023, R `e1071`) | $3L + 1$ | Position 0: $2 \cdot \mathbb{1}[b \neq a]$ (4 dummies `V1A..V1T`).<br>Positions $p \ge 1$: $0$ if $b=a$; $1$ if one is `A` (reference level) and the other is in `{C,G,T}`; $2$ if both are distinct non-`A` bases. |

---

## 2. Bit-Packed 2-Bit POPCNT Kernels

Because squared Euclidean distances between encoded DNA sequences are small integers ($0 \dots 2L$), `harpe-svr` replaces dense floating-point dot products with **2-bit bitpacking + hardware `POPCNT` + an exact `exp(-gamma * d^2)` lookup table**:

- **`L <= 32` (single-word `uint64`):** Each DNA sequence is packed into one `uint64` (`pack_2bit`), shrinking a 19 bp DPR support vector from 464 bytes (`float64` `r_treatment`) to **8 bytes** (165k SVs = 1.3 MB, fitting inside CPU/GPU L2 cache).
  - `onehot`: Hamming distance $h = \operatorname{popcnt}(((q \oplus s) \mid ((q \oplus s) \gg 1)) \mathbin{\&} \texttt{0x5555...5555})$.
  - `r_treatment`: Using disjoint even/odd bit packing with non-`A` masks $q_n, s_n$ (bit 0 forced to 1), exact squared distance is computed in **one POPCNT instruction**:
    $$m = ((q \oplus s) \mid ((q \oplus s) \gg 1)) \mathbin{\&} \texttt{0x5555...5555}, \qquad d^2 = \operatorname{popcnt}\big(m \mid ((m \mathbin{\&} q_n \mathbin{\&} s_n) \ll 1)\big)$$
  - `s_n` is derived on the fly in registers from `s`, saving 33% memory bandwidth.
  - On GPU for `L <= 16` `onehot` (`Inr10`, `Inr14`) in `float32` mode, sequences pack into **`uint32`** (`harpe_onehot_df32_u32_q4`, 4 queries/thread).
- **`L > 32` (multi-word `uint64[N, ceil(L/32)]`):** Sequences of arbitrary length pack into $W = \lceil L/32 \rceil$ `uint64` words (`pack_2bit_multi`), with unused high bit pairs in the final word zeroed and only word 0 bit 0 forced to 1 under `r_treatment`. Both Numba CPU and CuPy GPU sum per-word POPCNTs across $w = 0 \dots W-1$ for inference, RBF Gram matrices (`rbf_gram_numba` / `rbf_gram_cupy`), `explain()`, and `ism()`.

### CPU (Numba) Details
- Emits LLVM's native `llvm.ctpop.i64` intrinsic directly (`POPCNT` / `VPOPCNTQ` / `CNT`).
- Register-blocked loops (8 queries/block for `onehot`, 6 queries/block for `r_treatment`) keep support vectors in registers across queries.
- Small batches (`n_q <= 16`, `n_sv >= 4096`) automatically switch to SV-parallel chunking so even single-sequence calls utilize all CPU cores.

### GPU (CuPy) Details & Double-Float FP32
- On high-$C$ HARPE models (`human_tata`, `human_dpr_svrb`), $\sum_i |\alpha_i|$ exceeds $10^7$ while outputs are $O(1)$–$O(20)$, causing standard FP32 accumulation to suffer catastrophic cancellation (`~0.1–1.0` error).
- `dtype="float64"` accumulates in native IEEE `double` (exact to `< 1e-10`).
- `dtype="float32"` uses **double-float `(hi, lo)` FP32 error-free transformations** (`df_fma_acc`, ~48-bit mantissa precision), running at consumer GeForce FP32 throughput while preserving `5.7e-8`–`6.1e-7` accuracy across all 11 official models.
- Device-resident support vectors and dual coefficients are shared across `predict(..., dtype="float64")`, `explain()`, and `ism()` per CUDA device ID (`model._gpu_cache`, releasable via `model.clear_gpu_cache()`), and GPU attribution automatically batches intermediate buffers to a 128 MB VRAM budget (overridable via `batch_size`).

---

## 3. Exhaustive $O(1)$ Lookup Tables & Streaming Scanning

- **`model.build_lut()`:** Precomputes all $4^L$ scores for short elements (`Inr10`: $4^{10} = 1\text{M}$ entries = 4 MB `float32`, built in 35 ms on GPU / 0.38 s on CPU; `TATA`: $4^{12} = 16.8\text{M}$ entries = 64 MB). Subsequent `predict()` calls reduce to a single array index `lut[pack_2bit(codes)]`.
- **`model.iter_scan()` & `model.scan()`:**
  - For `L <= 32`, `_rolling_pack_2bit_numba()` maintains both forward and reverse-complement 2-bit shift registers in $O(N)$ time while tracking ambiguous (`N`) bases with a sliding counter, aligning `-`-strand coordinates exactly to forward-strand `[start, start + L)` intervals for any `stride`.
  - Both `L <= 32` and `L > 32` process chunks of `chunk_size` windows (default `500,000`) with per-chunk deduplication.
  - The CLI (`harpe-svr scan`) streams FASTA records via `_iter_fasta()` and chunks via `model.iter_scan()`, applying vectorized `np.isfinite` / `--min-score` filtering per chunk so peak host RAM and VRAM stay flat even on whole genomes.

---

## 4. Pure-Python Model Conversion & GEO Integrity

- **Pure-Python R RDS v2/v3 XDR parser (`src/harpe_svr/io.py`):** Official R `e1071::svm` models from `GSE139635` and `GSE225570` are parsed directly from raw XDR byte streams (`_extract_r_e1071_via_xdr`), handling double-gzipped archives and converting all 4 official R models bit-identically to `Rscript` with zero R or `rds2py` dependency.
- **Encoding disambiguation:** For sequence lengths where $4L_{\text{oh}} = 3L_{\text{rt}} + 1$ (e.g., 16, 28, 40, 52 features), `from_sklearn_svr()` inspects actual row column-sum structure to disambiguate `onehot` vs `r_treatment` automatically.
- **GEO SHA-256 verification:** All 5 official NCBI GEO archives are verified against pinned SHA-256 hashes in `src/harpe_svr/registry.py` via `pooch`.

---

## 5. Training Architecture (`src/harpe_svr/training.py`)

- **Exact $\epsilon$-SVR:** `backend="sklearn"` (CPU LIBSVM) and `backend="cuml"` (RAPIDS GPU).
- **Nyström RBF Kernel Ridge (`backend="nystrom"`):** Minimizes $\|K_{Nm} w + b\mathbf{1} - y\|_2^2 + \alpha w^\top K_{mm} w$ jointly with an exact unpenalized centered intercept via adaptive-jitter Cholesky (`_solve_spd`).
  - Deduplicated stratified or random landmark selection (`_select_landmarks`).
  - CPU path uses bit-packed `rbf_gram_numba` + in-place Fortran-ordered BLAS `dsyrk` (computing only the lower triangle of $K_{Nm}^\top K_{Nm}$).
  - GPU path uses exact `float64` bit-packed `rbf_gram_cupy` + in-place cuBLAS `dsyrk` lower-triangle accumulation to halve GPU normal-equation flops while preserving positive-definiteness on ill-conditioned short-motif Gram matrices.
  - `grid_search_svr(backend="nystrom")` builds the centered Gram normal equations once per `gamma` and reuses them across all `alpha` values.
- **`target_transform="log1p"`:** Fits in $\log(1 + \max(y, 0))$ space and applies $\operatorname{expm1}$ at inference (`predict`, `build_lut`, `scan`, `explain`, `ism`), substantially improving rank correlation and tail accuracy on heavy-tailed HARPE activity distributions.
