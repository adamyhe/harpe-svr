# Exact Sequence Attribution (`explain` & `ism`)

`harpe-svr` provides exact, single-pass base-level attributions in `src/harpe_svr/explain.py` for both `onehot` and `r_treatment` HARPE-SVR models of any sequence length (accelerated via single-word and multi-word 2-bit POPCNT kernels on Numba CPU and CuPy GPU).

Both `model.explain()` and `model.ism()` return arrays of shape **`[N, 4, L]`** (axis 1 ordered `A=0, C=1, G=2, T=3`), matching `gkmsvm.gkmexplain` and TF-MoDISco conventions.

---

## 1. Exact DeepLIFT / GkmExplain Attribution (`model.explain`)

A HARPE RBF-kernel SVR evaluates:

$$f_{\text{lin}}(x) = b + \sum_{i=1}^{N_{\text{sv}}} \alpha_i \exp\!\big(-\gamma D(x, s_i)\big), \qquad D(x, s_i) = \sum_{p=0}^{L-1} d_p(x_p, s_{i,p})$$

where the squared Euclidean distance decomposes additively across sequence positions.

### Analytical Uniform Baseline (`reference="uniform"`, default)
Rather than using an all-zeros vector (which is closer to support vectors than random DNA under `onehot`, and literally encodes `AAAA...A` under `r_treatment`), the default baseline is the exact uniform expectation across `{A, C, G, T}` at every position:

$$\bar{d}_p(a) = \frac{1}{4}\sum_{b=0}^{3} d_p(b, a), \qquad D_0(s_i) = \sum_{p=0}^{L-1} \bar{d}_p(s_{i,p}), \qquad \Delta d_p(b, a) = d_p(b, a) - \bar{d}_p(a)$$

- For `onehot`, $D_0(s_i) = 1.5L$ is constant.
- For `r_treatment`, $D_0(s_i) = 0.75L + 0.75 + 0.5\,n_{\text{nz}}(s_i)$, where $n_{\text{nz}}(s_i)$ is the number of non-`A` bases at positions $p \ge 1$.

For each support vector $i$, propagating $\Delta D_i = D(x, s_i) - D_0(s_i)$ through $k(D) = e^{-\gamma D}$ via the DeepLIFT rescale rule gives the exact secant multiplier:

$$m_i(x) = \begin{cases} \dfrac{e^{-\gamma D(x, s_i)} - e^{-\gamma D_0(s_i)}}{D(x, s_i) - D_0(s_i)} & D(x, s_i) \neq D_0(s_i) \\ -\gamma e^{-\gamma D_0(s_i)} & D(x, s_i) = D_0(s_i) \end{cases}$$

*(By the Fundamental Theorem of Calculus, for any 1D nonlinearity $g(\sum_p u_p)$, the DeepLIFT secant multiplier is mathematically identical to exact Integrated Gradients in distance space.)*

Because $D(x, s_i)$ and $n_{\text{nz}}(s_i)$ are small integers, $m_i$ is precomputed into a tiny LUT, and the hypothetical contribution matrix factors by the support vector's base $a = s_{i,p}$:

$$H_{b,p}(x) = \sum_{a=0}^{3} \underbrace{\left(\sum_{i:\, s_{i,p}=a} \alpha_i m_i(x)\right)}_{G_{a,p}(x)} \Delta d_p(b, a)$$

This requires only **one pass** over the support vectors (`O(N_sv · L)`) and guarantees:
- **Zero-mean hypotheticals (`mode="hypothetical"`):** $\frac{1}{4}\sum_{b=0}^{3} H_{b,p}(x) = 0$ at every position $p$ (ready for TF-MoDISco).
- **Exact completeness (`mode="importance"`):** $\sum_{b,p} \text{imp}_{b,p}(x) = f(x) - \text{model.baseline\_score()}$.
- **Single-pass dual output (`mode="both"`):** Returns `(importance, hypothetical)` from one support-vector pass (and `harpe-svr explain --mode both -o modisco.npz` writes `importance`, `hypothetical`, `onehot`, `sequences`, and `seq_ids` directly for TF-MoDISco).

### Concrete Reference Sequences (`reference="dinuc_shuffle"` or WT Sequence)
When attributing against one or more concrete reference sequences $r^{(1)}, \dots, r^{(K)}$, $D_0(s_i)$ is replaced by $D(r^{(k)}, s_i)$ via a 2D integer multiplier LUT $m(D_x, D_r)$:

$$H_{b,p}(x \mid r) = \sum_{a=0}^{3} G_{a,p}(x, r)\,\big(d_p(b, a) - d_p(r_p, a)\big)$$

Key properties:
- **Exact completeness:** $\sum_{b,p} \text{imp}_{b,p}(x) = f(x) - \frac{1}{K}\sum_{k=1}^{K} f(r^{(k)})$.
- **WT-vs-mutant decomposition:** Passing a wild-type promoter (`reference=wt_seq` or `model.explain_variants(wt, alt)`) assigns identically `0.0` to all unmutated positions and decomposes $f(\text{mut}) - f(\text{WT})$ across the mutated positions. For any single-base mutant, the attribution at the mutated base equals the **exact ISM delta**. Use `reference_mode="paired"` or `reference_mode="broadcast"` to disambiguate flat reference collections when `len(reference) == len(sequences)`.
- **Dinucleotide shuffles (`reference="dinuc_shuffle"`):** Uses an exact Altschul–Erickson Eulerian-walk dinucleotide shuffle (`harpe_svr.dinuc_shuffle`), preserving exact dinucleotide counts and terminal bases. Note that on very short 10–19 bp motifs (e.g., `TTATATAAGGGG`), dinucleotide shuffles often retain partial motif fragments (`TA`/`AT` runs), so `reference="uniform"` is usually preferred for short HARPE elements while `reference="dinuc_shuffle"` is useful for longer windows (`L >= 50`).

### Output-Space Propagation for `target_transform="log1p"`
When `space="output"` on a `log1p` model, attributions are rescaled through $\operatorname{expm1}$ by the exact factor $\frac{\operatorname{expm1}(f_{\text{lin}}(x)) - \operatorname{expm1}(f_{\text{lin}}(r))}{f_{\text{lin}}(x) - f_{\text{lin}}(r)}$ (per query-reference pair before averaging), preserving exact completeness in raw activity space. Pass `space="linear"` to inspect attributions in `log1p` energy space.

---

## 2. Single-Pass Exact In Silico Mutagenesis (`model.ism`)

Rather than scoring $3L + 1$ mutated sequences separately, `model.ism()` accumulates $M_{a,p}(x) = \sum_{i:\, s_{i,p}=a} \alpha_i e^{-\gamma D(x, s_i)}$ in **one pass** over the support vectors and contracts with the exact precomputed mutation factor table:

$$\Delta f_{b,p}(x) = \sum_{a=0}^{3} M_{a,p}(x)\,\Big(\exp\!\big(-\gamma [d_p(b, a) - d_p(x_p, a)]\big) - 1\Big)$$

For `target_transform="log1p"` with `space="output"`, deltas are mapped exactly via $\operatorname{expm1}(f_{\text{lin}}(x) + \Delta f_{\text{lin}}) - \operatorname{expm1}(f_{\text{lin}}(x))$. Output matches brute-force mutagenesis to `< 1e-10` while running $3L\times$ faster.

---

## 3. Canonical SCP1 Profiles & `gkmsvm.gkmexplain` Comparison

Verified on the official Kadonaga lab models (100-sequence batch on Ryzen 7 9800X3D / RTX 5080):

| Model | Canonical SCP1 Element | Completeness Err | `explain` (Numba / CuPy) | `ism` (Numba / CuPy) | $r(\text{explain}, -\overline{\text{ISM}})$ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `human_tata` | `TTATATAAGGGG` (`-32..-21`) | `5.6e-8` | 20.0 ms / **3.0 ms** | 15.6 ms / **4.7 ms** | `0.9937` |
| `human_inr10_tata_svrb` | `CCTCAGTCGC` (`-4..+6`) | `3.1e-11` | 3.0 ms / **1.7 ms** | 3.1 ms / **1.7 ms** | `0.9952` |
| `human_dpr_svrb` | `TCGAGCCGAGCAGACGTGC` (`+17..+35`) | `7.1e-10` | 19.8 ms / **5.7 ms** | 20.5 ms / **7.9 ms** | `0.9958` |

Compared directly against `gkmsvm.gkmexplain()` (`gkmrbf(11, 7, 3)`, `include_rc=False`, SCP1 flanks, `log1p(y)`) across the top 20 active `human_tata` test promoters:
- **Official `human_tata` vs `gkmExplain`:** mean per-position $r = 0.8913$ (median `0.8959`, cosine `0.9298`), canonical SCP1 TATA pos $r = 0.9040$, `4×12` hypothetical $r = 0.8962$.
- **Matched `harpe-svr` Nyström (`log1p`, `N = 10k`) vs `gkmExplain`:** mean per-position $r = 0.8695$ (median `0.8765`, cosine `0.9264`).
