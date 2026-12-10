# harpe-svr

Unified, accelerated Python package and CLI for the **HARPE-derived core promoter Support Vector Regression (SVR)** models developed by **Jim Kadonaga's lab** at UC San Diego.

`harpe-svr` replaces the split R (`e1071` / `SVRpredict.R`) + Python (`scikit-learn==1.3.0` / `SVRpredict.py`) workflow with a single pure-Python package featuring:

- **All 11 official Kadonaga lab models** auto-downloaded from NCBI GEO (with SHA-256 verification) and converted in **pure Python** (including R RDS v2/v3 XDR streams) on first use into compact portable `.npz` files—no R runtime or pinned `scikit-learn==1.3.0` needed.
- **Exact hardware `POPCNT` + `exp` lookup-table kernels** in register-blocked parallel **Numba (CPU)** and shared-memory **CuPy (GPU, `float64` & double-float `float32`)**—matching `e1071::predict` and `sklearn.svm.SVR.predict` to `< 1e-10` while scaling to **105k–2.7M seqs/s on CPU** and **2.3M–50M seqs/s on GPU**.
- **Exhaustive $O(1)$ exact lookup tables** (`model.build_lut()`) for short motifs like `Inr10` ($4^{10} = 1\text{M}$ entries = 4 MB, built in 35 ms on GPU / 0.38 s on CPU) and `TATA` ($4^{12} = 16.8\text{M}$ entries = 64 MB).
- **Chromosome-scale rolling 2-bit scanning** (`model.scan()`) with chunked bounded-memory execution and exact forward/reverse-strand alignment for any stride.
- **Exact sequence attribution (`explain()` & `ism()`)**: Single-pass exact *in silico* mutagenesis and exact GkmExplain/DeepLIFT-style per-nucleotide attributions (`mode="importance"` and `"hypothetical"`, with `reference="uniform" | "dinuc_shuffle" | <WT seq>`) across Numba CPU and CuPy GPU—satisfying exact completeness for both `onehot` and `r_treatment` models.
- **Unified training API** supporting exact `sklearn` (CPU), exact `cuml` (RAPIDS GPU), and fast bit-packed `nystrom` RBF Kernel Ridge (Numba CPU / CuPy GPU), with optional `target_transform="log1p"` for heavy-tailed HARPE activities—all exporting directly to the same `HarpeSVR` inference format.

---

## Official Models Included

| Model Name | Aliases | Element | Species | Window (rel. +1 TSS) | Length | GEO | Paper |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| `human_dpr_svrb` | `SVRb`, `SVRh`, `dpr` | DPR | *H. sapiens* | `+17..+35` | 19 | `GSE139635` | Vo ngoc et al., *Nature* (2020) |
| `human_dpr_svrc` | `SVRc` | DPR (HeLa) | *H. sapiens* | `+17..+35` | 19 | `GSE139635` | Vo ngoc et al., *Nature* (2020) |
| `human_tata` | `SVRtata`, `tata` | TATA box | *H. sapiens* | `−32..−21` | 12 | `GSE139635` | Vo ngoc et al., *Nature* (2020) |
| `drosophila_dpr` | `SVRd`, `dm_dpr` | DPR | *D. melanogaster* | `+17..+35` | 19 | `GSE225570` | Vo ngoc et al., *Genes & Dev.* (2023) |
| `human_inr10_dpr_svrb` | `Inr10-DPR_SVRb`, `inr10_dpr` | Inr10 | *H. sapiens* | `−4..+6` | 10 | `GSE314877` | Rhyne-Carrigg et al., *Genes & Dev.* (2026) |
| `human_inr10_tata_svrb` | `Inr10-TATA_SVRb`, `inr10_tata` | Inr10 | *H. sapiens* | `−4..+6` | 10 | `GSE314877` | Rhyne-Carrigg et al., *Genes & Dev.* (2026) |
| `human_inr14_dpr_svrb` | `Inr14-DPR_SVRb` | Inr14 (Inr+TCT) | *H. sapiens* | `−5..+9` | 14 | `GSE314877` | Rhyne-Carrigg et al., *Genes & Dev.* (2026) |
| `human_inr14_dpr_svrc` | `Inr14-DPR_SVRc`, `inr14_dpr` | Inr14 (HeLa) | *H. sapiens* | `−5..+9` | 14 | `GSE314877` | Rhyne-Carrigg et al., *Genes & Dev.* (2026) |
| `human_inr14_tata_svrb` | `Inr14-TATA_SVRb` | Inr14 (Inr+TCT) | *H. sapiens* | `−5..+9` | 14 | `GSE314877` | Rhyne-Carrigg et al., *Genes & Dev.* (2026) |
| `human_inr14_tata_svrc` | `Inr14-TATA_SVRc`, `inr14_tata` | Inr14 (HeLa) | *H. sapiens* | `−5..+9` | 14 | `GSE314877` | Rhyne-Carrigg et al., *Genes & Dev.* (2026) |
| `human_inr14_only_svrb` | `Inr14-only_SVRb`, `inr14_only` | Inr14 | *H. sapiens* | `−5..+9` | 14 | `GSE314877` | Rhyne-Carrigg et al., *Genes & Dev.* (2026) |

---

## Installation

```bash
# Base install (parallel Numba CPU + GEO fetcher + sklearn/Nyström training)
pip install -e .

# With CUDA GPU inference & GPU Nyström training (CuPy)
pip install -e ".[gpu]"

# With exact GPU epsilon-SVR training (RAPIDS cuML, Linux/WSL2 CUDA 12)
pip install -e ".[cuml]"          # or ".[all-gpu]" for both CuPy + cuML

# Development & test tools
pip install -e ".[dev]"
```

---

## Python API

### Scoring fixed-length elements

```python
import harpe_svr

# Auto-downloads from GEO and converts to compact .npz on first use
dpr = harpe_svr.load_model("human_dpr_svrb")
scores = dpr.predict([
    "CCCTATCGTGTAAACTATA",
    "TTTTAGTCTATATCTGGTG",
])

# Use CuPy GPU backend or float32 for high-throughput screens
scores_gpu = dpr.predict(large_seq_list, backend="cupy", dtype="float32")
```

### Scoring aligned core promoters across multiple elements at once

```python
models = {
    "tata": harpe_svr.load_model("human_tata"),
    "inr": harpe_svr.load_model("human_inr10_dpr_svrb"),
    "dpr": harpe_svr.load_model("human_dpr_svrb"),
}

# tss_offset is the 0-based index of the +1 TSS in each promoter string (e.g., 50 for [-50..+50])
results = harpe_svr.score_promoters(promoter_seqs, tss_offset=50, models=models)
```

### Exact $O(1)$ lookup tables for `Inr10` / `TATA`

```python
inr10 = harpe_svr.load_model("human_inr10_tata_svrb")
inr10.build_lut()  # 4^10 = 1,048,576 entries (~4 MB); subsequent .predict() is O(1)
scores = inr10.predict(million_10mers)
```

### Sliding-window scanning

```python
positions, scores = dpr.scan(long_dna_sequence, stride=1, strand="+")
both = dpr.scan(long_dna_sequence, stride=1, strand="both")
```

### Per-nucleotide attribution (`explain` and `ism`)

```python
tata = harpe_svr.load_model("human_tata")

# Exact GkmExplain/DeepLIFT importance scores (shape: n_seqs x 4 x L, A/C/G/T)
# Default reference="uniform": sum(attr) == tata.predict(seqs) - tata.baseline_score()
imp = tata.explain(["TTATATAAGGGG"], mode="importance")
hyp = tata.explain(["TTATATAAGGGG"], mode="hypothetical")  # for TF-MoDISco

# Concrete references: dinucleotide shuffles or WT-vs-mutant decomposition
imp_shuf = tata.explain(["TTATATAAGGGG"], reference="dinuc_shuffle", n_shuffles=10)
imp_mut = tata.explain(["TTCACTAAGAGG"], reference="TTATATAAGGGG")  # sums to f(mut) - f(WT)

# Single-pass exact in silico mutagenesis (shape: n_seqs x 4 x L, delta vs reference)
delta = tata.ism(["TTATATAAGGGG"])
```

### Training new HARPE SVR models

```python
from harpe_svr import train_svr, grid_search_svr

# Exact epsilon-SVR on GPU (backend="cuml") or CPU (backend="sklearn"), or fast GPU/CPU Nyström KRR
res = train_svr(
    sequences,
    activities,
    backend="nystrom",       # or "sklearn" (CPU) or "cuml" (exact GPU)
    encoding="onehot",
    target_transform="log1p",  # recommended for heavy-tailed HARPE activities
    n_landmarks=4096,
    gamma=0.1,
    alpha=1.0,
    val_fraction=0.1,
)
print(f"Val R^2 = {res.val_r2:.4f}, r = {res.val_pearson:.4f}, rho = {res.val_spearman:.4f}")
res.model.save("my_promoter_svr.npz")
```

---

## CLI Usage

```bash
# List all official models and available acceleration backends
harpe-svr list

# Pre-download and convert all 11 official GEO models
harpe-svr download --all

# Score a TSV (or headerless sequence file)
harpe-svr score -m human_dpr_svrb -i sequences.tsv -s sequence -o scored.tsv

# Score aligned promoters across TATA + Inr + DPR in one pass
harpe-svr promoters -i promoters.tsv --tss-offset 50 -m human_tata -m human_inr10_dpr_svrb -m human_dpr_svrb -o out.tsv

# Sliding-window scan across a FASTA file
harpe-svr scan -m human_dpr_svrb -i regions.fa --strand both --min-score 0.5 -o hits.tsv

# Per-nucleotide attribution (TSV or [N, 4, L] .npz) and single-pass exact ISM
harpe-svr explain -m human_tata -i sequences.tsv --reference uniform -o attr.npz
harpe-svr ism -m human_tata -i sequences.tsv -o ism_deltas.tsv

# Train a new model from a TSV with `sequence` and `score` columns
harpe-svr train -i harpe_data.tsv -o custom.npz --backend nystrom --target-transform log1p --n-landmarks 8192

# Benchmark Numba / CuPy throughput on your hardware
harpe-svr benchmark -m human_dpr_svrb -n 10000
```

---

## Performance & Paper Reproduction

Measured on an AMD Ryzen 7 9800X3D (16 threads) + NVIDIA RTX 5080 (`n = 200,000` queries):

| Model | SVs | Encoding | NumPy BLAS | Numba (`f64`) | CuPy (`f64`) | CuPy (`f32` df) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `human_dpr_svrb` | 165,635 | `r_treatment` | 1.3k seqs/s | 108k seqs/s | **2.32M seqs/s** | **3.04M seqs/s** |
| `human_inr14_dpr_svrc` | 104,342 | `onehot` | 2.1k seqs/s | 301k seqs/s | **3.80M seqs/s** | **7.14M seqs/s** |
| `human_inr10_tata_svrb` | 10,782 | `onehot` | 28k seqs/s | 2.75M seqs/s | **22.4M seqs/s** | **50.4M seqs/s** |

To verify all 11 official models, check exact match against published GEO promoter BED scores (`4,489/4,489` on `GSE225570`), and reproduce the held-out correlation and retraining benchmarks across all three papers:

```bash
python scripts/reproduce_papers.py --data-dir /tmp/harpe_repro
```

---

## References

If you use the official Kadonaga lab models, please cite the original publications:

1. Vo ngoc, L., Huang, C. Y., Cassidy, C. J., Medrano, C., & Kadonaga, J. T. (2020). Identification of the human DPR core promoter element using machine learning. *Nature*, 585(7825), 459–463. doi:[10.1038/s41586-020-2689-7](https://doi.org/10.1038/s41586-020-2689-7) (GEO: `GSE139635`)
2. Vo ngoc, L., Rhyne, T. E., & Kadonaga, J. T. (2023). Analysis of the *Drosophila* and human DPR elements reveals a distinct human variant whose specificity can be enhanced by machine learning. *Genes & Development*, 37, 438–449. doi:[10.1101/gad.350572.123](https://doi.org/10.1101/gad.350572.123) (GEO: `GSE225570`)
3. Rhyne-Carrigg, T. E., Vo ngoc, L., Medrano, C., Gillespie, K. E., & Kadonaga, J. T. (2026). Machine learning analysis of the human initiator region reveals key features of different types of core promoters. *Genes & Development*, 40. doi:[10.1101/gad.353623.125](https://doi.org/10.1101/gad.353623.125) (GEO: `GSE314877`)
