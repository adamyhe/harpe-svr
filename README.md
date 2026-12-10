# harpe-svr

Unified, accelerated Python package and CLI for the **HARPE-derived core promoter Support Vector Regression (SVR)** models developed by **Jim Kadonaga's lab** at UC San Diego.

`harpe-svr` replaces the split R (`e1071` / `SVRpredict.R`) + Python (`scikit-learn==1.3.0` / `SVRpredict.py`) workflow with a single pure-Python package featuring:

- **All 11 official Kadonaga lab models** auto-downloaded from NCBI GEO and converted on first use into compact portable `.npz` files (no R runtime or pinned `scikit-learn==1.3.0` needed at inference time).
- **Exact bit-packed `uint64` `POPCNT` + `exp` lookup-table kernels** in parallel **Numba (CPU)** and tiled shared-memory **CuPy (GPU)**—matching `e1071::predict` and `sklearn.svm.SVR.predict` to `< 1e-12` (`float64`) while running **50×–5,000× faster** than single-threaded LIBSVM.
- **Exhaustive $O(1)$ exact lookup tables** (`model.build_lut()`) for short motifs like `Inr10` ($4^{10} = 1\text{M}$ entries = 4 MB) and `TATA` ($4^{12} = 16.8\text{M}$ entries = 64 MB).
- **Unified training API** supporting exact `sklearn` (CPU), exact `cuml` (RAPIDS GPU), and fast `nystrom` RBF Kernel Ridge (NumPy/CuPy)—all exporting directly to the same `HarpeSVR` inference format.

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
# Base install (NumPy + parallel Numba CPU + GEO fetcher + sklearn training)
pip install -e .

# With CUDA GPU inference & GPU Nyström training (CuPy)
pip install -e ".[gpu]"

# Development & test tools
pip install -e ".[dev]"
```

For exact GPU $\epsilon$-SVR training (`backend="cuml"`), install [RAPIDS cuML](https://docs.rapids.ai/install) in a Linux/WSL2 CUDA environment.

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

### Training new HARPE SVR models

```python
from harpe_svr import train_svr, grid_search_svr

# Exact epsilon-SVR on GPU (backend="cuml") or CPU (backend="sklearn")
res = train_svr(
    sequences,
    activities,
    backend="sklearn",   # or "cuml" (exact GPU) or "nystrom" (fast GPU/CPU KRR)
    encoding="onehot",
    C=10.0,
    gamma=0.1,
    epsilon=0.5,
    val_fraction=0.1,
)
print(f"Val R^2 = {res.val_r2:.4f}, r = {res.val_pearson:.4f}")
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

# Train a new model from a TSV with `sequence` and `score` columns
harpe-svr train -i harpe_data.tsv -o custom.npz --backend nystrom --n-landmarks 8192

# Benchmark NumPy / Numba / CuPy throughput on your hardware
harpe-svr benchmark -m human_dpr_svrb -n 10000
```

---

## References

If you use the official Kadonaga lab models, please cite the original publications:

1. Vo ngoc, L., Huang, C. Y., Cassidy, C. J., Medrano, C., & Kadonaga, J. T. (2020). Identification of the human DPR core promoter element using machine learning. *Nature*, 585(7825), 459–463. doi:[10.1038/s41586-020-2689-7](https://doi.org/10.1038/s41586-020-2689-7) (GEO: `GSE139635`)
2. Vo ngoc, L., Rhyne, T. E., & Kadonaga, J. T. (2023). Analysis of the *Drosophila* and human DPR elements reveals a distinct human variant whose specificity can be enhanced by machine learning. *Genes & Development*, 37, 438–449. doi:[10.1101/gad.350572.123](https://doi.org/10.1101/gad.350572.123) (GEO: `GSE225570`)
3. Rhyne-Carrigg, T. E., Vo ngoc, L., Medrano, C., Gillespie, K. E., & Kadonaga, J. T. (2026). Machine learning analysis of the human initiator region reveals key features of different types of core promoters. *Genes & Development*, 40. doi:[10.1101/gad.353623.125](https://doi.org/10.1101/gad.353623.125) (GEO: `GSE314877`)
