# harpe-svr

Unified, accelerated Python package and CLI for the **HARPE-derived core promoter Support Vector Regression (SVR)** models developed by **Jim Kadonaga's lab** at UC San Diego.

`harpe-svr` replaces the split R (`e1071`) and Python (`scikit-learn==1.3.0`) prediction scripts with a single pure-Python package:

- **All 11 official Kadonaga lab models** auto-downloaded from NCBI GEO and cached as compact `.npz` files—no R installation required.
- **Fast, exact CPU & GPU inference** via Numba (CPU) and CuPy (CUDA GPU), matching `e1071::predict` and `sklearn.svm.SVR.predict` identically while scaling to millions of sequences per second.
- **Exact $O(1)$ lookup tables** (`model.build_lut()`) for short motifs (`Inr10`, `TATA`), **streaming sliding-window scanning** (`model.scan()`, `model.iter_scan()`), and **genomic workflows** (`score_tss_bed()`, `score_vcf()`, `scan_promoters()`) supporting strand-aware FASTA, TSS BED, VCF SNVs/indels, and multi-element composite promoter discovery.
- **Single-pass sequence attribution & plotting** (`model.explain()`, `model.ism()`, `save_logo()`, `save_ism()`): exact GkmExplain/DeepLIFT base-level importance and hypothetical scores plus exact *in silico* mutagenesis, with zero-dependency vector SVG logos/heatmaps (and optional Matplotlib PNG/PDF).
- **Unified training API** supporting exact `sklearn` (CPU), exact `cuml` (RAPIDS GPU), and fast `nystrom` RBF Kernel Ridge (CPU/GPU) with optional `target_transform="log1p"`.

---

## Official Models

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
# Base install (CPU Numba inference, GEO fetcher, pyfaidx FASTA indexing, sklearn/Nyström training)
pip install harpe-svr

# With CUDA 12 GPU inference, attribution, and GPU Nyström training (CuPy, Linux/Windows)
pip install "harpe-svr[gpu]"

# With exact GPU epsilon-SVR training (RAPIDS cuML, Linux/WSL2 CUDA 12)
pip install "harpe-svr[gpu,cuml]"

# With Matplotlib PNG/PDF plotting (.svg works with zero extra dependencies)
pip install "harpe-svr[plot]"
```

For local development from source (PEP 735 dependency group; requires `pip >= 25.1` or `uv`):

```bash
pip install -e . --group dev
```

---

## Quickstart (Python)

### Scoring elements, aligned promoters, and genomic regions

```python
import harpe_svr

# Auto-downloads from GEO on first use
dpr = harpe_svr.load_model("human_dpr_svrb")
scores = dpr.predict(["CCCTATCGTGTAAACTATA", "TTTTAGTCTATATCTGGTG"])

# Score aligned promoters across multiple TSS-anchored elements (e.g. [-50..+50], tss_offset=50)
models = {
    "tata": harpe_svr.load_model("human_tata"),
    "inr": harpe_svr.load_model("human_inr10_dpr_svrb"),
    "dpr": dpr,
}
results = harpe_svr.score_promoters(promoter_seqs, tss_offset=50, models=models)

# Sliding-window scan across longer DNA (use dpr.iter_scan() for whole-chromosome streaming)
both = dpr.scan(long_dna_sequence, stride=1, strand="both")

# Optional O(1) lookup table for short motifs (Inr10 / TATA)
inr10 = harpe_svr.load_model("human_inr10_tata_svrb")
inr10.build_lut()

# Strand-aware genomic workflows (TSS BED, VCF variants, composite multi-element scanning)
records, tss_scores = harpe_svr.score_tss_bed("tss.bed", "hg38.fa", models)
vcf_hits, vcf_attr = harpe_svr.score_vcf("variants.vcf.gz", "tss.bed", "hg38.fa", models["tata"], explain=True)
comp = harpe_svr.scan_promoters(long_dna_sequence, models, flexibility={"tata": 2}, strand="both")
```

### Per-nucleotide attribution & plotting (`explain`, `ism`, `save_logo`, `save_ism`)

```python
tata = harpe_svr.load_model("human_tata")

# Exact GkmExplain/DeepLIFT scores (shape: [N, 4, L], A/C/G/T)
imp, hyp = tata.explain(["TTATATAAGGGG"], mode="both")  # single pass, TF-MoDISco ready

# Dinucleotide-shuffle, shared background panel, or WT-vs-mutant variant decomposition
imp_shuf = tata.explain(["TTATATAAGGGG"], reference="dinuc_shuffle", n_shuffles=10)
var_scores = tata.score_variants("TTATATAAGGGG", ["TTCACTAAGAGG"])
var_attr = tata.explain_variants("TTATATAAGGGG", ["TTCACTAAGAGG"])

# Single-pass exact in silico mutagenesis (shape: [N, 4, L])
delta = tata.ism(["TTATATAAGGGG"])

# Save zero-dependency vector SVG plots (or .png/.pdf with `pip install harpe-svr[plot]`)
harpe_svr.save_logo(imp[0], "tata_logo.svg", sequence="TTATATAAGGGG", tss_start=tata.tss_start)
harpe_svr.save_ism(delta[0], "TTATATAAGGGG", "tata_ism.svg", tss_start=tata.tss_start)
```

### Training new models

```python
from harpe_svr import train_svr

res = train_svr(
    sequences,
    activities,
    backend="nystrom",         # or "sklearn" (CPU) or "cuml" (exact GPU)
    encoding="onehot",
    target_transform="log1p",  # recommended for heavy-tailed HARPE activities
    n_landmarks=4096,
    gamma=0.1,
    alpha=1.0,
    val_fraction=0.1,
)
res.model.save("my_promoter_svr.npz")
```

---

## Quickstart (CLI)

All sequence commands accept TSV, headerless text, or FASTA files (plain or `.gz`), and support `.gz` TSV outputs (`score` also streams from stdin `-`).

```bash
harpe-svr list
harpe-svr info human_dpr_svrb
harpe-svr download --all

harpe-svr score -m human_dpr_svrb -i sequences.fa.gz -o scored.tsv.gz
harpe-svr promoters -i promoters.tsv --tss-offset 50 -m human_tata -m human_inr10_dpr_svrb -m human_dpr_svrb -o out.tsv
harpe-svr promoters --bed tss.bed --fasta hg38.fa -m human_tata -m human_inr10_dpr_svrb -m human_dpr_svrb -o tss_scores.tsv
harpe-svr scan -m human_dpr_svrb -i regions.fa.gz --strand both --min-score 0.5 --format bed -o hits.bed
harpe-svr scan-promoters -i regions.fa.gz -m human_tata -m human_inr10_dpr_svrb -m human_dpr_svrb --flex human_tata=2 --strand both --top-k 5 -o promoters.tsv
harpe-svr variants -m human_tata -i variants.tsv --explain-out var_attr.npz -o var_scores.tsv
harpe-svr variants -m human_tata --vcf variants.vcf.gz --bed tss.bed --fasta hg38.fa --explain-out vcf_attr.npz -o vcf_scores.tsv
harpe-svr explain -m human_tata -i sequences.fa --mode both --reference uniform -o modisco.npz --plot logo.svg
harpe-svr ism -m human_tata -i sequences.fa -o ism_deltas.tsv --plot ism.svg
harpe-svr train -i harpe_data.tsv.gz -o custom.npz --backend nystrom --target-transform log1p
harpe-svr benchmark -m human_dpr_svrb -n 10000 --explain --ism
```

---

## Documentation

- [Architecture & Backends](https://github.com/adamyhe/harpe-svr/blob/main/docs/architecture.md) — 2-bit bitpacking (`L <= 32` & `L > 32` multi-word POPCNT), `onehot` vs `r_treatment` encodings, double-float GPU kernels, $O(1)$ LUTs, streaming `scan`, and pure-Python R RDS conversion.
- [Sequence Attribution (`explain` & `ism`)](https://github.com/adamyhe/harpe-svr/blob/main/docs/attribution.md) — mathematical derivation of exact DeepLIFT/GkmExplain and single-pass ISM, reference baselines (`uniform`, `dinuc_shuffle`, WT), `log1p` propagation, and `gkmsvm.gkmexplain` comparison.
- [Benchmarks & Paper Reproduction](https://github.com/adamyhe/harpe-svr/blob/main/docs/benchmarks.md) — CPU/GPU inference throughput, training speed comparisons, and full reproduction of all three Kadonaga lab papers via `scripts/reproduce_papers.py`.

---

## References

If you use the official Kadonaga lab models, please cite the original publications:

1. Vo ngoc, L., Huang, C. Y., Cassidy, C. J., Medrano, C., & Kadonaga, J. T. (2020). Identification of the human DPR core promoter element using machine learning. *Nature*, 585(7825), 459–463. doi:[10.1038/s41586-020-2689-7](https://doi.org/10.1038/s41586-020-2689-7) (GEO: `GSE139635`)
2. Vo ngoc, L., Rhyne, T. E., & Kadonaga, J. T. (2023). Analysis of the *Drosophila* and human DPR elements reveals a distinct human variant whose specificity can be enhanced by machine learning. *Genes & Development*, 37, 438–449. doi:[10.1101/gad.350572.123](https://doi.org/10.1101/gad.350572.123) (GEO: `GSE225570`)
3. Rhyne-Carrigg, T. E., Vo ngoc, L., Medrano, C., Gillespie, K. E., & Kadonaga, J. T. (2026). Machine learning analysis of the human initiator region reveals key features of different types of core promoters. *Genes & Development*, 40. doi:[10.1101/gad.353623.125](https://doi.org/10.1101/gad.353623.125) (GEO: `GSE314877`)
