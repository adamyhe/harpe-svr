# Benchmarks & Paper Reproduction

All measurements below were recorded on an **AMD Ryzen 7 9800X3D (16 threads)** and **NVIDIA GeForce RTX 5080 (16 GB VRAM)**.

---

## 1. Inference Throughput

### Official `L <= 32` Models (`n = 200,000` queries)

| Model | SVs | Encoding | Dense BLAS (ref) | Numba (`f64`) | CuPy (`f64`) | CuPy (`f32` df) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `human_dpr_svrb` | 165,635 | `r_treatment` | 1.3k seqs/s | 108k seqs/s | **2.32M seqs/s** | **3.04M seqs/s** |
| `human_inr14_dpr_svrc` | 104,342 | `onehot` | 2.1k seqs/s | 301k seqs/s | **3.80M seqs/s** | **7.14M seqs/s** |
| `human_inr10_tata_svrb` | 10,782 | `onehot` | 28k seqs/s | 2.75M seqs/s | **22.4M seqs/s** | **50.4M seqs/s** |

- **Exhaustive LUT (`Inr10`):** 4 MB table built in `35 ms` on GPU / `0.38 s` on CPU; subsequent `.predict()` is $O(1)$.
- **Streaming chromosome scan (`human_dpr_svrb`, 1 Mb dual-strand, `stride=1`):** `0.71 s` on RTX 5080.

### Multi-Word `L = 70` Models (`n_sv = 50,000`, 3 × `uint64` words)

| Encoding | Numba (`f64`, `n = 10k`) | CuPy (`f64`, `n = 10k` / `100k`) | CuPy (`f32` df, `n = 10k` / `100k`) | `explain` (100 seqs, Numba / CuPy) | `ism` (100 seqs, Numba / CuPy) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `onehot` | 138k seqs/s | **1.18M** / **3.42M seqs/s** (`diff 5.3e-13`) | 1.15M / **3.53M seqs/s** (`diff 3.8e-6`) | 15.5 ms / **6.5 ms** | 15.6 ms / **6.5 ms** |
| `r_treatment` | 77k seqs/s | **1.30M** / **3.00M seqs/s** (`diff 4.3e-13`) | 1.17M / **2.78M seqs/s** (`diff 3.8e-6`) | 16.8 ms / **6.6 ms** | 17.2 ms / **6.7 ms** |

- **Small-batch CPU (`n = 4` `predict`):** `0.07 ms` (`onehot`) and `0.11 ms` (`r_treatment`) via SV-parallel multi-word chunking.
- **Single-sequence CPU attribution (`n = 1`, SV-parallel):** `0.79 ms` (`explain`) / `0.34 ms` (`ism`) on 165k-SV DPR (`L = 19`, `r_treatment`); `1.21 ms` (`explain`) / `1.08 ms` (`ism`) on 50k-SV `L = 70` (`onehot`).

---

## 2. Training Speed Comparison

Measured on DPR-like `L = 19`, `onehot`, `target_transform="log1p"`:

| Dataset Size ($N$) | Landmarks ($m$) | `sklearn` (CPU) | `nystrom` (Numba CPU, `dsyrk`) | `nystrom` (CuPy GPU, `f64` `dsyrk`) |
| ---: | ---: | ---: | ---: | ---: |
| 5,000 | 2,500 | 0.68 s | 0.56 s | **0.16 s** |
| 20,000 | 4,096 | 11.16 s | **1.04 s** | 2.56 s |
| 200,000 | 4,096 | *(~25–30 min est.)* | 6.88 s | **6.10 s** |
| 200,000 | 8,192 | *(~25–30 min est.)* | **21.87 s** | 33.16 s |

*Note:* Both CPU and GPU Nyström paths accumulate only the lower triangle via `dsyrk` (cuBLAS on GPU, BLAS on CPU), and `grid_search_svr(backend="nystrom")` reuses centered normal equations across all `alpha` values per `gamma`. Consumer GeForce GPUs throttle `float64` to 1:64 of FP32, while datacenter GPUs (A100/H100/B200, 1:2 FP64) scale ~10–20× faster than CPU. For exact GPU $\epsilon$-SVR training on Linux/WSL2 CUDA 12, install RAPIDS cuML (`pip install "harpe-svr[gpu,cuml]"`).

---

## 3. Reproducing the Kadonaga Lab Papers

Run the end-to-end verification and reproduction script across all three papers (`GSE139635`, `GSE225570`, `GSE314877`):

```bash
python scripts/reproduce_papers.py --data-dir /tmp/harpe_repro
```

Verified checkpoints:
- **All 11 official GEO models:** pure-Python conversion matches `Rscript` / `sklearn` bit-identically; Numba vs CuPy `f64` max diff `3.4e-13`–`1.7e-10`; CuPy `f32` double-float max diff `5.7e-8`–`6.1e-7`.
- **`GSE225570` published promoter BED (`DmEmbryo_SVRd_SVRh.bed.gz`):** exact match on **4,489 / 4,489** promoters for both `SVRd` and `SVRh`.
- **Held-out HARPE correlations & retraining:**
  - `GSE139635` (Vo ngoc et al., 2020): `LowComp` official `SVRb` $\rho = 0.9607$; `nystrom(log1p, m=4096)` $\rho = 0.9623$.
  - `GSE225570` (Vo ngoc et al., 2023): `SVRd` official $r = 0.9376, \rho = 0.9171$; `nystrom(log1p, m=4096)` $\rho = 0.9293$.
  - `GSE314877` (Rhyne-Carrigg et al., 2026): `Inr10-TATA` official $r = 0.9226, \rho = 0.8541$; `nystrom(log1p, m=4096)` $r = 0.9418, \rho = 0.9059$.
