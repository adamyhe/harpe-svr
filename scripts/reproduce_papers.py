#!/usr/bin/env python3
"""Reproduce official Kadonaga lab HARPE-SVR paper benchmarks and retraining results.

Covers all three publications:
  1. Vo ngoc et al., Nature 585:459-463 (2020)           [GSE139635: SVRb, SVRc, SVRtata]
  2. Vo ngoc, Rhyne & Kadonaga, Genes & Dev. 37 (2023)   [GSE225570: SVRd]
  3. Rhyne-Carrigg et al., Genes & Dev. 40 (2026)        [GSE314877: Inr10 / Inr14]

Usage:
  python scripts/reproduce_papers.py --data-dir /tmp/harpe_repro
  python scripts/reproduce_papers.py --data-dir /tmp/harpe_repro --no-retrain
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import tarfile
from pathlib import Path

import numpy as np
import pooch
from scipy.stats import pearsonr, spearmanr

import harpe_svr
from harpe_svr.encoding import encode_uint8, pack_2bit
from harpe_svr.training import sample_balanced_harpe, train_svr

_GEO_REPRO_ASSETS: dict[str, str] = {
    "GSE225570_DmEmbryo_SVRd_SVRh.bed.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE225nnn/GSE225570/suppl/"
        "GSE225570_DmEmbryo_SVRd_SVRh.bed.gz"
    ),
    "GSE225570_RAW.tar": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE225nnn/GSE225570/suppl/GSE225570_RAW.tar"
    ),
    "GSM4144998_DPRinVitro_rep1.txt.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4144nnn/GSM4144998/suppl/"
        "GSM4144998_DPRinVitro_rep1.txt.gz"
    ),
    "GSM4145006_LowComp_inVitro_rep1.txt.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4145nnn/GSM4145006/suppl/"
        "GSM4145006_LowComp_inVitro_rep1.txt.gz"
    ),
    "GSM4145007_LowComp_inVitro_rep2.txt.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4145nnn/GSM4145007/suppl/"
        "GSM4145007_LowComp_inVitro_rep2.txt.gz"
    ),
    "GSM9414922_HARPE_Inr10-TATA_inVitro_rep1.txt.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9414nnn/GSM9414922/suppl/"
        "GSM9414922_HARPE_Inr10-TATA_inVitro_rep1.txt.gz"
    ),
    "GSM9414923_HARPE_Inr10-TATA_inVitro_rep2.txt.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9414nnn/GSM9414923/suppl/"
        "GSM9414923_HARPE_Inr10-TATA_inVitro_rep2.txt.gz"
    ),
}


def _ensure_asset(data_dir: Path, fname: str, allow_download: bool) -> Path:
    path = data_dir / fname
    if path.is_file() and path.stat().st_size > 0:
        return path
    if not allow_download:
        raise FileNotFoundError(f"Missing {path} and --no-download was specified.")
    data_dir.mkdir(parents=True, exist_ok=True)
    has_tqdm = importlib.util.find_spec("tqdm") is not None
    downloaded = pooch.retrieve(
        url=_GEO_REPRO_ASSETS[fname],
        known_hash=None,
        fname=fname,
        path=data_dir,
        progressbar=has_tqdm,
    )
    return Path(downloaded)


def _verify_all_models(backend: str) -> None:
    print("\n=== 0. Official Model Conversion & Backend Equivalence (All 11 Models) ===")
    rng = np.random.default_rng(123)
    for name in harpe_svr.MODELS:
        model = harpe_svr.load_model(name)
        q = rng.integers(0, 4, size=(64, model.seq_length), dtype=np.uint8)
        p_nb = model.predict(q, backend="numba", dtype="float64", deduplicate=False)
        msg = (
            f"  {name:<24} n_sv={model.n_support:7,d} L={model.seq_length:2d} "
            f"enc={model.encoding:<11}"
        )
        if harpe_svr.cupy_available():
            p_cp64 = model.predict(q, backend="cupy", dtype="float64", deduplicate=False)
            p_cp32 = model.predict(q, backend="cupy", dtype="float32", deduplicate=False)
            msg += (
                f" nb_vs_cp64={np.max(np.abs(p_nb - p_cp64)):.2e}"
                f" cp32_vs_cp64={np.max(np.abs(p_cp32.astype(np.float64) - p_cp64)):.2e}"
            )
        print(msg)


def _reproduce_bed_exact_match(data_dir: Path, allow_download: bool, backend: str) -> None:
    print("\n=== 1. Published Promoter BED Exact Match (GSE225570 DmEmbryo, 4,489 Promoters) ===")
    bed_path = _ensure_asset(data_dir, "GSE225570_DmEmbryo_SVRd_SVRh.bed.gz", allow_download)
    svrd = harpe_svr.load_model("drosophila_dpr")
    svrh = harpe_svr.load_model("human_dpr_svrb")

    seqs, pub_d, pub_h = [], [], []
    with gzip.open(bed_path, "rt", encoding="utf-8") as fh:
        fh.readline()
        for line in fh:
            parts = line.strip().split("\t")
            if len(parts) < 8:
                continue
            seqs.append(parts[5])
            pub_d.append(float(parts[6]))
            pub_h.append(float(parts[7]))

    pub_d_arr = np.asarray(pub_d)
    pub_h_arr = np.asarray(pub_h)
    pred_d = svrd.predict(seqs, backend=backend, dtype="float64")  # type: ignore[arg-type]
    pred_h = svrh.predict(seqs, backend=backend, dtype="float64")  # type: ignore[arg-type]
    diff_d = np.abs(np.round(pred_d, 2) - pub_d_arr)
    diff_h = np.abs(np.round(pred_h, 2) - pub_h_arr)
    print(f"  SVRd exact matches (rounded 2 dp): {int(np.sum(diff_d == 0))}/{len(seqs)} (max_diff={diff_d.max():.6f})")
    print(f"  SVRh exact matches (rounded 2 dp): {int(np.sum(diff_h == 0))}/{len(seqs)} (max_diff={diff_h.max():.6f})")


def _reproduce_2020_svrb(
    data_dir: Path, allow_download: bool, backend: str, retrain: bool, n_landmarks: int, sklearn_n: int
) -> None:
    print("\n=== 2. Vo ngoc et al., Nature 2020 (GSE139635: Human DPR SVRb & LowComp) ===")

    def _load_lowcomp(path: Path) -> dict[str, float]:
        out: dict[str, list[float]] = {}
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            fh.readline()
            for line in fh:
                parts = line.strip().replace('"', "").split()
                out.setdefault(parts[1], []).append(float(parts[7]))
        return {k: float(np.mean(v)) for k, v in out.items()}

    lc1 = _load_lowcomp(_ensure_asset(data_dir, "GSM4145006_LowComp_inVitro_rep1.txt.gz", allow_download))
    lc2 = _load_lowcomp(_ensure_asset(data_dir, "GSM4145007_LowComp_inVitro_rep2.txt.gz", allow_download))
    lc_keys = sorted(set(lc1) & set(lc2))
    lc_seqs = ["TCG" + s + "TGC" for s in lc_keys]
    y_lc = np.array([(lc1[s] + lc2[s]) / 2.0 for s in lc_keys], dtype=np.float64)

    svrb = harpe_svr.load_model("human_dpr_svrb")
    pred_off = svrb.predict(lc_seqs, backend=backend, dtype="float64")  # type: ignore[arg-type]
    print(
        f"  Official SVRb on LowComp ({len(lc_seqs):,} seqs; paper rho=0.96): "
        f"r={pearsonr(y_lc, pred_off)[0]:.4f}, rho={spearmanr(y_lc, pred_off)[0]:.4f}"
    )

    if not retrain:
        return

    rep1_path = _ensure_asset(data_dir, "GSM4144998_DPRinVitro_rep1.txt.gz", allow_download)
    seqs_h, y_h_list = [], []
    with gzip.open(rep1_path, "rt", encoding="utf-8") as fh:
        fh.readline()
        for line in fh:
            parts = line.strip().replace('"', "").split("\t")
            seqs_h.append(parts[1])
            y_h_list.append(float(parts[6]))
    y_h = np.asarray(y_h_list, dtype=np.float64)

    idx_200k = sample_balanced_harpe(y_h, 200_000, active_threshold=1.0, active_fraction=0.5, random_state=2020)
    tr_seqs = [seqs_h[i] for i in idx_200k]
    tr_y = y_h[idx_200k]

    res_ny = train_svr(
        tr_seqs,
        tr_y,
        backend="nystrom",
        encoding="r_treatment",
        gamma=0.1,
        alpha=0.5,
        n_landmarks=n_landmarks,
        name="retrained_svrb_nystrom",
    )
    pred_ny = res_ny.model.predict(lc_seqs, backend=backend, dtype="float64")  # type: ignore[arg-type]
    print(
        f"  Retrained Nyström (200k, m={n_landmarks}, {res_ny.fit_seconds:.2f}s) on LowComp: "
        f"r={pearsonr(y_lc, pred_ny)[0]:.4f}, rho={spearmanr(y_lc, pred_ny)[0]:.4f}, "
        f"vs_official_r={pearsonr(pred_off, pred_ny)[0]:.4f}"
    )

    if sklearn_n > 0:
        res_sk = train_svr(
            tr_seqs[:sklearn_n],
            tr_y[:sklearn_n],
            backend="sklearn",
            encoding="r_treatment",
            C=10.0,
            gamma=0.1,
            epsilon=0.1,
            name="retrained_svrb_sklearn",
        )
        pred_sk = res_sk.model.predict(lc_seqs, backend=backend, dtype="float64")  # type: ignore[arg-type]
        print(
            f"  Retrained sklearn SVR ({sklearn_n:,}, {res_sk.fit_seconds:.2f}s, n_sv={res_sk.model.n_support:,}) on LowComp: "
            f"r={pearsonr(y_lc, pred_sk)[0]:.4f}, rho={spearmanr(y_lc, pred_sk)[0]:.4f}, "
            f"vs_official_r={pearsonr(pred_off, pred_sk)[0]:.4f}"
        )


def _reproduce_2023_svrd(
    data_dir: Path, allow_download: bool, backend: str, retrain: bool, n_landmarks: int, sklearn_n: int
) -> None:
    print("\n=== 3. Vo ngoc, Rhyne & Kadonaga, Genes & Dev. 2023 (GSE225570: Drosophila DPR SVRd) ===")
    r1_path = data_dir / "GSM7050444_HARPE_DPR_inVitroDrosophila_rep1.txt.gz"
    r2_path = data_dir / "GSM7050445_HARPE_DPR_inVitroDrosophila_rep2.txt.gz"
    if not (r1_path.is_file() and r2_path.is_file()):
        tar_path = _ensure_asset(data_dir, "GSE225570_RAW.tar", allow_download)
        with tarfile.open(tar_path, "r:*") as tf:
            tf.extractall(data_dir, filter="data")

    def _load_dm(path: Path) -> dict[str, float]:
        out: dict[str, float] = {}
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            fh.readline()
            for line in fh:
                parts = line.strip().split("\t")
                out[parts[0]] = float(parts[5])
        return out

    d1, d2 = _load_dm(r1_path), _load_dm(r2_path)
    common = sorted(set(d1) & set(d2))
    codes, mask = encode_uint8(common, expected_length=19, allow_ambiguous=True)
    valid = np.where(mask)[0]
    codes = codes[valid]
    y = np.array([(d1[common[i]] + d2[common[i]]) / 2.0 for i in valid], dtype=np.float64)

    svrd = harpe_svr.load_model("drosophila_dpr")
    sv_set = set(pack_2bit(svrd.sv_codes).tolist())
    not_sv = np.where(np.array([int(p) not in sv_set for p in pack_2bit(codes)]))[0]

    # 7,115 balanced held-out sequences strictly outside official SVRd support vectors
    test_rel = sample_balanced_harpe(y[not_sv], 7115, active_threshold=1.0, active_fraction=0.5, random_state=2023)
    test_idx = not_sv[test_rel]
    test_set = set(test_idx.tolist())
    pool_idx = np.array([k for k in range(len(y)) if k not in test_set], dtype=np.int64)

    x_test, y_test = codes[test_idx], y[test_idx]
    pred_off = svrd.predict(x_test, backend=backend, dtype="float64")  # type: ignore[arg-type]
    print(
        f"  Official SVRd on 7,115 balanced held-out (paper r=0.89, rho=0.91): "
        f"r={pearsonr(y_test, pred_off)[0]:.4f}, rho={spearmanr(y_test, pred_off)[0]:.4f}"
    )

    if not retrain:
        return

    tr_rel = sample_balanced_harpe(y[pool_idx], 200_000, active_threshold=1.0, active_fraction=0.5, random_state=2023)
    tr_idx = pool_idx[tr_rel]

    res_ny = train_svr(
        codes[tr_idx],
        y[tr_idx],
        backend="nystrom",
        encoding="r_treatment",
        gamma=0.1,
        alpha=0.5,
        n_landmarks=n_landmarks,
        name="retrained_svrd_nystrom",
    )
    pred_ny = res_ny.model.predict(x_test, backend=backend, dtype="float64")  # type: ignore[arg-type]
    print(
        f"  Retrained Nyström (200k, m={n_landmarks}, {res_ny.fit_seconds:.2f}s): "
        f"r={pearsonr(y_test, pred_ny)[0]:.4f}, rho={spearmanr(y_test, pred_ny)[0]:.4f}, "
        f"vs_official_r={pearsonr(pred_off, pred_ny)[0]:.4f}"
    )

    if sklearn_n > 0:
        res_sk = train_svr(
            codes[tr_idx[:sklearn_n]],
            y[tr_idx[:sklearn_n]],
            backend="sklearn",
            encoding="r_treatment",
            C=10.0,
            gamma=0.1,
            epsilon=0.1,
            name="retrained_svrd_sklearn",
        )
        pred_sk = res_sk.model.predict(x_test, backend=backend, dtype="float64")  # type: ignore[arg-type]
        print(
            f"  Retrained sklearn SVR ({sklearn_n:,}, {res_sk.fit_seconds:.2f}s, n_sv={res_sk.model.n_support:,}): "
            f"r={pearsonr(y_test, pred_sk)[0]:.4f}, rho={spearmanr(y_test, pred_sk)[0]:.4f}, "
            f"vs_official_r={pearsonr(pred_off, pred_sk)[0]:.4f}"
        )


def _reproduce_2026_inr10(
    data_dir: Path, allow_download: bool, backend: str, retrain: bool, n_landmarks: int, sklearn_n: int
) -> None:
    print("\n=== 4. Rhyne-Carrigg et al., Genes & Dev. 2026 (GSE314877: Human Inr10-TATA_SVRb) ===")

    def _load_inr(path: Path) -> dict[str, float]:
        out: dict[str, float] = {}
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            hdr = fh.readline().strip().split("\t")
            si, yi = hdr.index("sequence"), hdr.index("meanScore")
            for line in fh:
                p = line.strip().split("\t")
                out[p[si]] = float(p[yi])
        return out

    i1 = _load_inr(_ensure_asset(data_dir, "GSM9414922_HARPE_Inr10-TATA_inVitro_rep1.txt.gz", allow_download))
    i2 = _load_inr(_ensure_asset(data_dir, "GSM9414923_HARPE_Inr10-TATA_inVitro_rep2.txt.gz", allow_download))
    common = sorted(set(i1) & set(i2))
    codes, mask = encode_uint8(common, expected_length=10, allow_ambiguous=True)
    valid = np.where(mask)[0]
    codes = codes[valid]
    y = np.array([(i1[common[j]] + i2[common[j]]) / 2.0 for j in valid], dtype=np.float64)

    inr10 = harpe_svr.load_model("human_inr10_tata_svrb")
    sv_set = set(pack_2bit(inr10.sv_codes).tolist())
    not_sv = np.where(np.array([int(p) not in sv_set for p in pack_2bit(codes)]))[0]

    rng = np.random.default_rng(2026)
    test_idx = rng.choice(not_sv, size=8000, replace=False)
    test_set = set(test_idx.tolist())
    pool_idx = np.array([k for k in range(len(y)) if k not in test_set], dtype=np.int64)

    x_test, y_test = codes[test_idx], y[test_idx]
    pred_off = inr10.predict(x_test, backend=backend, dtype="float64")  # type: ignore[arg-type]
    print(
        f"  Official Inr10-TATA_SVRb (n_sv={inr10.n_support:,}) on 8k held-out: "
        f"r={pearsonr(y_test, pred_off)[0]:.4f}, rho={spearmanr(y_test, pred_off)[0]:.4f}"
    )

    if not retrain:
        return

    tr_idx = rng.choice(pool_idx, size=200_000, replace=False)
    res_ny = train_svr(
        codes[tr_idx],
        y[tr_idx],
        backend="nystrom",
        encoding="onehot",
        gamma=0.1,
        alpha=1.0,
        n_landmarks=n_landmarks,
        name="retrained_inr10_tata_nystrom",
    )
    pred_ny = res_ny.model.predict(x_test, backend=backend, dtype="float64")  # type: ignore[arg-type]
    print(
        f"  Retrained Nyström (200k, m={n_landmarks}, {res_ny.fit_seconds:.2f}s): "
        f"r={pearsonr(y_test, pred_ny)[0]:.4f}, rho={spearmanr(y_test, pred_ny)[0]:.4f}, "
        f"vs_official_r={pearsonr(pred_off, pred_ny)[0]:.4f}"
    )

    if sklearn_n > 0:
        n_sk = min(max(sklearn_n, 50_000), len(tr_idx))
        res_sk = train_svr(
            codes[tr_idx[:n_sk]],
            y[tr_idx[:n_sk]],
            backend="sklearn",
            encoding="onehot",
            C=10.0,
            gamma=0.1,
            epsilon=0.5,
            name="retrained_inr10_tata_sklearn",
        )
        pred_sk = res_sk.model.predict(x_test, backend=backend, dtype="float64")  # type: ignore[arg-type]
        print(
            f"  Retrained sklearn SVR ({n_sk:,}, {res_sk.fit_seconds:.2f}s, n_sv={res_sk.model.n_support:,}): "
            f"r={pearsonr(y_test, pred_sk)[0]:.4f}, rho={spearmanr(y_test, pred_sk)[0]:.4f}, "
            f"vs_official_r={pearsonr(pred_off, pred_sk)[0]:.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Kadonaga lab HARPE-SVR paper benchmarks.")
    parser.add_argument("--data-dir", type=Path, default=Path("/tmp/harpe_repro"))
    parser.add_argument("--backend", choices=["auto", "numba", "cupy"], default="auto")
    parser.add_argument("--no-download", action="store_true", help="Do not download missing GEO datasets.")
    parser.add_argument("--no-retrain", action="store_true", help="Only run official model evaluations.")
    parser.add_argument("--n-landmarks", type=int, default=8192, help="Landmarks for Nyström KRR.")
    parser.add_argument(
        "--sklearn-n",
        type=int,
        default=20000,
        help="Training subset size for CPU sklearn SVR checks (0 to skip).",
    )
    args = parser.parse_args()

    backend = args.backend
    if backend == "auto":
        backend = "cupy" if harpe_svr.cupy_available() else "numba"
    print(f"Using inference backend={backend}, GPU Nyström={'yes' if harpe_svr.cupy_available() else 'no'}")

    allow_dl = not args.no_download
    retrain = not args.no_retrain

    _verify_all_models(backend)
    _reproduce_bed_exact_match(args.data_dir, allow_dl, backend)
    _reproduce_2020_svrb(args.data_dir, allow_dl, backend, retrain, args.n_landmarks, args.sklearn_n)
    _reproduce_2023_svrd(args.data_dir, allow_dl, backend, retrain, args.n_landmarks, args.sklearn_n)
    _reproduce_2026_inr10(args.data_dir, allow_dl, backend, retrain, args.n_landmarks, args.sklearn_n)


if __name__ == "__main__":
    main()
