#!/usr/bin/env python3
"""Phase 1 benchmark: gkmsvm-lite vs harpe-svr on Kadonaga HARPE core promoter datasets.

Saves frozen train/test splits under ``--split-dir`` so every model family
(harpe-svr, gkmsvm-lite, and downstream foundation models) evaluates on identical
held-out sequences strictly disjoint from the official GEO models' support vectors.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import gkmsvm
import numpy as np
from gkmsvm import train_gkmsvr
from gkmsvm.backend import to_cpu
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

import harpe_svr
from harpe_svr.encoding import decode_uint8, encode_uint8, pack_2bit
from harpe_svr.training import sample_balanced_harpe, train_svr

# Exact Juven-Gershon et al. (2006) SCP1 flanking contexts (10 bp left / 10 bp right)
SCP1_FLANKS: dict[str, tuple[str, str]] = {
    "human_tata": ("GCCGGAGTAC", "GTGGGGGCGC"),         # -32..-21 (12 nt) -> 32 nt flanked
    "drosophila_dpr": ("GATCGAACAC", "CTACGGACCG"),     # +17..+35 (19 nt) -> 39 nt flanked
    "human_inr10_tata": ("GCGCGTTCGT", "GATCGAACAC"),   # -4..+6  (10 nt) -> 30 nt flanked
}

ACTIVE_THRESHOLDS: dict[str, float] = {
    "human_tata": 1.0,
    "drosophila_dpr": 2.0,
    "human_inr10_tata": 2.0,
}


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, active_thresh: float) -> dict[str, float]:
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((y_t - y_p) ** 2))
    ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rmse = float(np.sqrt(np.mean((y_t - y_p) ** 2)))
    r = float(pearsonr(y_t, y_p)[0])
    rho = float(spearmanr(y_t, y_p)[0])
    y_bin = (y_t >= active_thresh).astype(int)
    if 0 < y_bin.sum() < len(y_bin):
        auroc = float(roc_auc_score(y_bin, y_p))
        auprc = float(average_precision_score(y_bin, y_p))
    else:
        auroc = float("nan")
        auprc = float("nan")
    return {"r": r, "rho": rho, "r2": r2, "rmse": rmse, "auroc": auroc, "auprc": auprc}


def _load_or_build_splits(repro_dir: Path, split_dir: Path) -> dict[str, dict]:
    split_dir.mkdir(parents=True, exist_ok=True)
    datasets: dict[str, dict] = {}

    # 1. Human TATA (GSE139635 TATAlong_inVitro rep1 & rep2, 12 nt)
    tata_npz = split_dir / "human_tata.npz"
    if not tata_npz.exists():
        def _load_tata(p: Path) -> dict[str, float]:
            out: dict[str, list[float]] = {}
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                fh.readline()
                for line in fh:
                    parts = line.strip().replace('"', "").split()
                    out.setdefault(parts[1], []).append(float(parts[8]))
            return {k: float(np.mean(v)) for k, v in out.items()}

        t1 = _load_tata(repro_dir / "GSM4145014_TATAlong_inVitro_rep1.txt.gz")
        t2 = _load_tata(repro_dir / "GSM4145015_TATAlong_inVitro_rep2.txt.gz")
        common = sorted(set(t1) & set(t2))
        codes, mask = encode_uint8(common, expected_length=12, allow_ambiguous=True)
        valid = np.where(mask)[0]
        codes = codes[valid]
        y = np.array([(t1[common[i]] + t2[common[i]]) / 2.0 for i in valid], dtype=np.float64)

        off = harpe_svr.load_model("human_tata")
        sv_set = set(pack_2bit(off.sv_codes).tolist())
        not_sv = np.where(np.array([int(p) not in sv_set for p in pack_2bit(codes)]))[0]
        test_rel = sample_balanced_harpe(
            y[not_sv], min(6000, len(not_sv)), active_threshold=1.0, active_fraction=0.5, random_state=2020
        )
        test_idx = not_sv[test_rel]
        test_set = set(test_idx.tolist())
        pool = np.array([k for k in range(len(y)) if k not in test_set], dtype=np.int64)
        tr_rel = sample_balanced_harpe(
            y[pool], min(150_000, len(pool)), active_threshold=1.0, active_fraction=0.5, random_state=2020
        )
        tr_idx = pool[tr_rel]
        np.savez_compressed(
            tata_npz,
            train_codes=codes[tr_idx],
            train_y=y[tr_idx],
            test_codes=codes[test_idx],
            test_y=y[test_idx],
        )

    # 2. Drosophila DPR (GSE225570, 19 nt)
    dpr_npz = split_dir / "drosophila_dpr.npz"
    if not dpr_npz.exists():
        def _load_dm(p: Path) -> dict[str, float]:
            out: dict[str, float] = {}
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                fh.readline()
                for line in fh:
                    parts = line.strip().split("\t")
                    out[parts[0]] = float(parts[5])
            return out

        d1 = _load_dm(repro_dir / "GSM7050444_HARPE_DPR_inVitroDrosophila_rep1.txt.gz")
        d2 = _load_dm(repro_dir / "GSM7050445_HARPE_DPR_inVitroDrosophila_rep2.txt.gz")
        common = sorted(set(d1) & set(d2))
        codes, mask = encode_uint8(common, expected_length=19, allow_ambiguous=True)
        valid = np.where(mask)[0]
        codes = codes[valid]
        y = np.array([(d1[common[i]] + d2[common[i]]) / 2.0 for i in valid], dtype=np.float64)

        off = harpe_svr.load_model("drosophila_dpr")
        sv_set = set(pack_2bit(off.sv_codes).tolist())
        not_sv = np.where(np.array([int(p) not in sv_set for p in pack_2bit(codes)]))[0]
        test_rel = sample_balanced_harpe(
            y[not_sv], 7115, active_threshold=1.0, active_fraction=0.5, random_state=2023
        )
        test_idx = not_sv[test_rel]
        test_set = set(test_idx.tolist())
        pool = np.array([k for k in range(len(y)) if k not in test_set], dtype=np.int64)
        tr_rel = sample_balanced_harpe(
            y[pool], 200_000, active_threshold=1.0, active_fraction=0.5, random_state=2023
        )
        tr_idx = pool[tr_rel]
        np.savez_compressed(
            dpr_npz,
            train_codes=codes[tr_idx],
            train_y=y[tr_idx],
            test_codes=codes[test_idx],
            test_y=y[test_idx],
        )

    # 3. Human Inr10-TATA (GSE314877, 10 nt)
    inr_npz = split_dir / "human_inr10_tata.npz"
    if not inr_npz.exists():
        def _load_inr(p: Path) -> dict[str, float]:
            out: dict[str, float] = {}
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                hdr = fh.readline().strip().split("\t")
                si, yi = hdr.index("sequence"), hdr.index("meanScore")
                for line in fh:
                    parts = line.strip().split("\t")
                    out[parts[si]] = float(parts[yi])
            return out

        i1 = _load_inr(repro_dir / "GSM9414922_HARPE_Inr10-TATA_inVitro_rep1.txt.gz")
        i2 = _load_inr(repro_dir / "GSM9414923_HARPE_Inr10-TATA_inVitro_rep2.txt.gz")
        common = sorted(set(i1) & set(i2))
        codes, mask = encode_uint8(common, expected_length=10, allow_ambiguous=True)
        valid = np.where(mask)[0]
        codes = codes[valid]
        y = np.array([(i1[common[i]] + i2[common[i]]) / 2.0 for i in valid], dtype=np.float64)

        off = harpe_svr.load_model("human_inr10_tata_svrb")
        sv_set = set(pack_2bit(off.sv_codes).tolist())
        not_sv = np.where(np.array([int(p) not in sv_set for p in pack_2bit(codes)]))[0]
        rng = np.random.default_rng(2026)
        test_idx = rng.choice(not_sv, size=8000, replace=False)
        test_set = set(test_idx.tolist())
        pool = np.array([k for k in range(len(y)) if k not in test_set], dtype=np.int64)
        tr_idx = rng.choice(pool, size=200_000, replace=False)
        np.savez_compressed(
            inr_npz,
            train_codes=codes[tr_idx],
            train_y=y[tr_idx],
            test_codes=codes[test_idx],
            test_y=y[test_idx],
        )

    for name, npz_path in [
        ("human_tata", tata_npz),
        ("drosophila_dpr", dpr_npz),
        ("human_inr10_tata", inr_npz),
    ]:
        with np.load(npz_path) as d:
            datasets[name] = {k: d[k] for k in d.files}
    return datasets


def _pad_flanks(seqs: list[str], dataset: str) -> list[str]:
    left, right = SCP1_FLANKS[dataset]
    return [left + s + right for s in seqs]


def run_pilot(datasets: dict[str, dict], n_train: int, out_path: Path) -> list[dict]:
    rows: list[dict] = []
    official_map = {
        "human_tata": ("human_tata", "r_treatment", 100.0, 0.1, 0.1),
        "drosophila_dpr": ("drosophila_dpr", "r_treatment", 10.0, 0.1, 0.1),
        "human_inr10_tata": ("human_inr10_tata_svrb", "onehot", 10.0, 0.1, 0.5),
    }

    for ds_name, ds in datasets.items():
        thresh = ACTIVE_THRESHOLDS[ds_name]
        off_name, off_enc, off_C, off_gamma, off_eps = official_map[ds_name]
        tr_codes = ds["train_codes"][:n_train]
        tr_y = ds["train_y"][:n_train]
        te_codes = ds["test_codes"]
        te_y = ds["test_y"]
        tr_bare = decode_uint8(tr_codes)
        te_bare = decode_uint8(te_codes)
        tr_flank = _pad_flanks(tr_bare, ds_name)
        te_flank = _pad_flanks(te_bare, ds_name)

        print(f"\n================ {ds_name} (n_train={n_train:,}, n_test={len(te_y):,}) ================")

        def _record(
            family: str,
            config: str,
            fit_s: float,
            pred_s: float,
            n_sv: int,
            preds: np.ndarray,
            *,
            _ds_name: str = ds_name,
            _te_y: np.ndarray = te_y,
            _thresh: float = thresh,
        ) -> None:
            m = _metrics(_te_y, preds, _thresh)
            row = {
                "dataset": _ds_name,
                "n_train": n_train,
                "family": family,
                "config": config,
                "fit_s": round(fit_s, 3),
                "pred_s": round(pred_s, 4),
                "n_sv": int(n_sv),
                **{k: round(v, 4) for k, v in m.items()},
            }
            rows.append(row)
            print(
                f"  [{family:<11}] {config:<46} "
                f"r={m['r']:.4f} rho={m['rho']:.4f} r2={m['r2']:.4f} auroc={m['auroc']:.4f} "
                f"fit={fit_s:5.2f}s sv={n_sv:6,d}"
            )

        # 0. Official 200k GEO reference
        off_mod = harpe_svr.load_model(off_name)
        t0 = time.perf_counter()
        p_off = off_mod.predict(te_codes, backend="cupy", dtype="float64")
        _record("official", f"{off_name} (200k ref)", 0.0, time.perf_counter() - t0, off_mod.n_support, p_off)

        # 1. harpe-svr baselines at N=n_train
        for enc in ("onehot", "r_treatment"):
            res_sk = train_svr(
                tr_codes, tr_y, backend="sklearn", encoding=enc, C=off_C, gamma=off_gamma, epsilon=off_eps
            )
            t0 = time.perf_counter()
            p = res_sk.model.predict(te_codes, backend="cupy", dtype="float64")
            _record("harpe-svr", f"sklearn {enc} C={off_C:g} g={off_gamma} e={off_eps}", res_sk.fit_seconds, time.perf_counter() - t0, res_sk.model.n_support, p)

        # harpe-svr log1p target check
        res_log = train_svr(
            tr_codes, np.log1p(np.maximum(tr_y, 0.0)), backend="sklearn", encoding=off_enc, C=10.0, gamma=0.1, epsilon=0.1
        )
        t0 = time.perf_counter()
        p_log = np.expm1(res_log.model.predict(te_codes, backend="cupy", dtype="float64"))
        _record("harpe-svr", f"sklearn {off_enc} log1p C=10 g=0.1 e=0.1", res_log.fit_seconds, time.perf_counter() - t0, res_log.model.n_support, p_log)

        res_ny = train_svr(
            tr_codes, tr_y, backend="nystrom", encoding=off_enc, gamma=0.1, alpha=1.0, n_landmarks=min(4096, n_train), use_gpu=True
        )
        t0 = time.perf_counter()
        p_ny = res_ny.model.predict(te_codes, backend="cupy", dtype="float64")
        _record("harpe-svr", f"nystrom {off_enc} m=4096 g=0.1 a=1.0", res_ny.fit_seconds, time.perf_counter() - t0, res_ny.model.n_support, p_ny)

        # 2. gkmsvm-lite ablations
        gkm_specs = [
            # (label, flanked, kernel_type, l, k, d, C, eps, gamma, M, H, include_rc, log_target)
            ("bare rc=T gkmrbf(7,5,2) C=10",             False, "gkmrbf",      7, 5, 2, 10.0, off_eps, 1.0, None, None, True,  False),
            ("bare rc=F gkmrbf(7,5,2) C=10",             False, "gkmrbf",      7, 5, 2, 10.0, off_eps, 1.0, None, None, False, False),
            ("flank rc=T gkmrbf(7,5,2) C=10",            True,  "gkmrbf",      7, 5, 2, 10.0, off_eps, 1.0, None, None, True,  False),
            ("flank rc=F gkm_cnt(7,5,2) C=10",           True,  "gkm_cnt",     7, 5, 2, 10.0, off_eps, 1.0, None, None, False, False),
            ("flank rc=F esttrunc(7,5,2) C=10",          True,  "estimated",   7, 5, 2, 10.0, off_eps, 1.0, None, None, False, False),
            ("flank rc=F gkmrbf(7,5,2) C=10 g=1",        True,  "gkmrbf",      7, 5, 2, 10.0, off_eps, 1.0, None, None, False, False),
            ("flank rc=F gkmrbf(7,5,2) C=10 g=2",        True,  "gkmrbf",      7, 5, 2, 10.0, off_eps, 2.0, None, None, False, False),
            ("flank rc=F gkmrbf(7,5,2) C=100 g=1",       True,  "gkmrbf",      7, 5, 2, 100.0, off_eps, 1.0, None, None, False, False),
            ("flank rc=F gkmrbf(9,6,3) C=10 g=1",        True,  "gkmrbf",      9, 6, 3, 10.0, off_eps, 1.0, None, None, False, False),
            ("flank rc=F gkmrbf(11,7,3) C=10 g=1",       True,  "gkmrbf",     11, 7, 3, 10.0, off_eps, 1.0, None, None, False, False),
            ("flank rc=F gkm_cnt_rbf(7,5,2) C=10 g=1",   True,  "gkm_cnt_rbf", 7, 5, 2, 10.0, off_eps, 1.0, None, None, False, False),
            ("flank rc=F wgkmrbf(7,5,2) H=6 C=10 g=1",   True,  "wgkmrbf",     7, 5, 2, 10.0, off_eps, 1.0, 50,   6.0,  False, False),
            ("flank rc=F wgkmrbf(9,6,3) H=6 C=10 g=1",   True,  "wgkmrbf",     9, 6, 3, 10.0, off_eps, 1.0, 50,   6.0,  False, False),
            ("flank rc=F gkmrbf(9,6,3) log1p C=10",      True,  "gkmrbf",      9, 6, 3, 10.0, 0.1,     1.0, None, None, False, True),
        ]

        for label, flanked, ktype, l_val, k_val, d_val, C_val, eps_val, g_val, M_val, H_val, inc_rc, log_t in gkm_specs:
            x_tr = tr_flank if flanked else tr_bare
            x_te = te_flank if flanked else te_bare
            y_fit = np.log1p(np.maximum(tr_y, 0.0)) if log_t else tr_y
            t0 = time.perf_counter()
            mod = train_gkmsvr(
                x_tr,
                y_fit,
                kernel_type=ktype,
                l=l_val,
                k=k_val,
                d=d_val,
                C=C_val,
                epsilon=eps_val,
                gamma=g_val,
                M=M_val,
                H=H_val,
                include_rc=inc_rc,
                solver="libsvm",
                device="cuda",
                random_state=42,
            )
            fit_s = time.perf_counter() - t0
            mod.cuda()
            t1 = time.perf_counter()
            preds = to_cpu(mod(x_te)).ravel()
            pred_s = time.perf_counter() - t1
            if log_t:
                preds = np.expm1(preds)
            _record("gkmsvm-lite", label, fit_s, pred_s, len(mod.coefficients), preds)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark gkmsvm-lite vs harpe-svr on HARPE data.")
    parser.add_argument("--repro-dir", type=Path, default=Path("/tmp/harpe_repro"))
    parser.add_argument("--split-dir", type=Path, default=Path("/tmp/harpe_bench/splits"))
    parser.add_argument("--n-train", type=int, default=10000)
    parser.add_argument("--out", type=Path, default=Path("/tmp/harpe_bench/phase1_pilot.json"))
    args = parser.parse_args()

    print(f"gkmsvm CUDA={gkmsvm.backend.cuda_available()}, harpe-svr CuPy={harpe_svr.cupy_available()}")
    datasets = _load_or_build_splits(args.repro_dir, args.split_dir)
    run_pilot(datasets, args.n_train, args.out)
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
