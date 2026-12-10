#!/usr/bin/env python3
"""Phase 2 benchmark: learning curves (1k->200k), longer-l DPR, OOD generalization,
positional-shift error analysis, and inference throughput for gkmsvm-lite vs harpe-svr.
"""

from __future__ import annotations

import gc
import gzip
import json
import time
from pathlib import Path

import cupy as cp
import numpy as np
from gkmsvm import train_gkmsvr
from gkmsvm.backend import to_cpu
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

import harpe_svr
from harpe_svr.encoding import decode_uint8, encode_uint8
from harpe_svr.training import sample_balanced_harpe, train_svr

SCP1_FLANKS: dict[str, tuple[str, str]] = {
    "human_tata": ("GCCGGAGTAC", "GTGGGGGCGC"),
    "drosophila_dpr": ("GATCGAACAC", "CTACGGACCG"),
    "human_dpr": ("GATCGAACAC", "CTACGGACCG"),
    "human_inr10_tata": ("GCGCGTTCGT", "GATCGAACAC"),
}

ACTIVE_THRESHOLDS: dict[str, float] = {
    "human_tata": 1.0,
    "drosophila_dpr": 2.0,
    "human_dpr": 2.0,
    "human_inr10_tata": 2.0,
}


def _pad(seqs: list[str], ds: str) -> list[str]:
    l_f, r_f = SCP1_FLANKS[ds]
    return [l_f + s + r_f for s in seqs]


def _eval(y_true: np.ndarray, y_pred: np.ndarray, thresh: float) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    r = float(pearsonr(yt, yp)[0])
    rho = float(spearmanr(yt, yp)[0])
    yb = (yt >= thresh).astype(int)
    auroc = float(roc_auc_score(yb, yp)) if 0 < yb.sum() < len(yb) else float("nan")
    return {"r": r, "rho": rho, "r2": r2, "rmse": rmse, "auroc": auroc}


def _free_gpu() -> None:
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()


def _predict_gkm_batched(mod, seqs: list[str], batch_size: int = 16384) -> np.ndarray:
    out = np.empty(len(seqs), dtype=np.float64)
    for s in range(0, len(seqs), batch_size):
        e = min(s + batch_size, len(seqs))
        out[s:e] = to_cpu(mod(seqs[s:e])).ravel()
    return out


def _fit_harpe(codes, y, *, backend: str, encoding: str, C: float, eps: float, log_t: bool, m: int = 4096):
    y_fit = np.log1p(np.maximum(y, 0.0)) if log_t else y
    t0 = time.perf_counter()
    if backend == "sklearn":
        res = train_svr(codes, y_fit, backend="sklearn", encoding=encoding, C=C, gamma=0.1, epsilon=eps)
    else:
        res = train_svr(codes, y_fit, backend="nystrom", encoding=encoding, gamma=0.1, alpha=1.0, n_landmarks=min(m, len(y)), use_gpu=True)
    return res.model, time.perf_counter() - t0


def _pred_harpe(model, codes, *, log_t: bool) -> np.ndarray:
    p = model.predict(codes, backend="cupy", dtype="float64")
    return np.expm1(p) if log_t else p


def _fit_gkm(seqs, y, *, l: int, k: int, d: int, C: float, eps: float, solver: str, log_t: bool, m: int = 4096):
    y_fit = np.log1p(np.maximum(y, 0.0)) if log_t else y
    t0 = time.perf_counter()
    mod = train_gkmsvr(
        seqs,
        y_fit,
        kernel_type="gkmrbf",
        l=l,
        k=k,
        d=d,
        C=C,
        epsilon=eps,
        gamma=1.0,
        include_rc=False,
        solver=solver,
        n_components=min(m, len(y)) if solver == "nystrom" else None,
        device="cuda",
        random_state=42,
    )
    dt = time.perf_counter() - t0
    mod.cuda()
    return mod, dt


def main() -> None:
    split_dir = Path("/tmp/harpe_bench/splits")
    repro_dir = Path("/tmp/harpe_repro")
    out_path = Path("/tmp/harpe_bench/phase2_results.json")

    splits: dict[str, dict] = {}
    for ds in ("human_tata", "drosophila_dpr", "human_inr10_tata"):
        with np.load(split_dir / f"{ds}.npz") as d:
            splits[ds] = {k: d[k] for k in d.files}

    results: dict[str, list] = {"dpr_long_l": [], "learning_curves": [], "ood": [], "tata_shift": [], "throughput": []}

    # =========================================================================
    # PART A: Longer-l test on flank-padded Drosophila DPR (n_train = 10,000)
    # =========================================================================
    print("=== PART A: Longer l (11..13) on Flank-Padded Drosophila DPR (N=10,000) ===")
    ds_dpr = splits["drosophila_dpr"]
    tr_d10_f = _pad(decode_uint8(ds_dpr["train_codes"][:10000]), "drosophila_dpr")
    te_d_f = _pad(decode_uint8(ds_dpr["test_codes"]), "drosophila_dpr")
    y_d10, y_dte = ds_dpr["train_y"][:10000], ds_dpr["test_y"]

    for (l_v, k_v, d_v) in [(11, 7, 3), (12, 7, 3), (13, 8, 3)]:
        for log_t in (False, True):
            eps = 0.1
            mod, dt = _fit_gkm(tr_d10_f, y_d10, l=l_v, k=k_v, d=d_v, C=10.0, eps=eps, solver="libsvm", log_t=log_t)
            p = _predict_gkm_batched(mod, te_d_f)
            if log_t:
                p = np.expm1(p)
            m = _eval(y_dte, p, 2.0)
            row = {"l": l_v, "k": k_v, "d": d_v, "log1p": log_t, "fit_s": round(dt, 2), "n_sv": len(mod.coefficients), **{kk: round(vv, 4) for kk, vv in m.items()}}
            results["dpr_long_l"].append(row)
            print(f"  gkmrbf({l_v:2d},{k_v},{d_v}) {'log1p' if log_t else 'raw  '}: r={m['r']:.4f} rho={m['rho']:.4f} r2={m['r2']:.4f} auroc={m['auroc']:.4f} fit={dt:.2f}s")
            del mod
            _free_gpu()

    # =========================================================================
    # PART B: Learning Curves (1k -> full 150k/200k) across TATA, DPR, Inr10
    # =========================================================================
    print("\n=== PART B: Learning Curves (1k -> Full 150k/200k) ===")
    tata_models_full: dict[str, tuple] = {}
    throughput_models: dict[str, object] = {}

    lc_configs = [
        ("human_tata",       [1000, 5000, 20000, 50000, 150000], 100.0, 0.1, (11, 7, 3)),
        ("drosophila_dpr",   [1000, 5000, 20000, 50000, 200000],  10.0, 0.1, (12, 7, 3)),
        ("human_inr10_tata", [1000, 5000, 20000, 50000, 200000],  10.0, 0.5, (9, 6, 3)),
    ]

    for ds_name, ns, C_raw, eps_raw, (l_v, k_v, d_v) in lc_configs:
        ds = splits[ds_name]
        thresh = ACTIVE_THRESHOLDS[ds_name]
        te_codes, te_y = ds["test_codes"], ds["test_y"]
        te_flank = _pad(decode_uint8(te_codes), ds_name)
        print(f"\n--- Learning Curve: {ds_name} ---")

        for n_tr in ns:
            n_eff = min(n_tr, len(ds["train_y"]))
            tr_c = ds["train_codes"][:n_eff]
            tr_y = ds["train_y"][:n_eff]
            tr_f = _pad(decode_uint8(tr_c), ds_name)

            # 1) harpe-svr onehot (raw & log1p): exact sklearn <=20k (<=50k for Inr10), nystrom m=4096 >=20k
            for log_t in (False, True):
                tag = "log1p" if log_t else "raw"
                C_use = 10.0 if log_t else C_raw
                eps_use = 0.1 if log_t else eps_raw
                backends_to_run = []
                if n_eff <= 20000 or (ds_name == "human_inr10_tata" and n_eff <= 50000):
                    backends_to_run.append("sklearn")
                if n_eff >= 20000:
                    backends_to_run.append("nystrom")
                for b in backends_to_run:
                    mod, dt = _fit_harpe(tr_c, tr_y, backend=b, encoding="onehot", C=C_use, eps=eps_use, log_t=log_t, m=4096)
                    p = _pred_harpe(mod, te_codes, log_t=log_t)
                    m = _eval(te_y, p, thresh)
                    row = {"dataset": ds_name, "n_train": n_eff, "family": "harpe-svr", "config": f"{b} onehot {tag}", "fit_s": round(dt, 2), "n_sv": mod.n_support, **{kk: round(vv, 4) for kk, vv in m.items()}}
                    results["learning_curves"].append(row)
                    print(f"  N={n_eff:7,d} [harpe-svr  ] {b:<7} onehot {tag:<5}: r={m['r']:.4f} rho={m['rho']:.4f} r2={m['r2']:.4f} auroc={m['auroc']:.4f} fit={dt:5.2f}s")
                    if ds_name == "human_tata" and n_eff == len(ds["train_y"]) and b == "nystrom":
                        tata_models_full[f"harpe_{tag}"] = (mod, log_t, p)
                    if ds_name == "human_tata" and n_eff == 20000 and b == "sklearn" and log_t:
                        tata_models_full["harpe_sk20k_log1p"] = (mod, True, p)
                    if ds_name == "human_tata" and n_eff == len(ds["train_y"]) and b == "nystrom" and not log_t:
                        throughput_models["harpe_tata_4k"] = mod
                    _free_gpu()

            # 2) gkmsvm-lite: exact libsvm <=20k, nystrom m=2048 >=50k
            log_opts = (False, True) if ds_name == "human_tata" else (True,)
            for log_t in log_opts:
                tag = "log1p" if log_t else "raw"
                eps_use = 0.1 if log_t else eps_raw
                slv = "libsvm" if n_eff <= 20000 else "nystrom"
                m_gkm = 2048
                mod, dt = _fit_gkm(tr_f, tr_y, l=l_v, k=k_v, d=d_v, C=10.0, eps=eps_use, solver=slv, log_t=log_t, m=m_gkm)
                p = _predict_gkm_batched(mod, te_flank)
                if log_t:
                    p = np.expm1(p)
                m = _eval(te_y, p, thresh)
                cfg = f"{slv} gkmrbf({l_v},{k_v},{d_v}) {tag}"
                row = {"dataset": ds_name, "n_train": n_eff, "family": "gkmsvm-lite", "config": cfg, "fit_s": round(dt, 2), "n_sv": len(mod.coefficients), **{kk: round(vv, 4) for kk, vv in m.items()}}
                results["learning_curves"].append(row)
                print(f"  N={n_eff:7,d} [gkmsvm-lite] {cfg:<27}: r={m['r']:.4f} rho={m['rho']:.4f} r2={m['r2']:.4f} auroc={m['auroc']:.4f} fit={dt:5.2f}s")
                if ds_name == "human_tata" and n_eff == len(ds["train_y"]):
                    tata_models_full[f"gkm_{l_v}_{tag}"] = (mod, log_t, p)
                    if not log_t:
                        throughput_models["gkm_tata_2k"] = mod
                elif ds_name == "human_tata" and n_eff == 20000 and log_t:
                    tata_models_full["gkm_lib20k_log1p"] = (mod, True, p)
                else:
                    del mod
                _free_gpu()

    # =========================================================================
    # PART C1: TATAshort OOD Generalization (47,313 8-nt variants)
    # =========================================================================
    print("\n=== PART C1: TATAshort OOD Generalization (47,313 variants, trained on TATAlong) ===")
    def _load_tata_short(p: Path) -> dict[str, float]:
        out: dict[str, list[float]] = {}
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            fh.readline()
            for line in fh:
                parts = line.strip().replace('"', "").split()
                out.setdefault(parts[1], []).append(float(parts[8]))
        return {k: float(np.mean(v)) for k, v in out.items()}

    ts1 = _load_tata_short(repro_dir / "GSM4145018_TATAshort_inVitro_rep1.txt.gz")
    ts2 = _load_tata_short(repro_dir / "GSM4145019_TATAshort_inVitro_rep2.txt.gz")
    ts_common = sorted(set(ts1) & set(ts2))
    ts_y = np.array([(ts1[s] + ts2[s]) / 2.0 for s in ts_common], dtype=np.float64)
    ts_12 = ["TT" + s + "GG" for s in ts_common]
    ts_codes, _ = encode_uint8(ts_12, expected_length=12)
    ts_flank = _pad(ts_12, "human_tata")

    off_tata = harpe_svr.load_model("human_tata")
    p_off_ts = off_tata.predict(ts_codes, backend="cupy", dtype="float64")
    m_off_ts = _eval(ts_y, p_off_ts, 1.0)
    results["ood"].append({"benchmark": "TATAshort_OOD", "model": "official SVRtata (200k)", **{k: round(v, 4) for k, v in m_off_ts.items()}})
    print(f"  official SVRtata (200k)      : r={m_off_ts['r']:.4f} rho={m_off_ts['rho']:.4f} auroc={m_off_ts['auroc']:.4f}")

    for label, (mod, log_t, _) in tata_models_full.items():
        if label.startswith("harpe"):
            p = _pred_harpe(mod, ts_codes, log_t=log_t)
        else:
            p = _predict_gkm_batched(mod, ts_flank)
            if log_t:
                p = np.expm1(p)
        m = _eval(ts_y, p, 1.0)
        results["ood"].append({"benchmark": "TATAshort_OOD", "model": label, **{k: round(v, 4) for k, v in m.items()}})
        print(f"  {label:<29}: r={m['r']:.4f} rho={m['rho']:.4f} auroc={m['auroc']:.4f}")

    # =========================================================================
    # PART C2: Positional-Shift Error Slice on human_tata held-out (6,000 seqs)
    # =========================================================================
    print("\n=== PART C2: Positional-Shift Error Slice on human_tata (6,000 held-out) ===")
    tata_te_seqs = decode_uint8(splits["human_tata"]["test_codes"])
    tata_te_y = splits["human_tata"]["test_y"]

    # Classify sequences by position of first TAT[AT] match inside 12-nt window (0..8)
    offsets = []
    for s in tata_te_seqs:
        pos = -1
        for i in range(len(s) - 3):
            if s[i : i + 3] == "TAT" and s[i + 3] in ("A", "T"):
                pos = i
                break
        offsets.append(pos)
    offsets_arr = np.asarray(offsets)

    p_off_tata = off_tata.predict(splits["human_tata"]["test_codes"], backend="cupy", dtype="float64")
    slice_preds = {
        "official_200k": p_off_tata,
        "harpe_sk20k_log1p": tata_models_full["harpe_sk20k_log1p"][2],
        "gkm_lib20k_log1p": tata_models_full["gkm_lib20k_log1p"][2],
        "harpe_150k_log1p": tata_models_full["harpe_log1p"][2],
        "gkm_150k_log1p": tata_models_full["gkm_11_log1p"][2],
    }

    groups = [
        ("no_TATA_motif", offsets_arr == -1),
        ("canonical_pos_1_2 (-31/-30)", (offsets_arr == 1) | (offsets_arr == 2)),
        ("shifted_upstream_pos_0 (-32)", offsets_arr == 0),
        ("shifted_downstream_pos_3_4 (-29/-28)", (offsets_arr == 3) | (offsets_arr == 4)),
        ("shifted_far_pos_5_8 (-27..-24)", offsets_arr >= 5),
    ]
    for gname, gmask in groups:
        n_g = int(gmask.sum())
        if n_g < 20:
            continue
        line = f"  {gname:<36} (n={n_g:4d}):"
        rec = {"slice": gname, "n": n_g}
        for mname, mp in slice_preds.items():
            r_v = float(pearsonr(tata_te_y[gmask], mp[gmask])[0])
            rho_v = float(spearmanr(tata_te_y[gmask], mp[gmask])[0])
            rec[f"{mname}_r"] = round(r_v, 4)
            rec[f"{mname}_rho"] = round(rho_v, 4)
            line += f" {mname}={r_v:.3f}/{rho_v:.3f}"
        results["tata_shift"].append(rec)
        print(line)

    # =========================================================================
    # PART C3: LowComp OOD Generalization (Human DPR, trained on GSM4144998)
    # =========================================================================
    print("\n=== PART C3: LowComp OOD Generalization (8,431 seqs, trained on 200k DPRinVitro_rep1) ===")
    def _load_lc(p: Path) -> dict[str, float]:
        out: dict[str, list[float]] = {}
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            fh.readline()
            for line in fh:
                parts = line.strip().replace('"', "").split()
                out.setdefault(parts[1], []).append(float(parts[7]))
        return {k: float(np.mean(v)) for k, v in out.items()}

    lc1 = _load_lc(repro_dir / "GSM4145006_LowComp_inVitro_rep1.txt.gz")
    lc2 = _load_lc(repro_dir / "GSM4145007_LowComp_inVitro_rep2.txt.gz")
    lc_keys = sorted(set(lc1) & set(lc2))
    lc_19 = ["TCG" + s + "TGC" for s in lc_keys]
    lc_codes, _ = encode_uint8(lc_19, expected_length=19)
    lc_flank = _pad(lc_19, "human_dpr")
    lc_y = np.array([(lc1[s] + lc2[s]) / 2.0 for s in lc_keys], dtype=np.float64)

    svrb = harpe_svr.load_model("human_dpr_svrb")
    m_off_lc = _eval(lc_y, svrb.predict(lc_codes, backend="cupy", dtype="float64"), 2.0)
    results["ood"].append({"benchmark": "LowComp_OOD", "model": "official SVRb (200k)", **{k: round(v, 4) for k, v in m_off_lc.items()}})
    print(f"  official SVRb (200k)          : r={m_off_lc['r']:.4f} rho={m_off_lc['rho']:.4f} auroc={m_off_lc['auroc']:.4f}")

    seqs_h, y_h_l = [], []
    with gzip.open(repro_dir / "GSM4144998_DPRinVitro_rep1.txt.gz", "rt", encoding="utf-8") as fh:
        fh.readline()
        for line in fh:
            parts = line.strip().replace('"', "").split("\t")
            seqs_h.append(parts[1])
            y_h_l.append(float(parts[6]))
    y_h = np.asarray(y_h_l, dtype=np.float64)
    idx_h = sample_balanced_harpe(y_h, 200_000, active_threshold=1.0, active_fraction=0.5, random_state=2020)
    h_seqs = [seqs_h[i] for i in idx_h]
    h_codes, _ = encode_uint8(h_seqs, expected_length=19)
    h_flank = _pad(h_seqs, "human_dpr")
    h_y = y_h[idx_h]

    for log_t in (False, True):
        tag = "log1p" if log_t else "raw"
        mh, dth = _fit_harpe(h_codes, h_y, backend="nystrom", encoding="onehot", C=10.0, eps=0.1, log_t=log_t, m=4096)
        ph = _pred_harpe(mh, lc_codes, log_t=log_t)
        m = _eval(lc_y, ph, 2.0)
        results["ood"].append({"benchmark": "LowComp_OOD", "model": f"harpe nystrom 200k {tag}", "fit_s": round(dth, 2), **{k: round(v, 4) for k, v in m.items()}})
        print(f"  harpe nystrom 200k {tag:<5} ({dth:4.1f}s): r={m['r']:.4f} rho={m['rho']:.4f} auroc={m['auroc']:.4f}")
        _free_gpu()

    mg, dtg = _fit_gkm(h_flank, h_y, l=12, k=7, d=3, C=10.0, eps=0.1, solver="nystrom", log_t=True, m=2048)
    pg = np.expm1(_predict_gkm_batched(mg, lc_flank))
    m = _eval(lc_y, pg, 2.0)
    results["ood"].append({"benchmark": "LowComp_OOD", "model": "gkmsvm nystrom 200k (12,7,3) log1p", "fit_s": round(dtg, 2), **{k: round(v, 4) for k, v in m.items()}})
    print(f"  gkmsvm nystrom 200k log1p({dtg:4.1f}s): r={m['r']:.4f} rho={m['rho']:.4f} auroc={m['auroc']:.4f}")
    del mg
    _free_gpu()

    # =========================================================================
    # PART D: Inference Throughput (n=50,000 seqs, TATA)
    # =========================================================================
    print("\n=== PART D: Inference Throughput (n=50,000 seqs, TATA) ===")
    rng = np.random.default_rng(99)
    q50_codes = rng.integers(0, 4, size=(50_000, 12), dtype=np.uint8)
    q50_flank = _pad(decode_uint8(q50_codes), "human_tata")

    h_mod = throughput_models["harpe_tata_4k"]
    g_mod = throughput_models["gkm_tata_2k"]

    # harpe-svr numba, cupy f64, cupy f32
    for label, b, dt_str in [("harpe_numba_f64", "numba", "float64"), ("harpe_cupy_f64", "cupy", "float64"), ("harpe_cupy_f32df", "cupy", "float32")]:
        _ = h_mod.predict(q50_codes[:512], backend=b, dtype=dt_str, deduplicate=False)
        t0 = time.perf_counter()
        _ = h_mod.predict(q50_codes, backend=b, dtype=dt_str, deduplicate=False)
        dt = time.perf_counter() - t0
        results["throughput"].append({"model": label, "n_seqs": 50000, "ms": round(dt * 1000, 2), "seqs_per_s": round(50000 / dt, 1)})
        print(f"  {label:<22}: {dt*1000:7.2f} ms ({50000/dt:12,.0f} seqs/s)")

    # gkmsvm-lite cuda & cpu
    g_mod.cuda()
    _ = _predict_gkm_batched(g_mod, q50_flank[:512])
    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    _ = _predict_gkm_batched(g_mod, q50_flank)
    cp.cuda.Stream.null.synchronize()
    dt_g_cuda = time.perf_counter() - t0
    results["throughput"].append({"model": "gkmsvm_cuda", "n_seqs": 50000, "ms": round(dt_g_cuda * 1000, 2), "seqs_per_s": round(50000 / dt_g_cuda, 1)})
    print(f"  {'gkmsvm_cuda':<22}: {dt_g_cuda*1000:7.2f} ms ({50000/dt_g_cuda:12,.0f} seqs/s)")

    g_mod.cpu()
    _ = _predict_gkm_batched(g_mod, q50_flank[:256])
    t0 = time.perf_counter()
    _ = _predict_gkm_batched(g_mod, q50_flank[:10000])
    dt_g_cpu = time.perf_counter() - t0
    results["throughput"].append({"model": "gkmsvm_cpu", "n_seqs": 10000, "ms": round(dt_g_cpu * 1000, 2), "seqs_per_s": round(10000 / dt_g_cpu, 1)})
    print(f"  {'gkmsvm_cpu (10k)':<22}: {dt_g_cpu*1000:7.2f} ms ({10000/dt_g_cpu:12,.0f} seqs/s)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 2 results to {out_path}")


if __name__ == "__main__":
    main()
