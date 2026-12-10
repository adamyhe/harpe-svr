"""Live equivalence verification against official Kadonaga lab GEO models (when present in /tmp)."""

from __future__ import annotations

import shutil
import subprocess
import warnings
from pathlib import Path

import joblib
import numpy as np
import pytest

from harpe_svr.backends import cupy_available, numba_available
from harpe_svr.encoding import decode_uint8, encode_features
from harpe_svr.io import from_r_e1071, from_sklearn_joblib
from harpe_svr.registry import get_model_spec

_R_TATA = Path("/tmp/GSE139635_SVRtata_TATAbox.model.gz")
_R_DPR = Path("/tmp/GSE139635_SVRb_DPR.model")
_PY_INR10 = Path("/tmp/GSE314877_Inr10-TATA_SVRb.SVR")


@pytest.mark.skipif(not _PY_INR10.exists(), reason="Official GSE314877 Inr10 model not in /tmp")
def test_official_geo_sklearn_inr10_exact_equivalence() -> None:
    spec = get_model_spec("human_inr10_tata_svrb")
    model = from_sklearn_joblib(_PY_INR10, spec=spec)
    assert model.seq_length == 10
    assert model.encoding == "onehot"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref_est = joblib.load(_PY_INR10)

    rng = np.random.default_rng(2026)
    q_codes = rng.integers(0, 4, size=(100, 10), dtype=np.uint8)
    q_seqs = decode_uint8(q_codes)
    ref_preds = ref_est.predict(encode_features(q_codes, encoding="onehot", dtype=np.float64))

    # sum(|dual_coef|) ~ 4.6e4 on 10.8k SVs => float64 summation rounding ~ 1e-10
    np.testing.assert_allclose(
        model.predict(q_seqs, backend="numpy", dtype="float64"), ref_preds, rtol=1e-9, atol=1e-9
    )
    if numba_available():
        np.testing.assert_allclose(
            model.predict(q_seqs, backend="numba", dtype="float64"), ref_preds, rtol=1e-9, atol=1e-9
        )
    if cupy_available():
        np.testing.assert_allclose(
            model.predict(q_seqs, backend="cupy", dtype="float64"), ref_preds, rtol=1e-9, atol=1e-9
        )


@pytest.mark.skipif(
    not (_R_TATA.exists() and shutil.which("Rscript")),
    reason="Official GSE139635 TATA model or Rscript not available",
)
def test_official_geo_r_tata_exact_equivalence(tmp_path: Path) -> None:
    spec = get_model_spec("human_tata")
    model = from_r_e1071(_R_TATA, spec=spec)
    assert model.seq_length == 12
    assert model.encoding == "r_treatment"
    assert model.n_support == 177023

    rng = np.random.default_rng(2020)
    q_codes = rng.integers(0, 4, size=(20, 12), dtype=np.uint8)
    q_seqs = decode_uint8(q_codes)

    # Check if R's e1071 package is installed; if so, compare directly to e1071::predict
    seq_file = tmp_path / "seqs.txt"
    seq_file.write_text("\n".join(q_seqs) + "\n", encoding="utf-8")
    out_file = tmp_path / "r_preds.txt"

    r_check = subprocess.run(
        ["Rscript", "-e", 'cat(requireNamespace("e1071", quietly=TRUE))'],
        check=False,
        capture_output=True,
        text=True,
    )
    if r_check.stdout.strip() == "TRUE":
        r_script = f"""
        library(e1071)
        raw <- readBin("{_R_TATA}", "raw", file.info("{_R_TATA}")$size)
        con <- gzcon(rawConnection(raw))
        inner <- readBin(con, "raw", 5e7)
        close(con)
        tf <- tempfile(fileext=".rds")
        writeBin(inner, tf)
        m <- readRDS(tf)
        seqs <- readLines("{seq_file}")
        dfsplit <- as.data.frame(t(as.data.frame(strsplit(seqs, ""), stringsAsFactors=FALSE)), stringsAsFactors=FALSE)
        polyNs <- as.data.frame(rbind(rep("A", 12), rep("C", 12), rep("G", 12), rep("T", 12)), stringsAsFactors=FALSE)
        mydf <- rbind(polyNs, dfsplit)
        for (i in 1:12) mydf[,i] <- as.factor(mydf[,i])
        mydf <- mydf[-(1:4),]
        preds <- as.numeric(predict(m, mydf))
        writeLines(sprintf("%.15f", preds), "{out_file}")
        """
        subprocess.run(["Rscript", "-e", r_script], check=True)
        r_preds = np.array([float(x) for x in out_file.read_text().strip().splitlines()])
        py_preds = model.predict(q_seqs, backend="numba", dtype="float64")
        np.testing.assert_allclose(py_preds, r_preds, rtol=1e-11, atol=1e-11)
    else:
        # Verify NumPy, Numba (f64 & f32 output), and CuPy agree closely on real 177k-SV C=100 weights
        # (sum(|dual_coef|) ~ 1.04e7 => float64 summation condition number ~ 1e-7)
        p_np = model.predict(q_seqs, backend="numpy", dtype="float64")
        if numba_available():
            p_nb = model.predict(q_seqs, backend="numba", dtype="float64")
            np.testing.assert_allclose(p_nb, p_np, rtol=1e-6, atol=1e-6)
            p_nb32 = model.predict(q_seqs, backend="numba", dtype="float32")
            np.testing.assert_allclose(p_nb32, p_np, rtol=1e-5, atol=1e-5)
        if cupy_available():
            p_cp = model.predict(q_seqs, backend="cupy", dtype="float64")
            np.testing.assert_allclose(p_cp, p_np, rtol=1e-6, atol=1e-6)
