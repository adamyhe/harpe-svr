"""Live equivalence verification against official Kadonaga lab GEO models (when cached locally)."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import tarfile
import warnings
from pathlib import Path

import joblib
import numpy as np
import pytest

from harpe_svr.backends import cupy_available
from harpe_svr.encoding import decode_uint8, encode_features
from harpe_svr.hub import default_cache_dir
from harpe_svr.io import (
    _extract_r_e1071_via_xdr,
    _unwrap_gzip_layers,
    from_r_e1071,
    from_sklearn_joblib,
)
from harpe_svr.registry import MODELS, get_model_spec


def _find_asset(filename: str) -> Path | None:
    candidates = [
        default_cache_dir() / "raw" / filename,
        Path("/tmp") / filename,
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


_TAR_INR = _find_asset("GSE314877_SVR_py.tar.gz")
_PY_INR10 = Path("/tmp/GSE314877_Inr10-TATA_SVRb.SVR")
_R_TATA = _find_asset("GSE139635_SVRtata_TATAbox.model.gz")


@pytest.mark.skipif(
    _TAR_INR is None and not _PY_INR10.exists(),
    reason="Official GSE314877 sklearn archive not cached locally",
)
def test_official_geo_sklearn_inr10_exact_equivalence() -> None:
    spec = get_model_spec("human_inr10_tata_svrb")
    if _PY_INR10.exists():
        model = from_sklearn_joblib(_PY_INR10, spec=spec)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref_est = joblib.load(_PY_INR10)
    else:
        assert _TAR_INR is not None
        model = from_sklearn_joblib(_TAR_INR, archive_member=spec.archive_member, spec=spec)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with tarfile.open(_TAR_INR, "r:*") as tf:
                member = tf.extractfile(spec.archive_member)
                assert member is not None
                ref_est = joblib.load(io.BytesIO(member.read()))

    assert model.seq_length == 10
    assert model.encoding == "onehot"

    rng = np.random.default_rng(2026)
    q_codes = rng.integers(0, 4, size=(100, 10), dtype=np.uint8)
    q_seqs = decode_uint8(q_codes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref_preds = ref_est.predict(encode_features(q_codes, encoding="onehot", dtype=np.float64))

    # sum(|dual_coef|) ~ 4.6e4 on 10.8k SVs => float64 summation rounding ~ 1e-10
    np.testing.assert_allclose(
        model.predict(q_seqs, backend="numba", dtype="float64"), ref_preds, rtol=1e-9, atol=1e-9
    )
    if cupy_available():
        np.testing.assert_allclose(
            model.predict(q_seqs, backend="cupy", dtype="float64"), ref_preds, rtol=1e-9, atol=1e-9
        )


@pytest.mark.skipif(_R_TATA is None, reason="Official GSE139635 TATA model not cached locally")
def test_official_geo_r_tata_pure_python_and_equivalence(tmp_path: Path) -> None:
    assert _R_TATA is not None
    spec = get_model_spec("human_tata")

    # Verify pure-Python XDR RDS parser succeeds directly without Rscript
    extracted = _extract_r_e1071_via_xdr(_unwrap_gzip_layers(_R_TATA.read_bytes()))
    assert extracted["sv_matrix"].shape == (177023, 37)

    model = from_r_e1071(_R_TATA, spec=spec)
    assert model.seq_length == 12
    assert model.encoding == "r_treatment"
    assert model.n_support == 177023

    rng = np.random.default_rng(2020)
    q_codes = rng.integers(0, 4, size=(20, 12), dtype=np.uint8)
    q_seqs = decode_uint8(q_codes)

    p_nb = model.predict(q_seqs, backend="numba", dtype="float64")
    p_nb32 = model.predict(q_seqs, backend="numba", dtype="float32")
    np.testing.assert_allclose(p_nb32, p_nb, rtol=1e-5, atol=1e-5)
    if cupy_available():
        p_cp = model.predict(q_seqs, backend="cupy", dtype="float64")
        # sum(|dual_coef|) ~ 1.04e7 => float64 summation condition number ~ 1e-7
        np.testing.assert_allclose(p_cp, p_nb, rtol=1e-6, atol=1e-6)

    # Also verify against R's stored m$fitted[m$index] when Rscript is available
    if shutil.which("Rscript"):
        out_fit = tmp_path / "fitted.bin"
        r_code = f"""
        raw <- readBin({json.dumps(str(_R_TATA))}, "raw", file.info({json.dumps(str(_R_TATA))})$size)
        while (length(raw) >= 2 && raw[1] == as.raw(0x1f) && raw[2] == as.raw(0x8b)) {{
            con <- gzcon(rawConnection(raw))
            out <- raw(0)
            repeat {{
                chunk <- readBin(con, "raw", 10485760L)
                if (length(chunk) == 0) break
                out <- c(out, chunk)
            }}
            close(con)
            raw <- out
        }}
        tf <- tempfile(fileext=".rds")
        writeBin(raw, tf)
        m <- readRDS(tf)
        writeBin(as.double(m$fitted[m$index[1:25]]), {json.dumps(str(out_fit))}, size=8, endian="little")
        """
        subprocess.run(["Rscript", "-e", r_code], check=True)
        r_fitted = np.fromfile(out_fit, dtype="<f8")
        py_fitted = model.predict(model.sv_codes[:25], backend="numba", dtype="float64", deduplicate=False)
        np.testing.assert_allclose(py_fitted, r_fitted, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize(
    "model_name",
    ["human_dpr_svrb", "human_dpr_svrc", "drosophila_dpr"],
)
def test_official_geo_r_models_pure_python_xdr(model_name: str) -> None:
    spec = MODELS[model_name]
    asset = _find_asset(spec.filename)
    if asset is None:
        pytest.skip(f"Official model {spec.filename} not cached locally")
    extracted = _extract_r_e1071_via_xdr(_unwrap_gzip_layers(asset.read_bytes()))
    assert extracted["sv_matrix"].shape[1] == 3 * spec.seq_length + 1
    model = from_r_e1071(asset, spec=spec)
    assert model.seq_length == spec.seq_length
    assert model.encoding == "r_treatment"
