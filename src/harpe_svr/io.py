"""Model serialization (.npz) and converters for R e1071 RDS and scikit-learn joblib SVR models."""

from __future__ import annotations

import contextlib
import gzip
import io
import json
import subprocess
import tarfile
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from harpe_svr.encoding import decode_sv_matrix
from harpe_svr.model import HarpeSVR
from harpe_svr.registry import EncodingType, ModelSpec

_GZIP_MAGIC = b"\x1f\x8b"


def save_model(model: HarpeSVR, path: str | Path, *, include_lut: bool = False) -> Path:
    """Save a :class:`HarpeSVR` instance to a compressed ``.npz`` file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "format_version": 1,
        "name": model.name,
        "encoding": model.encoding,
        "seq_length": model.seq_length,
        "intercept": model.intercept,
        "gamma": model.gamma,
        "y_center": model.y_center,
        "y_scale": model.y_scale,
        "tss_start": model.tss_start,
        "tss_end": model.tss_end,
        "metadata": model.metadata,
    }
    arrays: dict[str, np.ndarray] = {
        "sv_codes": model.sv_codes,
        "dual_coef": model.dual_coef,
        "metadata_json": np.array(json.dumps(meta)),
    }
    if include_lut and model._lut is not None:
        arrays["lut"] = model._lut
    np.savez_compressed(out_path, **arrays)
    return out_path


def load_npz(path: str | Path) -> HarpeSVR:
    """Load a :class:`HarpeSVR` model from a portable ``.npz`` archive."""
    in_path = Path(path)
    with np.load(in_path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata_json"].item()))
        model = HarpeSVR(
            sv_codes=data["sv_codes"],
            dual_coef=data["dual_coef"],
            intercept=float(meta["intercept"]),
            gamma=float(meta["gamma"]),
            encoding=meta["encoding"],
            seq_length=int(meta["seq_length"]),
            y_center=float(meta.get("y_center", 0.0)),
            y_scale=float(meta.get("y_scale", 1.0)),
            tss_start=meta.get("tss_start"),
            tss_end=meta.get("tss_end"),
            name=str(meta.get("name", in_path.stem)),
            metadata=dict(meta.get("metadata", {})),
        )
        if "lut" in data:
            model._lut = np.ascontiguousarray(data["lut"])
    return model


def _unwrap_gzip_layers(raw: bytes) -> bytes:
    """Decompress one or more nested gzip layers (GEO models are often double-gzipped)."""
    buf = raw
    while buf[:2] == _GZIP_MAGIC:
        buf = gzip.decompress(buf)
    return buf


def _infer_encoding_from_dim(n_feat: int, colnames: list[str] | None = None) -> tuple[EncodingType, int]:
    """Infer DNA encoding type and sequence length from support-vector column metadata."""
    if colnames:
        # e1071 formula contrast coding: V1A, V1C, V1G, V1T, V2C, V2G, V2T, ...
        if (
            len(colnames) >= 7
            and colnames[0].endswith("A")
            and colnames[4].endswith("C")
            and (n_feat - 1) % 3 == 0
        ):
            return "r_treatment", (n_feat - 1) // 3
        if (
            len(colnames) >= 4
            and all(c.endswith(b) for c, b in zip(colnames[:4], ("A", "C", "G", "T")))
            and n_feat % 4 == 0
        ):
            return "onehot", n_feat // 4
    if n_feat % 4 == 0:
        return "onehot", n_feat // 4
    if (n_feat - 1) % 3 == 0 and n_feat >= 4:
        return "r_treatment", (n_feat - 1) // 3
    raise ValueError(f"Cannot infer DNA encoding from feature count {n_feat}.")


def _extract_r_e1071_via_rds2py(rds_path: Path) -> dict[str, Any]:
    """Parse an R e1071 svm RDS file in pure Python using rds2py."""
    with contextlib.redirect_stdout(io.StringIO()):
        import rds2py

        obj = rds2py.read_rds(str(rds_path))
    if not isinstance(obj, dict) or "data" not in obj:
        raise ValueError("Unexpected RDS structure from rds2py.")

    # Map R list element names -> entries
    attrs = obj.get("attributes", {})
    names_entry = attrs.get("names", {})
    names = list(names_entry.get("data", []))
    entries = {k: v for k, v in zip(names, obj["data"])}

    def _scalar(key: str, default: Any = None) -> Any:
        entry = entries.get(key)
        if entry is None:
            return default
        data = entry.get("data")
        if data is None or len(data) == 0:
            return default
        return data[0]

    svm_type = int(_scalar("type", -1))
    kernel_type = int(_scalar("kernel", -1))
    if svm_type not in (3, 4):
        raise ValueError(f"Expected e1071 regression SVR (type 3 or 4), got type={svm_type}.")
    if kernel_type != 2:
        raise ValueError(f"Expected RBF kernel (kernel=2), got kernel={kernel_type}.")

    scaled_entry = entries.get("scaled")
    if (
        scaled_entry is not None
        and scaled_entry.get("data") is not None
        and any(bool(v) for v in scaled_entry["data"])
    ):
        raise ValueError(
            "Scaled R e1071 SVR models (x.scale != NULL) are not yet supported by the "
            "integer-LUT converter."
        )

    y_center, y_scale = 0.0, 1.0
    y_scale_entry = entries.get("y.scale")
    if y_scale_entry is not None and y_scale_entry.get("data"):
        y_names = list(y_scale_entry.get("attributes", {}).get("names", {}).get("data", []))
        y_map = {k: v for k, v in zip(y_names, y_scale_entry["data"])}
        if "scaled:center" in y_map:
            y_center = float(y_map["scaled:center"]["data"][0])
        if "scaled:scale" in y_map:
            y_scale = float(y_map["scaled:scale"]["data"][0])

    gamma = float(_scalar("gamma"))
    rho = float(_scalar("rho"))
    coefs_data = np.asarray(entries["coefs"]["data"], dtype=np.float64).ravel()

    sv_entry = entries["SV"]
    sv_attrs = sv_entry.get("attributes", {})
    dim = tuple(int(x) for x in sv_attrs["dim"]["data"])
    # R matrices are column-major (Fortran order)
    sv_mat = np.asarray(sv_entry["data"], dtype=np.float64).reshape(dim, order="F")

    colnames = None
    dimnames = sv_attrs.get("dimnames")
    if dimnames is not None and dimnames.get("data") and len(dimnames["data"]) >= 2:
        cn_entry = dimnames["data"][1]
        if cn_entry is not None and cn_entry.get("data") is not None:
            colnames = [str(x) for x in cn_entry["data"]]

    return {
        "sv_matrix": sv_mat,
        "dual_coef": coefs_data,
        "intercept": -rho,
        "gamma": gamma,
        "y_center": y_center,
        "y_scale": y_scale,
        "colnames": colnames,
    }


def _extract_r_e1071_via_rscript(rds_path: Path) -> dict[str, Any]:
    """Fallback extractor using local Rscript when rds2py cannot parse an RDS file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_json = Path(tmpdir) / "meta.json"
        out_sv = Path(tmpdir) / "sv.bin"
        out_coef = Path(tmpdir) / "coef.bin"
        r_code = f"""
        m <- readRDS({json.dumps(str(rds_path))})
        sv <- as.matrix(m$SV)
        writeBin(as.double(t(sv)), {json.dumps(str(out_sv))}, size=8, endian="little")
        writeBin(as.double(m$coefs), {json.dumps(str(out_coef))}, size=8, endian="little")
        y_center <- if (!is.null(m$y.scale)) m$y.scale$`scaled:center` else 0.0
        y_scale <- if (!is.null(m$y.scale)) m$y.scale$`scaled:scale` else 1.0
        cn <- colnames(sv)
        cn_json <- if (is.null(cn)) "null" else paste0("[", paste0('"', cn, '"', collapse=","), "]")
        js <- sprintf(
          '{{"nrow":%d,"ncol":%d,"gamma":%.17g,"rho":%.17g,"y_center":%.17g,"y_scale":%.17g,"scaled":%s,"colnames":%s}}',
          nrow(sv), ncol(sv), m$gamma, m$rho, y_center, y_scale,
          ifelse(any(m$scaled), "true", "false"), cn_json
        )
        writeLines(js, {json.dumps(str(out_json))})
        """
        subprocess.run(["Rscript", "-e", r_code], check=True, capture_output=True, text=True)
        meta = json.loads(out_json.read_text(encoding="utf-8"))
        if meta["scaled"]:
            raise ValueError("Scaled R e1071 SVR models are not supported by the integer-LUT converter.")
        sv_mat = np.fromfile(out_sv, dtype="<f8").reshape(meta["nrow"], meta["ncol"])
        dual_coef = np.fromfile(out_coef, dtype="<f8")
        return {
            "sv_matrix": sv_mat,
            "dual_coef": dual_coef,
            "intercept": -float(meta["rho"]),
            "gamma": float(meta["gamma"]),
            "y_center": float(meta["y_center"]),
            "y_scale": float(meta["y_scale"]),
            "colnames": meta["colnames"],
        }


def from_r_e1071(
    path: str | Path,
    *,
    spec: ModelSpec | None = None,
    name: str | None = None,
) -> HarpeSVR:
    """Convert an R ``e1071::svm`` RDS file (including double-gzipped GEO ``.model.gz``) to :class:`HarpeSVR`."""
    src_path = Path(path)
    raw = src_path.read_bytes()
    # Unwrap all gzip layers and write a clean single-gzipped RDS for rds2py/R
    uncompressed = _unwrap_gzip_layers(raw)

    with tempfile.TemporaryDirectory() as tmpdir:
        clean_rds = Path(tmpdir) / "model.rds"
        clean_rds.write_bytes(gzip.compress(uncompressed, compresslevel=1))

        try:
            extracted = _extract_r_e1071_via_rds2py(clean_rds)
        except Exception as exc:  # noqa: BLE001
            try:
                extracted = _extract_r_e1071_via_rscript(clean_rds)
            except Exception as r_exc:  # noqa: BLE001
                raise RuntimeError(
                    f"Failed to parse R RDS file {src_path} via rds2py ({exc}) "
                    f"and Rscript fallback ({r_exc})."
                ) from exc

    sv_mat = extracted["sv_matrix"]
    encoding, seq_len = _infer_encoding_from_dim(sv_mat.shape[1], extracted.get("colnames"))
    if spec is not None:
        encoding = spec.encoding
        seq_len = spec.seq_length

    sv_codes = decode_sv_matrix(sv_mat, encoding=encoding)
    return HarpeSVR(
        sv_codes=sv_codes,
        dual_coef=extracted["dual_coef"],
        intercept=extracted["intercept"],
        gamma=extracted["gamma"],
        encoding=encoding,
        seq_length=seq_len,
        y_center=extracted["y_center"],
        y_scale=extracted["y_scale"],
        tss_start=spec.tss_start if spec else None,
        tss_end=spec.tss_end if spec else None,
        name=name or (spec.name if spec else src_path.stem),
        metadata={
            "source_format": "r_e1071",
            "geo_accession": spec.geo_accession if spec else None,
            "paper": spec.paper if spec else None,
            "doi": spec.doi if spec else None,
        },
    )


def from_sklearn_svr(
    estimator: Any,
    *,
    encoding: EncodingType | None = None,
    spec: ModelSpec | None = None,
    name: str | None = None,
) -> HarpeSVR:
    """Convert an in-memory ``sklearn.svm.SVR`` or ``cuml.svm.SVR`` estimator to :class:`HarpeSVR`."""
    kernel = getattr(estimator, "kernel", "rbf")
    if kernel != "rbf":
        raise ValueError(f"Only RBF kernel SVR is supported, got kernel={kernel!r}.")

    sv_mat = np.asarray(estimator.support_vectors_, dtype=np.float64)
    if hasattr(sv_mat, "get"):  # cupy / cuml array
        sv_mat = sv_mat.get()
    dual_coef = np.asarray(estimator.dual_coef_, dtype=np.float64).ravel()
    if hasattr(dual_coef, "get"):
        dual_coef = dual_coef.get()
    intercept_arr = np.asarray(estimator.intercept_, dtype=np.float64).ravel()
    if hasattr(intercept_arr, "get"):
        intercept_arr = intercept_arr.get()
    intercept = float(intercept_arr[0])

    gamma = getattr(estimator, "_gamma", None)
    if gamma is None:
        raw_gamma = getattr(estimator, "gamma", None)
        if isinstance(raw_gamma, (int, float)):
            gamma = float(raw_gamma)
        else:
            raise ValueError("Could not determine numeric gamma from SVR estimator.")
    gamma = float(gamma)

    feature_names = getattr(estimator, "feature_names_in_", None)
    colnames = [str(c) for c in feature_names] if feature_names is not None else None

    if encoding is not None:
        inferred_enc = encoding
        seq_len = sv_mat.shape[1] // 4 if encoding == "onehot" else (sv_mat.shape[1] - 1) // 3
    elif spec is not None:
        inferred_enc = spec.encoding
        seq_len = spec.seq_length
    else:
        inferred_enc, seq_len = _infer_encoding_from_dim(sv_mat.shape[1], colnames)

    sv_codes = decode_sv_matrix(sv_mat, encoding=inferred_enc)
    return HarpeSVR(
        sv_codes=sv_codes,
        dual_coef=dual_coef,
        intercept=intercept,
        gamma=gamma,
        encoding=inferred_enc,
        seq_length=seq_len,
        tss_start=spec.tss_start if spec else None,
        tss_end=spec.tss_end if spec else None,
        name=name or (spec.name if spec else "sklearn_svr"),
        metadata={
            "source_format": "sklearn_svr",
            "geo_accession": spec.geo_accession if spec else None,
            "paper": spec.paper if spec else None,
            "doi": spec.doi if spec else None,
        },
    )


def from_sklearn_joblib(
    path: str | Path,
    *,
    archive_member: str | None = None,
    spec: ModelSpec | None = None,
    name: str | None = None,
) -> HarpeSVR:
    """Convert a joblib-serialized ``sklearn.svm.SVR`` file (or member of a ``.tar.gz``) to :class:`HarpeSVR`."""
    import joblib

    src_path = Path(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if archive_member is not None:
            with tarfile.open(src_path, "r:*") as tf:
                member = tf.extractfile(archive_member)
                if member is None:
                    raise FileNotFoundError(
                        f"Archive member {archive_member!r} not found in {src_path}."
                    )
                buf = io.BytesIO(member.read())
                estimator = joblib.load(buf)
        else:
            estimator = joblib.load(src_path)

    return from_sklearn_svr(
        estimator,
        encoding=spec.encoding if spec else None,
        spec=spec,
        name=name or (spec.name if spec else src_path.stem),
    )
