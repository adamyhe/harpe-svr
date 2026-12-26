"""Model serialization (.npz) and converters for R e1071 RDS and scikit-learn joblib SVR models."""

from __future__ import annotations

import bz2
import contextlib
import gzip
import io
import json
import lzma
import os
import struct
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
_BZ2_MAGIC = b"BZh"
_XZ_MAGIC = b"\xfd7zXZ\x00"


def _thread_safe_umask() -> int:
    """Read process umask without mutating global umask (thread-safe on Linux; 0o022 fallback)."""
    status_path = Path("/proc/self/status")
    try:
        for line in status_path.read_text(encoding="ascii").splitlines():
            if line.startswith("Umask:"):
                return int(line.split(":", 1)[1].strip(), 8)
    except OSError:
        pass
    return 0o022


def save_model(model: HarpeSVR, path: str | Path, *, include_lut: bool = False) -> Path:
    """Save a :class:`HarpeSVR` instance to a compressed ``.npz`` file atomically."""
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
        "target_transform": model.target_transform,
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

    fd, tmp_name = tempfile.mkstemp(dir=out_path.parent, prefix=".tmp_harpe_", suffix=".npz")
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez_compressed(fh, **arrays)
        os.chmod(tmp_name, 0o666 & ~_thread_safe_umask())
        os.replace(tmp_name, out_path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
    return out_path


def load_npz(path: str | Path) -> HarpeSVR:
    """Load a :class:`HarpeSVR` model from a portable ``.npz`` archive."""
    in_path = Path(path)
    with np.load(in_path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata_json"].item()))
        fmt_ver = int(meta.get("format_version", 1))
        if fmt_ver > 1:
            raise ValueError(
                f"Unsupported HarpeSVR .npz format_version={fmt_ver} in {in_path} "
                "(this version of harpe-svr supports format_version <= 1)."
            )
        model = HarpeSVR(
            sv_codes=data["sv_codes"],
            dual_coef=data["dual_coef"],
            intercept=float(meta["intercept"]),
            gamma=float(meta["gamma"]),
            encoding=meta["encoding"],
            seq_length=int(meta["seq_length"]),
            y_center=float(meta.get("y_center", 0.0)),
            y_scale=float(meta.get("y_scale", 1.0)),
            target_transform=meta.get("target_transform", "none"),
            tss_start=meta.get("tss_start"),
            tss_end=meta.get("tss_end"),
            name=str(meta.get("name", in_path.stem)),
            metadata=dict(meta.get("metadata", {})),
        )
        if "lut" in data:
            model._lut = np.ascontiguousarray(data["lut"])
    return model


def _unwrap_gzip_layers(raw: bytes) -> bytes:
    """Decompress one or more nested gzip/bz2/xz layers (GEO models are often double-gzipped)."""
    buf = raw
    while True:
        if buf[:2] == _GZIP_MAGIC:
            buf = gzip.decompress(buf)
        elif buf[:3] == _BZ2_MAGIC:
            buf = bz2.decompress(buf)
        elif buf[:6] == _XZ_MAGIC:
            buf = lzma.decompress(buf)
        else:
            break
    return buf


def _infer_encoding_from_dim(
    n_feat: int,
    colnames: list[str] | None = None,
    sv_matrix: np.ndarray | None = None,
) -> tuple[EncodingType, int]:
    """Infer DNA encoding type and sequence length from support-vector metadata or matrix."""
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

    can_onehot = n_feat >= 4 and n_feat % 4 == 0
    can_rtreat = n_feat >= 4 and (n_feat - 1) % 3 == 0

    if can_onehot and can_rtreat and sv_matrix is not None and n_feat > 4:
        # Disambiguate dimensions like 16, 28, 40, 52 using the 1-hot block sum invariant
        sample = np.asarray(sv_matrix[: min(256, sv_matrix.shape[0])])
        is_onehot = bool(np.all(sample.reshape(sample.shape[0], n_feat // 4, 4).sum(axis=2) == 1))
        if is_onehot:
            return "onehot", n_feat // 4
        return "r_treatment", (n_feat - 1) // 3

    if can_onehot:
        return "onehot", n_feat // 4
    if can_rtreat:
        return "r_treatment", (n_feat - 1) // 3
    raise ValueError(f"Cannot infer DNA encoding from feature count {n_feat}.")


# ---------------------------------------------------------------------------
# Pure-Python R RDS (XDR v2 & v3) parser for e1071::svm objects
# ---------------------------------------------------------------------------
_NILSXP = 0
_SYMSXP = 1
_LISTSXP = 2
_CLOSXP = 3
_ENVSXP = 4
_PROMSXP = 5
_LANGSXP = 6
_SPECIALSXP = 7
_BUILTINSXP = 8
_CHARSXP = 9
_LGLSXP = 10
_INTSXP = 13
_REALSXP = 14
_CPLXSXP = 15
_STRSXP = 16
_DOTSXP = 17
_VECSXP = 19
_EXPRSXP = 20
_BCODESXP = 21
_EXTPTRSXP = 22
_WEAKREFSXP = 23
_RAWSXP = 24
_S4SXP = 25

_ALTREP_SXP = 238
_ATTRLISTSXP = 239
_ATTRLANGSXP = 240
_BASEENV_SXP = 241
_EMPTYENV_SXP = 242
_BCREPREF = 243
_BCREPDEF = 244
_PERSISTSXP = 247
_PACKAGESXP = 248
_NAMESPACESXP = 249
_BASENAMESPACE_SXP = 250
_MISSINGARG_SXP = 251
_UNBOUNDVALUE_SXP = 252
_GLOBALENV_SXP = 253
_NILVALUE_SXP = 254
_REFSXP = 255


class _RDSNode:
    __slots__ = ("attrs", "type", "value")

    def __init__(self, rtype: int, value: Any, attrs: dict[str, Any] | None = None) -> None:
        self.type = rtype
        self.value = value
        self.attrs = attrs or {}


class _XDRReader:
    """Minimal spec-compliant R RDS XDR (v2 & v3) reader for e1071::svm objects."""

    def __init__(self, data: bytes) -> None:
        self.buf = memoryview(data)
        self.pos = 0
        self.refs: list[Any] = []

    def _read_int(self) -> int:
        (val,) = struct.unpack_from(">i", self.buf, self.pos)
        self.pos += 4
        return val

    def _read_uint(self) -> int:
        (val,) = struct.unpack_from(">I", self.buf, self.pos)
        self.pos += 4
        return val

    def _read_bytes(self, n: int) -> bytes:
        out = bytes(self.buf[self.pos : self.pos + n])
        self.pos += n
        return out

    def _read_length(self) -> int:
        n = self._read_int()
        if n == -1:
            hi = self._read_uint()
            lo = self._read_uint()
            return (hi << 32) | lo
        return n

    def _read_pairlist_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        node = self._read_item()
        while isinstance(node, tuple) and node[0] == "PAIR":
            _, tag, car, cdr = node
            if tag is not None:
                out[tag] = car
            node = cdr
        return out

    def _read_bcode(self) -> _RDSNode:
        n_reps = self._read_int()
        reps: list[Any] = [None] * n_reps if n_reps > 0 else []
        self._read_bcode_body(reps)
        return _RDSNode(_BCODESXP, None)

    def _read_bcode_body(self, reps: list[Any]) -> None:
        self._read_item()  # code vector
        n_consts = self._read_int()
        for _ in range(n_consts):
            ct = self._read_int()
            if ct == _BCODESXP:
                self._read_bcode_body(reps)
            elif ct in (_LANGSXP, _LISTSXP, _BCREPDEF, _BCREPREF, _ATTRLANGSXP, _ATTRLISTSXP):
                self._read_bc_lang(ct, reps)
            else:
                self.pos -= 4
                self._read_item()

    def _read_bc_lang(self, ct: int, reps: list[Any]) -> Any:
        if ct == _BCREPREF:
            return reps[self._read_int()]
        pos = -1
        if ct == _BCREPDEF:
            pos = self._read_int()
            ct = self._read_int()
        if ct in (_ATTRLANGSXP, _ATTRLISTSXP):
            self._read_item()
        tag = self._read_item()
        car = self._read_bc_lang_or_item(reps)
        cdr = self._read_bc_lang_or_item(reps)
        res = ("PAIR", tag, car, cdr)
        if pos >= 0:
            reps[pos] = res
        return res

    def _read_bc_lang_or_item(self, reps: list[Any]) -> Any:
        ct = self._read_int()
        if ct in (_LANGSXP, _LISTSXP, _BCREPDEF, _BCREPREF, _ATTRLANGSXP, _ATTRLISTSXP):
            return self._read_bc_lang(ct, reps)
        self.pos -= 4
        return self._read_item()

    def _read_item(self) -> Any:
        flags = self._read_uint()
        rtype = flags & 0xFF
        has_attr = bool((flags >> 9) & 1)
        has_tag = bool((flags >> 10) & 1)

        if rtype in (
            _NILVALUE_SXP,
            _NILSXP,
            _GLOBALENV_SXP,
            _BASEENV_SXP,
            _EMPTYENV_SXP,
            _BASENAMESPACE_SXP,
            _MISSINGARG_SXP,
            _UNBOUNDVALUE_SXP,
        ):
            return None
        if rtype == _REFSXP:
            idx = flags >> 8
            if idx == 0:
                idx = self._read_int()
            return self.refs[idx - 1]
        if rtype == _SYMSXP:
            sym = self._read_item()
            self.refs.append(sym)
            return sym
        if rtype in (_NAMESPACESXP, _PACKAGESXP, _PERSISTSXP):
            n = self._read_int()
            val = [self._read_item() for _ in range(n)]
            self.refs.append(val)
            return val
        if rtype == _CHARSXP:
            n = self._read_int()
            if n == -1:
                return None
            return self._read_bytes(n).decode("utf-8", errors="replace")
        if rtype == _ENVSXP:
            obj = _RDSNode(_ENVSXP, None)
            self.refs.append(obj)
            self._read_int()  # locked
            self._read_item()  # enclos
            self._read_item()  # frame
            self._read_item()  # hashtab
            self._read_item()  # attr
            return obj
        if rtype == _EXTPTRSXP:
            obj = _RDSNode(_EXTPTRSXP, None)
            self.refs.append(obj)
            self._read_item()
            self._read_item()
            return obj
        if rtype == _WEAKREFSXP:
            obj = _RDSNode(_WEAKREFSXP, None)
            self.refs.append(obj)
            return obj
        if rtype == _ALTREP_SXP:
            info = self._read_item()
            state = self._read_item()
            attr = self._read_item()
            return _RDSNode(_ALTREP_SXP, (info, state, attr))
        if rtype in (_LISTSXP, _LANGSXP, _CLOSXP, _PROMSXP, _DOTSXP):
            attrs = self._read_pairlist_dict() if has_attr else None
            tag = self._read_item() if has_tag else None
            car = self._read_item()
            cdr = self._read_item()
            if rtype == _LISTSXP:
                return ("PAIR", tag, car, cdr)
            return _RDSNode(rtype, (tag, car, cdr), attrs)
        if rtype in (_SPECIALSXP, _BUILTINSXP):
            n = self._read_int()
            return _RDSNode(rtype, self._read_bytes(n).decode("ascii", errors="replace"))
        if rtype in (_LGLSXP, _INTSXP):
            n = self._read_length()
            arr = np.frombuffer(self.buf, dtype=">i4", count=n, offset=self.pos).astype(np.int32)
            self.pos += 4 * n
            attrs = self._read_pairlist_dict() if has_attr else None
            return _RDSNode(rtype, arr, attrs)
        if rtype == _REALSXP:
            n = self._read_length()
            arr = np.frombuffer(self.buf, dtype=">f8", count=n, offset=self.pos).astype(np.float64)
            self.pos += 8 * n
            attrs = self._read_pairlist_dict() if has_attr else None
            return _RDSNode(_REALSXP, arr, attrs)
        if rtype == _CPLXSXP:
            n = self._read_length()
            self.pos += 16 * n
            attrs = self._read_pairlist_dict() if has_attr else None
            return _RDSNode(_CPLXSXP, None, attrs)
        if rtype == _STRSXP:
            n = self._read_length()
            items = [self._read_item() for _ in range(n)]
            attrs = self._read_pairlist_dict() if has_attr else None
            return _RDSNode(_STRSXP, items, attrs)
        if rtype in (_VECSXP, _EXPRSXP):
            n = self._read_length()
            items = [self._read_item() for _ in range(n)]
            attrs = self._read_pairlist_dict() if has_attr else None
            return _RDSNode(rtype, items, attrs)
        if rtype == _RAWSXP:
            n = self._read_length()
            raw = self._read_bytes(n)
            attrs = self._read_pairlist_dict() if has_attr else None
            return _RDSNode(_RAWSXP, raw, attrs)
        if rtype == _S4SXP:
            attrs = self._read_pairlist_dict() if has_attr else None
            return _RDSNode(_S4SXP, None, attrs)
        if rtype == _BCODESXP:
            obj = self._read_bcode()
            if has_attr:
                obj.attrs = self._read_pairlist_dict()
            return obj
        raise ValueError(f"Unsupported RDS SEXP type {rtype} (flags={flags:#x}) at offset {self.pos}")

    def parse(self) -> Any:
        magic = self._read_bytes(2)
        if magic != b"X\n":
            raise ValueError(f"Unsupported RDS header {magic!r}; expected XDR binary RDS (b'X\\n').")
        fmt_ver = self._read_int()
        self._read_int()  # R writer version
        self._read_int()  # R min reader version
        if fmt_ver == 3:
            enc_len = self._read_int()
            self._read_bytes(enc_len)
        elif fmt_ver != 2:
            raise ValueError(f"Unsupported RDS format version {fmt_ver}.")
        return self._read_item()


def _extract_r_e1071_via_xdr(uncompressed_rds: bytes) -> dict[str, Any]:
    """Parse an R e1071 svm RDS stream (v2 or v3 XDR) directly in pure Python."""
    root = _XDRReader(uncompressed_rds).parse()
    if not isinstance(root, _RDSNode) or root.type != _VECSXP:
        raise ValueError("Expected top-level R list (VECSXP) for e1071::svm object.")
    names_node = root.attrs.get("names")
    if names_node is None or not isinstance(names_node, _RDSNode):
        raise ValueError("R e1071::svm list is missing 'names' attribute.")
    entries = {k: v for k, v in zip(names_node.value, root.value)}

    def _scalar(key: str, default: Any = None) -> Any:
        node = entries.get(key)
        if node is None or not isinstance(node, _RDSNode) or node.value is None or len(node.value) == 0:
            return default
        return node.value[0]

    svm_type = int(_scalar("type", -1))
    kernel_type = int(_scalar("kernel", -1))
    if svm_type not in (3, 4):
        raise ValueError(f"Expected e1071 regression SVR (type 3 or 4), got type={svm_type}.")
    if kernel_type != 2:
        raise ValueError(f"Expected RBF kernel (kernel=2), got kernel={kernel_type}.")

    scaled_node = entries.get("scaled")
    if (
        isinstance(scaled_node, _RDSNode)
        and scaled_node.value is not None
        and bool(np.any(scaled_node.value != 0))
    ):
        raise ValueError(
            "Scaled R e1071 SVR models (x.scale != NULL) are not yet supported by the "
            "integer-LUT converter."
        )

    y_center, y_scale = 0.0, 1.0
    y_scale_node = entries.get("y.scale")
    if isinstance(y_scale_node, _RDSNode) and y_scale_node.value is not None:
        y_names_node = y_scale_node.attrs.get("names")
        if isinstance(y_names_node, _RDSNode) and y_names_node.value:
            y_map = dict(zip(y_names_node.value, y_scale_node.value))
            if "scaled:center" in y_map and isinstance(y_map["scaled:center"], _RDSNode):
                y_center = float(y_map["scaled:center"].value[0])
            if "scaled:scale" in y_map and isinstance(y_map["scaled:scale"], _RDSNode):
                y_scale = float(y_map["scaled:scale"].value[0])

    gamma = float(_scalar("gamma"))
    rho = float(_scalar("rho"))
    cost = _scalar("cost")
    epsilon = _scalar("epsilon")
    coefs_node = entries["coefs"]
    coefs_data = np.asarray(coefs_node.value, dtype=np.float64).ravel()

    sv_node = entries["SV"]
    dim_node = sv_node.attrs.get("dim")
    if dim_node is None:
        raise ValueError("R e1071::svm SV entry is missing 'dim' attribute.")
    dim = tuple(int(x) for x in dim_node.value)
    sv_mat = np.asarray(sv_node.value, dtype=np.float64).reshape(dim, order="F")

    colnames = None
    dimnames_node = sv_node.attrs.get("dimnames")
    if (
        isinstance(dimnames_node, _RDSNode)
        and dimnames_node.value
        and len(dimnames_node.value) >= 2
        and isinstance(dimnames_node.value[1], _RDSNode)
        and dimnames_node.value[1].value is not None
    ):
        colnames = [str(x) for x in dimnames_node.value[1].value]

    return {
        "sv_matrix": sv_mat,
        "dual_coef": coefs_data,
        "intercept": -rho,
        "gamma": gamma,
        "cost": float(cost) if cost is not None else None,
        "epsilon": float(epsilon) if epsilon is not None else None,
        "y_center": y_center,
        "y_scale": y_scale,
        "colnames": colnames,
    }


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
    uncompressed = _unwrap_gzip_layers(raw)

    try:
        extracted = _extract_r_e1071_via_xdr(uncompressed)
    except Exception as xdr_exc:  # noqa: BLE001
        with tempfile.TemporaryDirectory() as tmpdir:
            clean_rds = Path(tmpdir) / "model.rds"
            clean_rds.write_bytes(gzip.compress(uncompressed, compresslevel=1))
            try:
                extracted = _extract_r_e1071_via_rds2py(clean_rds)
            except Exception as rds_exc:  # noqa: BLE001
                try:
                    extracted = _extract_r_e1071_via_rscript(clean_rds)
                except Exception as r_exc:  # noqa: BLE001
                    raise RuntimeError(
                        f"Failed to parse R RDS file {src_path} via pure-Python XDR ({xdr_exc}), "
                        f"rds2py ({rds_exc}), and Rscript fallback ({r_exc})."
                    ) from xdr_exc

    sv_mat = extracted["sv_matrix"]
    encoding, seq_len = _infer_encoding_from_dim(
        sv_mat.shape[1], extracted.get("colnames"), sv_matrix=sv_mat
    )
    if spec is not None:
        encoding = spec.encoding
        seq_len = spec.seq_length

    sv_codes = decode_sv_matrix(sv_mat, encoding=encoding)
    meta: dict[str, Any] = {
        "source_format": "r_e1071",
        "geo_accession": spec.geo_accession if spec else None,
        "paper": spec.paper if spec else None,
        "doi": spec.doi if spec else None,
    }
    if extracted.get("cost") is not None:
        meta["C"] = extracted["cost"]
    if extracted.get("epsilon") is not None:
        meta["epsilon"] = extracted["epsilon"]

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
        metadata=meta,
    )


def _to_numpy_f64(arr: Any) -> np.ndarray:
    """Safely convert NumPy, CuPy/cuML, or scipy.sparse arrays to float64 ndarray."""
    if hasattr(arr, "get"):
        arr = arr.get()
    if hasattr(arr, "toarray"):
        arr = arr.toarray()
    return np.asarray(arr, dtype=np.float64)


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

    sv_mat = _to_numpy_f64(estimator.support_vectors_)
    dual_coef = _to_numpy_f64(estimator.dual_coef_).ravel()
    intercept_arr = _to_numpy_f64(estimator.intercept_).ravel()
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
        inferred_enc, seq_len = _infer_encoding_from_dim(
            sv_mat.shape[1], colnames, sv_matrix=sv_mat
        )

    sv_codes = decode_sv_matrix(sv_mat, encoding=inferred_enc)
    meta: dict[str, Any] = {
        "source_format": "sklearn_svr",
        "geo_accession": spec.geo_accession if spec else None,
        "paper": spec.paper if spec else None,
        "doi": spec.doi if spec else None,
    }
    if hasattr(estimator, "C"):
        meta["C"] = float(estimator.C)
    if hasattr(estimator, "epsilon"):
        meta["epsilon"] = float(estimator.epsilon)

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
        metadata=meta,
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
