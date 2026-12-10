"""Registry of official Kadonaga lab HARPE-derived SVR core promoter models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SourceFormat = Literal["r_e1071_gz", "sklearn_joblib_tar"]
EncodingType = Literal["r_treatment", "onehot"]


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and GEO provenance for a registered HARPE-SVR model."""

    name: str
    aliases: tuple[str, ...]
    element: str
    species: str
    assay: str
    seq_length: int
    tss_start: int
    tss_end: int
    encoding: EncodingType
    geo_accession: str
    url: str
    filename: str
    source_format: SourceFormat
    archive_member: str | None
    paper: str
    doi: str
    pmcid: str
    description: str
    sha256: str | None = None


_GSE139635_BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE139nnn/GSE139635/suppl"
_GSE225570_BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE225nnn/GSE225570/suppl"
_GSE314877_BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE314nnn/GSE314877/suppl"

_PAPER_2020 = "Vo ngoc et al., Nature 585:459-463 (2020)"
_DOI_2020 = "10.1038/s41586-020-2689-7"
_PMC_2020 = "PMC7501168"

_PAPER_2023 = "Vo ngoc, Rhyne & Kadonaga, Genes & Development 37:438-449 (2023)"
_DOI_2023 = "10.1101/gad.350572.123"
_PMC_2023 = "PMC10270198"

_PAPER_2026 = "Rhyne-Carrigg et al., Genes & Development 40 (2026)"
_DOI_2026 = "10.1101/gad.353623.125"
_PMC_2026 = "PMC12700081"


_SHA256_SVRB = "2c7f7e4b27660ae0e7c91834be65a40da4e9378b213196e02c05d681691e547c"
_SHA256_SVRC = "d6886fd38ef3064c0d09a3ab330aba75dc24eee46ed4231f6ad5eb3e9cd06006"
_SHA256_TATA = "8bba22c7b3b6054021a0f7091f4f53ca26c99a60c573d3e653aed465d3c18443"
_SHA256_SVRD = "6f722a50462430ff404d38597a1e8d7b1f823debf40dbdf634b1baeb2f5dc01a"
_SHA256_GSE314877_TAR = "e48cef3aab37aa272632866e4c32c1a511740d60091fd58279f47d0448f195dd"


MODELS: dict[str, ModelSpec] = {
    "human_dpr_svrb": ModelSpec(
        name="human_dpr_svrb",
        aliases=("SVRb", "SVRh", "dpr", "human_dpr", "dpr_svrb"),
        element="DPR",
        species="Homo sapiens",
        assay="in vitro biochemical HARPE (HeLa nuclear extract)",
        seq_length=19,
        tss_start=17,
        tss_end=35,
        encoding="r_treatment",
        geo_accession="GSE139635",
        url=f"{_GSE139635_BASE}/GSE139635_SVRb_DPR.model.gz",
        filename="GSE139635_SVRb_DPR.model.gz",
        source_format="r_e1071_gz",
        archive_member=None,
        paper=_PAPER_2020,
        doi=_DOI_2020,
        pmcid=_PMC_2020,
        description="Human Downstream core Promoter Region (+17 to +35) biochemical SVR model (SVRb / SVRh).",
        sha256=_SHA256_SVRB,
    ),
    "human_dpr_svrc": ModelSpec(
        name="human_dpr_svrc",
        aliases=("SVRc", "dpr_svrc"),
        element="DPR",
        species="Homo sapiens",
        assay="cell-based HARPE (HeLa cells)",
        seq_length=19,
        tss_start=17,
        tss_end=35,
        encoding="r_treatment",
        geo_accession="GSE139635",
        url=f"{_GSE139635_BASE}/GSE139635_SVRc_DPR.model.gz",
        filename="GSE139635_SVRc_DPR.model.gz",
        source_format="r_e1071_gz",
        archive_member=None,
        paper=_PAPER_2020,
        doi=_DOI_2020,
        pmcid=_PMC_2020,
        description="Human Downstream core Promoter Region (+17 to +35) HeLa cell-based SVR model (SVRc).",
        sha256=_SHA256_SVRC,
    ),
    "human_tata": ModelSpec(
        name="human_tata",
        aliases=("SVRtata", "SVRTATA", "tata", "human_tata_svrb"),
        element="TATA",
        species="Homo sapiens",
        assay="in vitro biochemical HARPE (HeLa nuclear extract)",
        seq_length=12,
        tss_start=-32,
        tss_end=-21,
        encoding="r_treatment",
        geo_accession="GSE139635",
        url=f"{_GSE139635_BASE}/GSE139635_SVRtata_TATAbox.model.gz",
        filename="GSE139635_SVRtata_TATAbox.model.gz",
        source_format="r_e1071_gz",
        archive_member=None,
        paper=_PAPER_2020,
        doi=_DOI_2020,
        pmcid=_PMC_2020,
        description="Human TATA box (-32 to -21) biochemical SVR model (SVRtata).",
        sha256=_SHA256_TATA,
    ),
    "drosophila_dpr": ModelSpec(
        name="drosophila_dpr",
        aliases=("SVRd", "dm_dpr", "drosophila_dpr_svrd"),
        element="DPR",
        species="Drosophila melanogaster",
        assay="in vitro biochemical HARPE (Drosophila embryo nuclear extract)",
        seq_length=19,
        tss_start=17,
        tss_end=35,
        encoding="r_treatment",
        geo_accession="GSE225570",
        url=f"{_GSE225570_BASE}/GSE225570_SVRd_DPR.model.gz",
        filename="GSE225570_SVRd_DPR.model.gz",
        source_format="r_e1071_gz",
        archive_member=None,
        paper=_PAPER_2023,
        doi=_DOI_2023,
        pmcid=_PMC_2023,
        description="Drosophila melanogaster DPR (+17 to +35) biochemical SVR model (SVRd).",
        sha256=_SHA256_SVRD,
    ),
    "human_inr10_dpr_svrb": ModelSpec(
        name="human_inr10_dpr_svrb",
        aliases=("Inr10-DPR_SVRb", "inr10_dpr", "inr10_dpr_svrb"),
        element="Inr10",
        species="Homo sapiens",
        assay="in vitro biochemical HARPE (DPR-driven promoter context)",
        seq_length=10,
        tss_start=-4,
        tss_end=6,
        encoding="onehot",
        geo_accession="GSE314877",
        url=f"{_GSE314877_BASE}/GSE314877_SVR_py.tar.gz",
        filename="GSE314877_SVR_py.tar.gz",
        source_format="sklearn_joblib_tar",
        archive_member="GSE314877_Inr10-DPR_SVRb.SVR",
        paper=_PAPER_2026,
        doi=_DOI_2026,
        pmcid=_PMC_2026,
        description="Human Inr10 (-4 to +6) biochemical SVR model in DPR-driven context.",
        sha256=_SHA256_GSE314877_TAR,
    ),
    "human_inr10_tata_svrb": ModelSpec(
        name="human_inr10_tata_svrb",
        aliases=("Inr10-TATA_SVRb", "inr10_tata", "inr10_tata_svrb"),
        element="Inr10",
        species="Homo sapiens",
        assay="in vitro biochemical HARPE (TATA-driven promoter context)",
        seq_length=10,
        tss_start=-4,
        tss_end=6,
        encoding="onehot",
        geo_accession="GSE314877",
        url=f"{_GSE314877_BASE}/GSE314877_SVR_py.tar.gz",
        filename="GSE314877_SVR_py.tar.gz",
        source_format="sklearn_joblib_tar",
        archive_member="GSE314877_Inr10-TATA_SVRb.SVR",
        paper=_PAPER_2026,
        doi=_DOI_2026,
        pmcid=_PMC_2026,
        description="Human Inr10 (-4 to +6) biochemical SVR model in TATA-driven context.",
        sha256=_SHA256_GSE314877_TAR,
    ),
    "human_inr14_dpr_svrb": ModelSpec(
        name="human_inr14_dpr_svrb",
        aliases=("Inr14-DPR_SVRb", "inr14_dpr_svrb"),
        element="Inr14",
        species="Homo sapiens",
        assay="in vitro biochemical HARPE (DPR-driven promoter context)",
        seq_length=14,
        tss_start=-5,
        tss_end=9,
        encoding="onehot",
        geo_accession="GSE314877",
        url=f"{_GSE314877_BASE}/GSE314877_SVR_py.tar.gz",
        filename="GSE314877_SVR_py.tar.gz",
        source_format="sklearn_joblib_tar",
        archive_member="GSE314877_Inr14-DPR_SVRb.SVR",
        paper=_PAPER_2026,
        doi=_DOI_2026,
        pmcid=_PMC_2026,
        description="Human Inr14 (-5 to +9, Inr+TCT) biochemical SVR model in DPR-driven context.",
        sha256=_SHA256_GSE314877_TAR,
    ),
    "human_inr14_dpr_svrc": ModelSpec(
        name="human_inr14_dpr_svrc",
        aliases=("Inr14-DPR_SVRc", "inr14_dpr", "inr14_dpr_svrc"),
        element="Inr14",
        species="Homo sapiens",
        assay="cell-based HARPE (HeLa cells, DPR-driven context)",
        seq_length=14,
        tss_start=-5,
        tss_end=9,
        encoding="onehot",
        geo_accession="GSE314877",
        url=f"{_GSE314877_BASE}/GSE314877_SVR_py.tar.gz",
        filename="GSE314877_SVR_py.tar.gz",
        source_format="sklearn_joblib_tar",
        archive_member="GSE314877_Inr14-DPR_SVRc.SVR",
        paper=_PAPER_2026,
        doi=_DOI_2026,
        pmcid=_PMC_2026,
        description="Human Inr14 (-5 to +9, Inr+TCT) HeLa cell-based SVR model in DPR-driven context.",
        sha256=_SHA256_GSE314877_TAR,
    ),
    "human_inr14_tata_svrb": ModelSpec(
        name="human_inr14_tata_svrb",
        aliases=("Inr14-TATA_SVRb", "inr14_tata_svrb"),
        element="Inr14",
        species="Homo sapiens",
        assay="in vitro biochemical HARPE (TATA-driven promoter context)",
        seq_length=14,
        tss_start=-5,
        tss_end=9,
        encoding="onehot",
        geo_accession="GSE314877",
        url=f"{_GSE314877_BASE}/GSE314877_SVR_py.tar.gz",
        filename="GSE314877_SVR_py.tar.gz",
        source_format="sklearn_joblib_tar",
        archive_member="GSE314877_Inr14-TATA_SVRb.SVR",
        paper=_PAPER_2026,
        doi=_DOI_2026,
        pmcid=_PMC_2026,
        description="Human Inr14 (-5 to +9, Inr+TCT) biochemical SVR model in TATA-driven context.",
        sha256=_SHA256_GSE314877_TAR,
    ),
    "human_inr14_tata_svrc": ModelSpec(
        name="human_inr14_tata_svrc",
        aliases=("Inr14-TATA_SVRc", "inr14_tata", "inr14_tata_svrc"),
        element="Inr14",
        species="Homo sapiens",
        assay="cell-based HARPE (HeLa cells, TATA-driven context)",
        seq_length=14,
        tss_start=-5,
        tss_end=9,
        encoding="onehot",
        geo_accession="GSE314877",
        url=f"{_GSE314877_BASE}/GSE314877_SVR_py.tar.gz",
        filename="GSE314877_SVR_py.tar.gz",
        source_format="sklearn_joblib_tar",
        archive_member="GSE314877_Inr14-TATA_SVRc.SVR",
        paper=_PAPER_2026,
        doi=_DOI_2026,
        pmcid=_PMC_2026,
        description="Human Inr14 (-5 to +9, Inr+TCT) HeLa cell-based SVR model in TATA-driven context.",
        sha256=_SHA256_GSE314877_TAR,
    ),
    "human_inr14_only_svrb": ModelSpec(
        name="human_inr14_only_svrb",
        aliases=("Inr14-only_SVRb", "inr14_only", "inr14_only_svrb"),
        element="Inr14",
        species="Homo sapiens",
        assay="in vitro biochemical HARPE (Inr-only promoter context)",
        seq_length=14,
        tss_start=-5,
        tss_end=9,
        encoding="onehot",
        geo_accession="GSE314877",
        url=f"{_GSE314877_BASE}/GSE314877_SVR_py.tar.gz",
        filename="GSE314877_SVR_py.tar.gz",
        source_format="sklearn_joblib_tar",
        archive_member="GSE314877_Inr14-only_SVRb.SVR",
        paper=_PAPER_2026,
        doi=_DOI_2026,
        pmcid=_PMC_2026,
        description="Human Inr14 (-5 to +9) biochemical SVR model in Inr-only (TATA-less, DPR-less) context.",
        sha256=_SHA256_GSE314877_TAR,
    ),
}

_ALIAS_MAP: dict[str, str] = {}
for _name, _spec in MODELS.items():
    _ALIAS_MAP[_name.lower()] = _name
    for _alias in _spec.aliases:
        _ALIAS_MAP[_alias.lower()] = _name


def resolve_model_name(name: str) -> str:
    """Resolve a canonical model name or case-insensitive alias."""
    key = name.strip().lower()
    if key not in _ALIAS_MAP:
        available = ", ".join(sorted(MODELS))
        raise KeyError(f"Unknown model {name!r}. Available models: {available}")
    return _ALIAS_MAP[key]


def get_model_spec(name: str) -> ModelSpec:
    """Return the :class:`ModelSpec` for a canonical name or alias."""
    return MODELS[resolve_model_name(name)]


def list_models() -> list[ModelSpec]:
    """Return all registered official HARPE-SVR model specifications."""
    return list(MODELS.values())
