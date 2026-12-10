"""Tests for serialization and CLI commands."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
from click.testing import CliRunner

from harpe_svr.cli import main
from harpe_svr.encoding import decode_uint8
from harpe_svr.model import HarpeSVR
from harpe_svr.training import train_svr


def test_cli_list() -> None:
    runner = CliRunner()
    res = runner.invoke(main, ["list"])
    assert res.exit_code == 0
    assert "human_dpr_svrb" in res.output
    assert "human_tata" in res.output
    assert "drosophila_dpr" in res.output
    assert "human_inr14_dpr_svrc" in res.output


def test_cli_train_score_scan_promoters_benchmark(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    codes = rng.integers(0, 4, size=(200, 10), dtype=np.uint8)
    seqs = decode_uint8(codes)
    scores = 2.0 * (codes[:, 4] == 0) + 1.0 * (codes[:, 3] == 1) + rng.normal(0, 0.1, size=200)

    train_tsv = tmp_path / "train.tsv"
    with train_tsv.open("w", encoding="utf-8") as fh:
        fh.write("sequence\tscore\n")
        for s, y in zip(seqs, scores):
            fh.write(f"{s}\t{y:.6f}\n")

    model_path = tmp_path / "model.npz"
    runner = CliRunner()

    # 1. train
    r_train = runner.invoke(
        main,
        [
            "train",
            "-i",
            str(train_tsv),
            "-o",
            str(model_path),
            "--backend",
            "nystrom",
            "--n-landmarks",
            "80",
            "--tss-start",
            "-4",
            "--tss-end",
            "6",
        ],
    )
    assert r_train.exit_code == 0, r_train.output
    assert model_path.exists()

    # 2. score (headered TSV)
    scored_tsv = tmp_path / "scored.tsv"
    r_score = runner.invoke(
        main,
        ["score", "-m", str(model_path), "-i", str(train_tsv), "-o", str(scored_tsv), "--round", "2"],
    )
    assert r_score.exit_code == 0, r_score.output
    lines = scored_tsv.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == "sequence\tscore\tSVR_score"
    assert len(lines) == 201

    # 3. scan FASTA
    fasta = tmp_path / "test.fa"
    fasta.write_text(">seq1\nACGTACGTACGTACGTACGTNNACGTACGTACGT\n", encoding="utf-8")
    scan_out = tmp_path / "scan.tsv"
    r_scan = runner.invoke(
        main,
        ["scan", "-m", str(model_path), "-i", str(fasta), "-o", str(scan_out), "--strand", "both"],
    )
    assert r_scan.exit_code == 0, r_scan.output
    scan_lines = scan_out.read_text(encoding="utf-8").strip().splitlines()
    assert scan_lines[0] == "seq_id\tstart\tend\tstrand\tSVR_score"
    assert len(scan_lines) > 5

    # 4. promoters
    prom_tsv = tmp_path / "prom.tsv"
    proms = decode_uint8(rng.integers(0, 4, size=(5, 40), dtype=np.uint8))
    prom_tsv.write_text("sequence\n" + "\n".join(proms) + "\n", encoding="utf-8")
    prom_out = tmp_path / "prom_out.tsv"
    r_prom = runner.invoke(
        main,
        [
            "promoters",
            "-i",
            str(prom_tsv),
            "-o",
            str(prom_out),
            "--tss-offset",
            "20",
            "-m",
            str(model_path),
        ],
    )
    assert r_prom.exit_code == 0, r_prom.output
    assert len(prom_out.read_text(encoding="utf-8").strip().splitlines()) == 6

    # 5. benchmark
    r_bench = runner.invoke(main, ["benchmark", "-m", str(model_path), "-n", "200"])
    assert r_bench.exit_code == 0, r_bench.output
    assert "numba" in r_bench.output

    # 6. explain (TSV and NPZ) & ism
    small_tsv = tmp_path / "small.tsv"
    small_tsv.write_text("sequence\n" + "\n".join(seqs[:4]) + "\n", encoding="utf-8")
    exp_npz = tmp_path / "exp.npz"
    r_exp_npz = runner.invoke(
        main,
        [
            "explain",
            "-m",
            str(model_path),
            "-i",
            str(small_tsv),
            "-o",
            str(exp_npz),
            "--reference",
            "dinuc_shuffle",
            "--n-shuffles",
            "4",
        ],
    )
    assert r_exp_npz.exit_code == 0, r_exp_npz.output
    loaded_exp = np.load(exp_npz)
    assert loaded_exp["attributions"].shape == (4, 4, 10)

    exp_tsv = tmp_path / "exp.tsv"
    r_exp_tsv = runner.invoke(
        main, ["explain", "-m", str(model_path), "-i", str(small_tsv), "-o", str(exp_tsv)]
    )
    assert r_exp_tsv.exit_code == 0, r_exp_tsv.output
    assert len(exp_tsv.read_text(encoding="utf-8").strip().splitlines()) == 4 * 10 + 1

    ism_tsv = tmp_path / "ism.tsv"
    r_ism = runner.invoke(
        main, ["ism", "-m", str(model_path), "-i", str(small_tsv), "-o", str(ism_tsv)]
    )
    assert r_ism.exit_code == 0, r_ism.output
    assert len(ism_tsv.read_text(encoding="utf-8").strip().splitlines()) == 4 * 10 + 1

    # 7. FASTA and gzipped FASTA inputs across score, promoters, scan, explain, and ism
    fa_gz = tmp_path / "seqs.fa.gz"
    with gzip.open(fa_gz, "wt", encoding="utf-8") as fh:
        for i, s in enumerate(seqs[:4]):
            # Multi-line wrapped FASTA record
            fh.write(f">rec{i} extra description\n{s[:5]}\n{s[5:]}\n")

    fa_scored = tmp_path / "fa_scored.tsv"
    r_fa_score = runner.invoke(
        main, ["score", "-m", str(model_path), "-i", str(fa_gz), "-o", str(fa_scored)]
    )
    assert r_fa_score.exit_code == 0, r_fa_score.output
    fa_lines = fa_scored.read_text(encoding="utf-8").strip().splitlines()
    assert fa_lines[0] == "seq_id\tsequence\tSVR_score"
    assert len(fa_lines) == 5
    assert fa_lines[1].startswith(f"rec0\t{seqs[0]}\t")

    fa_exp = tmp_path / "fa_exp.npz"
    r_fa_exp = runner.invoke(
        main, ["explain", "-m", str(model_path), "-i", str(fa_gz), "-o", str(fa_exp)]
    )
    assert r_fa_exp.exit_code == 0, r_fa_exp.output
    assert np.load(fa_exp)["attributions"].shape == (4, 4, 10)

    fa_ism = tmp_path / "fa_ism.npz"
    r_fa_ism = runner.invoke(
        main, ["ism", "-m", str(model_path), "-i", str(fa_gz), "-o", str(fa_ism)]
    )
    assert r_fa_ism.exit_code == 0, r_fa_ism.output
    assert np.load(fa_ism)["deltas"].shape == (4, 4, 10)

    prom_fa_gz = tmp_path / "prom.fa.gz"
    with gzip.open(prom_fa_gz, "wt", encoding="utf-8") as fh:
        for i, pseq in enumerate(proms):
            fh.write(f">p{i}\n{pseq}\n")
    r_fa_prom = runner.invoke(
        main,
        ["promoters", "-i", str(prom_fa_gz), "--tss-offset", "20", "-m", str(model_path)],
    )
    assert r_fa_prom.exit_code == 0, r_fa_prom.output
    assert len(r_fa_prom.output.strip().splitlines()) == 6

    scan_fa_gz = tmp_path / "scan.fa.gz"
    with gzip.open(scan_fa_gz, "wt", encoding="utf-8") as fh:
        fh.write(">chr1\nACGTACGTACGTACGTACGT\n")
    r_fa_scan = runner.invoke(main, ["scan", "-m", str(model_path), "-i", str(scan_fa_gz)])
    assert r_fa_scan.exit_code == 0, r_fa_scan.output
    assert len(r_fa_scan.output.strip().splitlines()) == 12


def test_save_and_load_with_lut(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    seqs = decode_uint8(rng.integers(0, 4, size=(100, 6), dtype=np.uint8))
    y = rng.normal(size=100)
    res = train_svr(seqs, y, backend="nystrom", n_landmarks=40)
    res.model.build_lut(dtype="float32")
    out = res.model.save(tmp_path / "with_lut.npz", include_lut=True)
    loaded = HarpeSVR.load(out)
    assert loaded.has_lut
    np.testing.assert_allclose(
        loaded.predict(seqs[:10], backend="lut", dtype="float32"),
        res.model.predict(seqs[:10], backend="numba", dtype="float32"),
        atol=1e-5,
    )


def test_from_sklearn_svr_disambiguation_sparse_and_device_arrays() -> None:
    from scipy.sparse import csr_matrix

    from harpe_svr.encoding import encode_features
    from harpe_svr.io import from_sklearn_svr

    rng = np.random.default_rng(3)
    # n_feat = 40 is BOTH 4*10 (onehot) and 3*13 + 1 (r_treatment)!
    codes_oh = rng.integers(0, 4, size=(30, 10), dtype=np.uint8)
    codes_rt = rng.integers(0, 4, size=(30, 13), dtype=np.uint8)

    class _FakeDeviceArray:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def __array__(self, *args, **kwargs):
            raise TypeError("Implicit conversion to a NumPy array is not allowed")

        def get(self) -> np.ndarray:
            return self._arr

    class _FakeCuMLSVR:
        kernel = "rbf"
        gamma = 0.1
        C = 10.0
        epsilon = 0.5

        def __init__(self, sv, coef, b) -> None:
            self.support_vectors_ = sv
            self.dual_coef_ = coef
            self.intercept_ = b

    est_oh = _FakeCuMLSVR(
        _FakeDeviceArray(encode_features(codes_oh, "onehot", np.float32)),
        _FakeDeviceArray(rng.normal(size=(1, 30))),
        _FakeDeviceArray(np.array([0.5])),
    )
    m_oh = from_sklearn_svr(est_oh)
    assert m_oh.encoding == "onehot" and m_oh.seq_length == 10
    np.testing.assert_array_equal(m_oh.sv_codes, codes_oh)

    est_rt = _FakeCuMLSVR(
        csr_matrix(encode_features(codes_rt, "r_treatment", np.float64)),
        rng.normal(size=(1, 30)),
        np.array([0.2]),
    )
    m_rt = from_sklearn_svr(est_rt)
    assert m_rt.encoding == "r_treatment" and m_rt.seq_length == 13
    np.testing.assert_array_equal(m_rt.sv_codes, codes_rt)


def test_registry_models_have_valid_sha256_hashes() -> None:
    from harpe_svr.registry import MODELS

    assert len(MODELS) == 11
    for spec in MODELS.values():
        assert spec.sha256 is not None
        assert len(spec.sha256) == 64
        int(spec.sha256, 16)
