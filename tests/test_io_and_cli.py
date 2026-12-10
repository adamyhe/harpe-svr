"""Tests for serialization and CLI commands."""

from __future__ import annotations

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
    assert "numpy" in r_bench.output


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
        res.model.predict(seqs[:10], backend="numpy", dtype="float32"),
        atol=1e-5,
    )
