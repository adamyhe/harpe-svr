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


def test_cli_info_streaming_formats_variants_and_grid_search(tmp_path: Path) -> None:
    import json

    rng = np.random.default_rng(19)
    codes = rng.integers(0, 4, size=(120, 6), dtype=np.uint8)
    seqs = decode_uint8(codes)
    scores = 1.5 * (codes[:, 2] == 0) - 0.8 * (codes[:, 4] == 3) + rng.normal(0, 0.1, size=120)

    train_tsv = tmp_path / "train_blanks.tsv"
    with train_tsv.open("w", encoding="utf-8") as fh:
        fh.write("sequence\tscore\n")
        for s, y in zip(seqs, scores):
            fh.write(f"{s}\t{y:.6f}\n")
        fh.write("\n\t\n")  # trailing blank lines must be skipped safely

    model_path = tmp_path / "tuned.npz"
    runner = CliRunner()

    # 1. train with --grid-search and blank lines
    r_gs = runner.invoke(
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
            "40",
            "--grid-search",
            "--gammas",
            "0.1,0.2",
            "--alphas",
            "0.5,1.0",
            "--val-fraction",
            "0.2",
            "--tss-start",
            "-2",
            "--tss-end",
            "4",
        ],
    )
    assert r_gs.exit_code == 0, r_gs.output
    assert "Grid search evaluated 4 configurations" in r_gs.output

    # 2. info (text & --json)
    r_info = runner.invoke(main, ["info", str(model_path)])
    assert r_info.exit_code == 0, r_info.output
    assert "Sequence length:  6 nt" in r_info.output
    r_info_json = runner.invoke(main, ["info", str(model_path), "--json"])
    assert r_info_json.exit_code == 0, r_info_json.output
    parsed = json.loads(r_info_json.output)
    assert parsed["seq_length"] == 6 and parsed["encoding"] == "onehot"

    # 3. score streaming from stdin (-i -) to .gz output with --lut and --chunk-size
    stdin_fa = "".join(f">s{i}\n{s}\n" for i, s in enumerate(seqs[:25]))
    scored_gz = tmp_path / "scored.tsv.gz"
    r_stdin = runner.invoke(
        main,
        ["score", "-m", str(model_path), "-i", "-", "-o", str(scored_gz), "--chunk-size", "7", "--lut"],
        input=stdin_fa,
    )
    assert r_stdin.exit_code == 0, r_stdin.output
    with gzip.open(scored_gz, "rt", encoding="utf-8") as fh:
        gz_lines = fh.read().strip().splitlines()
    assert gz_lines[0] == "seq_id\tsequence\tSVR_score"
    assert len(gz_lines) == 26
    assert gz_lines[1].startswith(f"s0\t{seqs[0]}\t")

    # 4. promoters with --round and --lut
    prom_tsv = tmp_path / "prom6.tsv"
    proms = decode_uint8(rng.integers(0, 4, size=(4, 20), dtype=np.uint8))
    prom_tsv.write_text("sequence\n" + "\n".join(proms) + "\n", encoding="utf-8")
    r_prom = runner.invoke(
        main,
        [
            "promoters",
            "-i",
            str(prom_tsv),
            "--tss-offset",
            "10",
            "-m",
            str(model_path),
            "--round",
            "2",
            "--lut",
        ],
    )
    assert r_prom.exit_code == 0, r_prom.output
    assert len(r_prom.output.strip().splitlines()) == 5

    # 5. scan BED6, bedGraph, --top-k, --lut, and input validation
    fa = tmp_path / "chr.fa"
    fa.write_text(">chr1\nACGTACGTACGTACGTACGT\n", encoding="utf-8")
    r_bed = runner.invoke(
        main,
        ["scan", "-m", str(model_path), "-i", str(fa), "--strand", "both", "--format", "bed", "--top-k", "3", "--lut"],
    )
    assert r_bed.exit_code == 0, r_bed.output
    bed_rows = [line.split("\t") for line in r_bed.output.strip().splitlines()]
    assert len(bed_rows) == 3
    assert all(len(r) == 6 and r[0] == "chr1" and r[5] in ("+", "-") for r in bed_rows)

    r_bg = runner.invoke(
        main, ["scan", "-m", str(model_path), "-i", str(fa), "--strand", "+", "--format", "bedgraph"]
    )
    assert r_bg.exit_code == 0, r_bg.output
    assert all(len(line.split("\t")) == 4 for line in r_bg.output.strip().splitlines())

    r_bg_err = runner.invoke(
        main, ["scan", "-m", str(model_path), "-i", str(fa), "--strand", "both", "--format", "bedgraph"]
    )
    assert r_bg_err.exit_code != 0

    non_fa = tmp_path / "not_fasta.txt"
    non_fa.write_text("ACGTACGTACGT\n", encoding="utf-8")
    r_non_fa = runner.invoke(main, ["scan", "-m", str(model_path), "-i", str(non_fa)])
    assert r_non_fa.exit_code != 0

    # 6. variants (paired TSV + --explain-out, and broadcast --wt with FASTA)
    var_tsv = tmp_path / "vars.tsv"
    var_tsv.write_text(
        "seq_id\twt\talt\n"
        f"v1\t{seqs[0]}\t{seqs[1]}\n"
        f"v2\t{seqs[2]}\t{seqs[2]}\n",
        encoding="utf-8",
    )
    var_attr = tmp_path / "var_attr.npz"
    var_out = tmp_path / "var_scores.tsv"
    r_var = runner.invoke(
        main,
        ["variants", "-m", str(model_path), "-i", str(var_tsv), "-o", str(var_out), "--explain-out", str(var_attr)],
    )
    assert r_var.exit_code == 0, r_var.output
    v_lines = var_out.read_text(encoding="utf-8").strip().splitlines()
    assert v_lines[0] == "seq_id\twt\talt\twt_score\talt_score\tdelta_score"
    assert len(v_lines) == 3
    loaded_v = np.load(var_attr)
    assert loaded_v["attributions"].shape == (2, 4, 6)
    assert list(loaded_v["seq_ids"]) == ["v1", "v2"]

    alt_fa = tmp_path / "alts.fa"
    alt_fa.write_text(f">m1\n{seqs[1]}\n>m2\n{seqs[2]}\n", encoding="utf-8")
    r_var_wt = runner.invoke(
        main, ["variants", "-m", str(model_path), "-i", str(alt_fa), "--wt", seqs[0]]
    )
    assert r_var_wt.exit_code == 0, r_var_wt.output
    assert len(r_var_wt.output.strip().splitlines()) == 3

    # 7. explain --mode both, --reference <file> --reference-mode broadcast, and FASTA seq_id preservation
    ref_fa = tmp_path / "refs.fa"
    ref_fa.write_text(f">r1\n{seqs[3]}\n>r2\n{seqs[4]}\n", encoding="utf-8")
    modisco_npz = tmp_path / "modisco.npz"
    r_both = runner.invoke(
        main,
        [
            "explain",
            "-m",
            str(model_path),
            "-i",
            str(alt_fa),
            "--mode",
            "both",
            "--reference",
            str(ref_fa),
            "--reference-mode",
            "broadcast",
            "-o",
            str(modisco_npz),
        ],
    )
    assert r_both.exit_code == 0, r_both.output
    m_npz = np.load(modisco_npz)
    assert m_npz["importance"].shape == (2, 4, 6)
    assert m_npz["hypothetical"].shape == (2, 4, 6)
    assert m_npz["onehot"].shape == (2, 4, 6)
    assert list(m_npz["seq_ids"]) == ["m1", "m2"]

    # FASTA seq_id preserved in explain & ism TSV output
    r_exp_fa = runner.invoke(main, ["explain", "-m", str(model_path), "-i", str(alt_fa)])
    assert r_exp_fa.exit_code == 0, r_exp_fa.output
    assert r_exp_fa.output.splitlines()[0].startswith("seq_id\t")
    assert r_exp_fa.output.splitlines()[1].startswith("m1\t")

    r_ism_fa = runner.invoke(main, ["ism", "-m", str(model_path), "-i", str(alt_fa)])
    assert r_ism_fa.exit_code == 0, r_ism_fa.output
    assert r_ism_fa.output.splitlines()[0].startswith("seq_id\t")
    assert r_ism_fa.output.splitlines()[1].startswith("m1\t")

    # 8. benchmark --lut --explain --ism
    r_bench = runner.invoke(
        main, ["benchmark", "-m", str(model_path), "-n", "100", "--lut", "--explain", "--ism"]
    )
    assert r_bench.exit_code == 0, r_bench.output
    assert "lut" in r_bench.output and "Explain benchmark" in r_bench.output and "ISM benchmark" in r_bench.output
