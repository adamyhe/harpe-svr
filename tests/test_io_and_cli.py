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


def test_cli_genomics_and_plotting(tmp_path: Path) -> None:
    import xml.etree.ElementTree as ET

    from harpe_svr import HarpeSVR, encode_uint8, genomic_tss_window, reverse_complement

    tata_seq = "GTATAAAAGGCG"
    inr_seq = "CCAGTCAGTC"
    tata_codes, _ = encode_uint8([tata_seq], expected_length=12)
    inr_codes, _ = encode_uint8([inr_seq], expected_length=10)

    tata_path = tmp_path / "tata.npz"
    inr_path = tmp_path / "inr.npz"
    HarpeSVR(
        name="tata_test",
        encoding="onehot",
        seq_length=12,
        gamma=0.25,
        intercept=0.0,
        sv_codes=tata_codes,
        dual_coef=np.array([2.0], dtype=np.float64),
        tss_start=-32,
        tss_end=-21,
    ).save(tata_path)
    HarpeSVR(
        name="inr_test",
        encoding="onehot",
        seq_length=10,
        gamma=0.25,
        intercept=0.0,
        sv_codes=inr_codes,
        dual_coef=np.array([2.0], dtype=np.float64),
        tss_start=-4,
        tss_end=6,
    ).save(inr_path)

    # Plant '+' promoter at TSS=60 and '-' promoter at TSS=150
    buf = list("C" * 220)
    buf[60 - 32 : 60 - 20] = list(tata_seq)
    buf[60 - 4 : 60 + 6] = list(inr_seq)
    ws_t, we_t = genomic_tss_window(150, -32, -21, "-")
    ws_i, we_i = genomic_tss_window(150, -4, 6, "-")
    buf[ws_t:we_t] = list(reverse_complement(tata_seq))
    buf[ws_i:we_i] = list(reverse_complement(inr_seq))
    chrom_seq = "".join(buf)

    fa_path = tmp_path / "genome.fa"
    fa_path.write_text(f">chr1\n{chrom_seq}\n", encoding="utf-8")
    bed_path = tmp_path / "tss.bed"
    bed_path.write_text(
        "chr1\t60\t61\tgene_plus\t0\t+\nchr1\t150\t151\tgene_minus\t0\t-\n",
        encoding="utf-8",
    )
    vcf_path = tmp_path / "vars.vcf"
    vcf_path.write_text(
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        f"chr1\t31\trs1\t{chrom_seq[30]}\tG\t.\tPASS\t.\n",
        encoding="utf-8",
    )

    runner = CliRunner()

    # 1. promoters --bed --fasta
    r_prom_bed = runner.invoke(
        main,
        [
            "promoters",
            "--bed",
            str(bed_path),
            "--fasta",
            str(fa_path),
            "-m",
            str(tata_path),
            "-m",
            str(inr_path),
            "--round",
            "3",
        ],
    )
    assert r_prom_bed.exit_code == 0, r_prom_bed.output
    p_lines = r_prom_bed.output.strip().splitlines()
    assert len(p_lines) == 3
    assert p_lines[0].startswith("chrom\tstart\tend\tname\tscore\tstrand\t")
    assert p_lines[1].endswith("\t2.000\t2.000")
    assert p_lines[2].endswith("\t2.000\t2.000")

    # promoters validation errors
    assert runner.invoke(main, ["promoters", "--bed", str(bed_path), "-m", str(tata_path)]).exit_code != 0
    assert runner.invoke(main, ["promoters", "-m", str(tata_path)]).exit_code != 0

    # 2. variants --vcf --bed --fasta --explain-out
    vcf_attr = tmp_path / "vcf_attr.npz"
    r_vcf = runner.invoke(
        main,
        [
            "variants",
            "-m",
            str(tata_path),
            "--vcf",
            str(vcf_path),
            "--bed",
            str(bed_path),
            "--fasta",
            str(fa_path),
            "--explain-out",
            str(vcf_attr),
        ],
    )
    assert r_vcf.exit_code == 0, r_vcf.output
    v_lines = r_vcf.output.strip().splitlines()
    assert len(v_lines) == 2
    assert v_lines[0].startswith("chrom\tpos\tvar_id\tref\talt\ttss_name\t")
    assert "rs1" in v_lines[1] and "gene_plus" in v_lines[1]
    v_npz = np.load(vcf_attr)
    assert v_npz["attributions"].shape == (1, 4, 12)
    assert list(v_npz["var_id"]) == ["rs1"]

    # variants validation errors
    assert runner.invoke(main, ["variants", "-m", str(tata_path), "--vcf", str(vcf_path)]).exit_code != 0

    # 3. scan-promoters with --flex, --weight, --strand both, --top-k
    r_sp = runner.invoke(
        main,
        [
            "scan-promoters",
            "-i",
            str(fa_path),
            "-m",
            str(tata_path),
            "-m",
            str(inr_path),
            "--weight",
            f"{tata_path}=1.5",
            "--flex",
            f"{tata_path}=2",
            "--strand",
            "both",
            "--top-k",
            "2",
        ],
    )
    assert r_sp.exit_code == 0, r_sp.output
    sp_lines = [line.split("\t") for line in r_sp.output.strip().splitlines()]
    assert len(sp_lines) == 3
    assert sp_lines[0][:4] == ["seq_id", "tss_pos", "strand", "composite_score"]
    top_hits = {(int(r[1]), r[2]) for r in sp_lines[1:]}
    assert top_hits == {(60, "+"), (150, "-")}

    # scan-promoters bad --flex / --weight
    assert (
        runner.invoke(
            main,
            ["scan-promoters", "-i", str(fa_path), "-m", str(tata_path), "--flex", "badformat"],
        ).exit_code
        != 0
    )
    assert (
        runner.invoke(
            main,
            ["scan-promoters", "-i", str(fa_path), "-m", str(tata_path), "--weight", "unknown=1.0"],
        ).exit_code
        != 0
    )

    # 4. explain --plot and ism --plot (zero-dependency SVG)
    seq_fa = tmp_path / "tata_seqs.fa"
    seq_fa.write_text(f">q0\n{tata_seq}\n>q1\nAAAAAAAAAAAA\n", encoding="utf-8")
    logo_svg = tmp_path / "logo.svg"
    ism_svg = tmp_path / "ism.svg"
    both_npz = tmp_path / "both.npz"
    r_exp_plot = runner.invoke(
        main,
        [
            "explain",
            "-m",
            str(tata_path),
            "-i",
            str(seq_fa),
            "--mode",
            "both",
            "-o",
            str(both_npz),
            "--plot",
            str(logo_svg),
            "--plot-index",
            "0",
        ],
    )
    assert r_exp_plot.exit_code == 0, r_exp_plot.output
    assert logo_svg.is_file()
    ET.fromstring(logo_svg.read_text(encoding="utf-8"))

    r_ism_plot = runner.invoke(
        main,
        [
            "ism",
            "-m",
            str(tata_path),
            "-i",
            str(seq_fa),
            "--plot",
            str(ism_svg),
            "--plot-index",
            "1",
        ],
    )
    assert r_ism_plot.exit_code == 0, r_ism_plot.output
    assert ism_svg.is_file()
    ET.fromstring(ism_svg.read_text(encoding="utf-8"))

    # Out-of-range --plot-index fails cleanly
    assert (
        runner.invoke(
            main,
            ["ism", "-m", str(tata_path), "-i", str(seq_fa), "--plot", str(ism_svg), "--plot-index", "5"],
        ).exit_code
        != 0
    )


def test_io_errors_and_cli_audit_upgrades(tmp_path: Path) -> None:
    import json

    import pytest

    from harpe_svr import HarpeSVR, encode_uint8, load_model, load_npz

    # 1. load_model raises FileNotFoundError (not KeyError) for nonexistent file paths
    with pytest.raises(FileNotFoundError, match="Model file not found"):
        load_model(tmp_path / "missing.npz")
    with pytest.raises(FileNotFoundError, match="Model file not found"):
        load_model("./does_not_exist.npz")
    with pytest.raises(KeyError, match="Unknown model"):
        load_model("not_a_real_model_alias")

    # 2. load_npz rejects future format_version
    future_npz = tmp_path / "future.npz"
    np.savez_compressed(
        future_npz,
        sv_codes=np.zeros((1, 4), dtype=np.uint8),
        dual_coef=np.ones(1, dtype=np.float64),
        metadata_json=np.array(
            json.dumps(
                {
                    "format_version": 99,
                    "encoding": "onehot",
                    "seq_length": 4,
                    "intercept": 0.0,
                    "gamma": 0.1,
                }
            )
        ),
    )
    with pytest.raises(ValueError, match="format_version=99"):
        load_npz(future_npz)

    # 3. CLI multi-model variants --vcf with --lut, --explain-mode both, --indel-anchor tss,
    #    and default allow_ambiguous=True on N-containing promoter windows
    tata_codes, _ = encode_uint8(["GTATAAAAGGCG"], expected_length=12)
    inr_codes, _ = encode_uint8(["CCAGTCAGTC"], expected_length=10)
    tata_path = tmp_path / "tata.npz"
    inr_path = tmp_path / "inr.npz"
    HarpeSVR(
        name="tata_m",
        encoding="onehot",
        seq_length=12,
        gamma=0.25,
        intercept=0.0,
        sv_codes=tata_codes,
        dual_coef=np.array([2.0], dtype=np.float64),
        tss_start=-32,
        tss_end=-21,
    ).save(tata_path)
    HarpeSVR(
        name="inr_m",
        encoding="onehot",
        seq_length=10,
        gamma=0.25,
        intercept=0.0,
        sv_codes=inr_codes,
        dual_coef=np.array([2.0], dtype=np.float64),
        tss_start=-4,
        tss_end=6,
    ).save(inr_path)

    buf = list("C" * 160)
    buf[48:60] = list("GTATAAAAGGCG")
    buf[76:86] = list("CCAGTCAGTC")
    chrom1 = "".join(buf)
    chrom2 = "C" * 48 + "GTATANAAGGCG" + "C" * 100
    fa_path = tmp_path / "ref.fa"
    fa_path.write_text(f">chr1\n{chrom1}\n>chr2\n{chrom2}\n", encoding="utf-8")
    bed_path = tmp_path / "tss.bed"
    bed_path.write_text(
        "chr1\t80\t81\tg1\t0\t+\nchr2\t80\t81\tg_amb\t0\t+\nchr1\t5\t6\tg_oob\t0\t+\n",
        encoding="utf-8",
    )
    vcf_path = tmp_path / "vars.vcf"
    vcf_path.write_text(
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        f"chr1\t51\tv_tata\t{chrom1[50]}\tC\t.\tPASS\t.\n"
        f"chr1\t78\tv_inr\t{chrom1[77]}\tG\t.\tPASS\t.\n"
        f"chr2\t51\tv_amb\t{chrom2[50]}\tC\t.\tPASS\t.\n",
        encoding="utf-8",
    )

    runner = CliRunner()
    # promoters --bed defaults allow_ambiguous=True (handles g_amb and g_oob cleanly)
    r_bed = runner.invoke(
        main,
        ["promoters", "--bed", str(bed_path), "--fasta", str(fa_path), "-m", str(tata_path)],
    )
    assert r_bed.exit_code == 0, r_bed.output
    assert "NaN" in r_bed.output

    # Duplicate -m rejected cleanly
    r_dup = runner.invoke(
        main,
        [
            "promoters",
            "--bed",
            str(bed_path),
            "--fasta",
            str(fa_path),
            "-m",
            str(tata_path),
            "-m",
            str(tata_path),
        ],
    )
    assert r_dup.exit_code != 0 and "Duplicate" in r_dup.output

    # Multi-model variants --vcf with --explain-mode both + --indel-anchor tss + N-window
    multi_npz = tmp_path / "multi_attr.npz"
    r_mvcf = runner.invoke(
        main,
        [
            "variants",
            "-m",
            str(tata_path),
            "-m",
            str(inr_path),
            "--vcf",
            str(vcf_path),
            "--bed",
            str(bed_path),
            "--fasta",
            str(fa_path),
            "--indel-anchor",
            "tss",
            "--explain-mode",
            "both",
            "--explain-out",
            str(multi_npz),
        ],
    )
    assert r_mvcf.exit_code == 0, r_mvcf.output
    mv_lines = r_mvcf.output.strip().splitlines()
    assert mv_lines[0].startswith("model\tchrom\tpos\t")
    assert len(mv_lines) == 4  # header + v_tata + v_amb + v_inr
    loaded_m = np.load(multi_npz)
    assert f"{tata_path}__importance" in loaded_m
    assert f"{inr_path}__hypothetical" in loaded_m

    # explain & ism with --allow-ambiguous and --batch-size
    amb_tsv = tmp_path / "amb.tsv"
    amb_tsv.write_text("sequence\nCCAGTCAGTC\nCCAGNCAGTC\n", encoding="utf-8")
    r_exp = runner.invoke(
        main,
        ["explain", "-m", str(inr_path), "-i", str(amb_tsv), "--allow-ambiguous", "--batch-size", "1"],
    )
    assert r_exp.exit_code == 0, r_exp.output
    r_ism = runner.invoke(
        main,
        ["ism", "-m", str(inr_path), "-i", str(amb_tsv), "--allow-ambiguous", "--batch-size", "1"],
    )
    assert r_ism.exit_code == 0, r_ism.output

    # Ragged TSV produces clean ClickException
    rag_tsv = tmp_path / "ragged.tsv"
    rag_tsv.write_text("id\tsequence\ns1\n", encoding="utf-8")
    r_rag = runner.invoke(main, ["ism", "-m", str(inr_path), "-i", str(rag_tsv)])
    assert r_rag.exit_code != 0 and "column" in r_rag.output.lower()
