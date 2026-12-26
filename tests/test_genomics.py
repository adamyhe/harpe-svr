"""Tests for genomic coordinate workflows (GenomeFasta, TSS BED, VCF, scan_promoters)."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest

from harpe_svr import (
    GenomeFasta,
    HarpeSVR,
    encode_uint8,
    extract_tss_window,
    genomic_tss_window,
    iter_scan_promoters,
    read_tss_bed,
    reverse_complement,
    scan_promoters,
    score_promoters,
    score_tss_bed,
    score_vcf,
)


def _make_motif_model(
    name: str,
    consensus: str,
    tss_start: int,
    tss_end: int,
) -> HarpeSVR:
    codes, _ = encode_uint8([consensus], expected_length=len(consensus))
    return HarpeSVR(
        name=name,
        encoding="onehot",
        seq_length=len(consensus),
        gamma=0.25,
        intercept=0.0,
        sv_codes=codes,
        dual_coef=np.array([2.0], dtype=np.float64),
        tss_start=tss_start,
        tss_end=tss_end,
    )


def test_genome_fasta_plain_gz_dict_and_strand(tmp_path: Path) -> None:
    seq1 = "AACCGGTTACGTACGTACGT"
    seq2 = "TTTTCCCCAAAAGGGG"
    fa_plain = tmp_path / "ref.fa"
    fa_plain.write_text(f">chr1 desc\n{seq1[:10]}\n{seq1[10:]}\n>chr2\n{seq2}\n", encoding="utf-8")

    fa_gz = tmp_path / "ref.fa.gz"
    with gzip.open(fa_gz, "wt", encoding="utf-8") as fh:
        fh.write(f">chr1\n{seq1}\n>chr2\n{seq2}\n")

    sources = [fa_plain, fa_gz, {"chr1": seq1, "chr2": seq2}]
    for src in sources:
        with GenomeFasta(src) as fa:
            assert "chr1" in fa and "chr2" in fa
            assert fa.chrom_lengths["chr1"] == len(seq1)
            assert fa.fetch("chr1", 2, 10, "+") == seq1[2:10]
            assert fa.fetch("chr1", 2, 10, "-") == reverse_complement(seq1[2:10])
            assert fa.fetch("chr2", -2, 4, "+", allow_oob=True) == "NN" + seq2[:4]
            assert fa.fetch("chr2", len(seq2) - 3, len(seq2) + 2, "+", allow_oob=True) == (
                seq2[-3:] + "NN"
            )
            assert fa.fetch("chr2", -2, 4, "-", allow_oob=True) == reverse_complement(
                "NN" + seq2[:4]
            )
            with pytest.raises(ValueError, match="out of bounds"):
                fa.fetch("chr2", -1, 4, "+", allow_oob=False)
            with pytest.raises(KeyError, match="not found"):
                fa.fetch("chrMissing", 0, 5)


def test_genomic_tss_window_matches_extract_tss_window() -> None:
    rng = np.random.default_rng(7)
    alphabet = np.array(list("ACGT"))
    chrom_seq = "".join(alphabet[rng.integers(0, 4, size=240)])
    fa = GenomeFasta({"chr1": chrom_seq})

    windows = [
        (-32, -21),  # TATA (12 bp)
        (-4, 6),  # Inr10 (10 bp)
        (-5, 9),  # Inr14 (14 bp)
        (17, 35),  # DPR (19 bp)
        (1, 1),  # +1 TSS single base
    ]
    tss_plus = 90
    tss_minus = 140
    # Promoter string centered on tss_minus (index 60 corresponds to genomic tss_minus on '-' strand)
    rc_prom = reverse_complement(chrom_seq[tss_minus - 60 : tss_minus + 61])

    for tss_start, tss_end in windows:
        ws_p, we_p = genomic_tss_window(tss_plus, tss_start, tss_end, "+")
        assert fa.fetch("chr1", ws_p, we_p, "+") == extract_tss_window(
            chrom_seq, tss_start, tss_end, tss_plus
        )

        ws_m, we_m = genomic_tss_window(tss_minus, tss_start, tss_end, "-")
        assert fa.fetch("chr1", ws_m, we_m, "-") == extract_tss_window(
            rc_prom, tss_start, tss_end, 60
        )


def test_score_tss_bed_plus_minus_gz_and_oob(tmp_path: Path) -> None:
    rng = np.random.default_rng(13)
    alphabet = np.array(list("ACGT"))
    chrom_seq = "".join(alphabet[rng.integers(0, 4, size=220)])
    fa_path = tmp_path / "genome.fa"
    fa_path.write_text(f">chr1\n{chrom_seq}\n", encoding="utf-8")

    tata = _make_motif_model("tata", "GTATAAAAGGCG", -32, -21)
    inr = _make_motif_model("inr", "CCAGTCAGTC", -4, 6)
    dpr = _make_motif_model("dpr", "CCCTATCGTGTAAACTATA", 17, 35)
    models = {"tata": tata, "inr": inr, "dpr": dpr}

    # Include: 1-bp '+' TSS, multi-bp '+' gene (TSS=start), 1-bp '-' TSS, multi-bp '-' gene (TSS=end-1)
    bed_content = (
        "# comment header\n"
        "chr1\t80\t81\tp1\t0\t+\n"
        "chr1\t95\t120\tp2\t10\t+\n"
        "chr1\t130\t131\tm1\t0\t-\n"
        "chr1\t110\t145\tm2\t20\t-\n"
    )
    bed_gz = tmp_path / "tss.bed.gz"
    with gzip.open(bed_gz, "wt", encoding="utf-8") as fh:
        fh.write(bed_content)

    records, scored = score_tss_bed(bed_gz, fa_path, models, dtype=np.float64)
    assert len(records) == 4
    assert [r.tss for r in records] == [80, 95, 130, 144]

    # Compare directly against score_promoters on oriented 101-bp promoter windows (tss_offset=50)
    proms = [
        chrom_seq[80 - 50 : 80 + 51],
        chrom_seq[95 - 50 : 95 + 51],
        reverse_complement(chrom_seq[130 - 50 : 130 + 51]),
        reverse_complement(chrom_seq[144 - 50 : 144 + 51]),
    ]
    expected = score_promoters(proms, tss_offset=50, models=models, dtype=np.float64)
    for k in models:
        np.testing.assert_allclose(scored[k], expected[k], rtol=0, atol=1e-12)

    # Out-of-bounds TSS near start of chromosome
    oob_bed = tmp_path / "oob.bed"
    oob_bed.write_text("chr1\t5\t6\tnear_edge\t0\t+\n", encoding="utf-8")
    _, oob_scores = score_tss_bed(oob_bed, fa_path, {"tata": tata}, allow_ambiguous=True)
    assert np.isnan(oob_scores["tata"][0])
    with pytest.raises(ValueError, match="out of bounds"):
        score_tss_bed(oob_bed, fa_path, {"tata": tata}, allow_ambiguous=False)

    assert len(read_tss_bed(bed_gz)) == 4


def test_score_vcf_snv_mnv_multiallelic_indels_and_explain(tmp_path: Path) -> None:
    # Build deterministic genome with known TATA windows for '+' TSS at 80 and '-' TSS at 140
    # '+' TATA (-32..-21): [48, 60)
    # '-' TATA (-32..-21): [140 - (-20) + 1, 140 - (-32) + 1) = [161, 173)
    chars = list("C" * 220)
    plus_tata = "GTATAAAAGGCG"
    minus_tata_oriented = "GTATAAAAGGCG"
    chars[48:60] = list(plus_tata)
    chars[60:64] = list("ACTG")  # downstream flanking for '+' deletion padding
    chars[161:173] = list(reverse_complement(minus_tata_oriented))
    chars[157:161] = list("TGCA")  # downstream flanking for '-' deletion padding (lower genomic coord)
    chrom_seq = "".join(chars)

    fa_path = tmp_path / "ref.fa"
    fa_path.write_text(f">chr1\n{chrom_seq}\n", encoding="utf-8")

    bed_path = tmp_path / "tss.bed"
    bed_path.write_text("chr1\t80\t81\tplus_gene\t0\t+\nchr1\t140\t141\tminus_gene\t0\t-\n", encoding="utf-8")

    tata = _make_motif_model("tata", "GTATAAAAGGCG", -32, -21)

    # VCF positions are 1-based!
    # 1) Multi-allelic SNV at genomic 0-based 50 (1-based 51, rel_pos -30 on '+'): REF='A', ALT='C,G'
    # 2) Boundary-overlapping MNV at 0-based [47, 50) (1-based 48): REF=chrom_seq[47:50]='CGT', ALT='AAA'
    # 3) 2-bp insertion inside '+' TATA at 0-based 52 (1-based 53): REF='A', ALT='ATT'
    # 4) 2-bp deletion inside '+' TATA at 0-based [52, 55) (1-based 53): REF='AAA', ALT='A'
    # 5) SNV inside '-' TATA at 0-based 170 (1-based 171): '+' pos 170 => '-' rel_pos = -(170-140) = -30
    # 6) 1-bp insertion inside '-' TATA at 0-based 165 (1-based 166)
    # 7) 2-bp deletion inside '-' TATA at 0-based [165, 168) (1-based 166)
    # 8) Non-overlapping SNV at 0-based 10 (1-based 11) -> skipped
    # 9) Symbolic <DEL> overlapping '+' TATA -> skipped
    vcf_lines = [
        "##fileformat=VCFv4.2",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
        f"chr1\t51\tv_snv_p\t{chrom_seq[50]}\tC,G\t.\tPASS\t.",
        f"chr1\t48\tv_mnv_p\t{chrom_seq[47:50]}\tAAA\t.\tPASS\t.",
        f"chr1\t53\tv_ins_p\t{chrom_seq[52]}\t{chrom_seq[52]}TT\t.\tPASS\t.",
        f"chr1\t53\tv_del_p\t{chrom_seq[52:55]}\t{chrom_seq[52]}\t.\tPASS\t.",
        f"chr1\t171\tv_snv_m\t{chrom_seq[170]}\tA\t.\tPASS\t.",
        f"chr1\t166\tv_ins_m\t{chrom_seq[165]}\t{chrom_seq[165]}G\t.\tPASS\t.",
        f"chr1\t166\tv_del_m\t{chrom_seq[165:168]}\t{chrom_seq[165]}\t.\tPASS\t.",
        f"chr1\t11\tv_outside\t{chrom_seq[10]}\tT\t.\tPASS\t.",
        f"chr1\t51\tv_sym\t{chrom_seq[50]}\t<DEL>\t.\tPASS\t.",
    ]
    vcf_gz = tmp_path / "vars.vcf.gz"
    with gzip.open(vcf_gz, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(vcf_lines) + "\n")

    results, attr = score_vcf(vcf_gz, bed_path, fa_path, tata, explain=True, dtype=np.float64)
    assert isinstance(attr, np.ndarray)
    # 2 alleles for v_snv_p + 1 mnv + 1 ins_p + 1 del_p + 1 snv_m + 1 ins_m + 1 del_m = 8
    assert len(results) == 8
    assert attr.shape == (8, 4, 12)

    by_key = {(r.var_id, r.alt): r for r in results}
    # Check '+' SNV
    r_snv_p = by_key[("v_snv_p", "C")]
    assert r_snv_p.tss_name == "plus_gene" and r_snv_p.strand == "+" and r_snv_p.rel_pos == -30
    assert r_snv_p.wt_seq == plus_tata
    assert r_snv_p.alt_seq == "GTCTAAAAGGCG"
    assert r_snv_p.delta_score < 0.0

    # Check '+' boundary MNV (replaces positions 48,49 with AA)
    r_mnv_p = by_key[("v_mnv_p", "AAA")]
    assert r_mnv_p.alt_seq == "AAATAAAAGGCG"

    # Check '+' insertion (inserts TT after idx 4 -> truncated to 12)
    r_ins_p = by_key[("v_ins_p", f"{chrom_seq[52]}TT")]
    assert len(r_ins_p.alt_seq) == 12
    assert r_ins_p.alt_seq == "GTATATTAAAGG"

    # Check '+' deletion (deletes 2 bp at [53,55), padded downstream with 'AC' from [60,62))
    r_del_p = by_key[("v_del_p", chrom_seq[52])]
    assert len(r_del_p.alt_seq) == 12
    assert r_del_p.alt_seq == "GTATAAGGCGAC"

    # Check '-' SNV: genomic 170 on '-' strand is idx 2 in minus_tata_oriented (rel_pos -30)
    r_snv_m = by_key[("v_snv_m", "A")]
    assert r_snv_m.tss_name == "minus_gene" and r_snv_m.strand == "-" and r_snv_m.rel_pos == -30
    assert r_snv_m.wt_seq == minus_tata_oriented
    assert r_snv_m.alt_seq == "GTTTAAAAGGCG"

    # Check '-' deletion padded from lower genomic coordinates (downstream on '-' strand)
    r_del_m = by_key[("v_del_m", chrom_seq[165])]
    assert len(r_del_m.alt_seq) == 12
    assert r_del_m.alt_seq.endswith(reverse_complement(chrom_seq[159:161]))

    # Exact DeepLIFT completeness for every scored variant (including indels and '-' strand)
    deltas = np.array([r.delta_score for r in results], dtype=np.float64)
    np.testing.assert_allclose(attr.sum(axis=(1, 2)), deltas, rtol=0, atol=1e-10)

    # REF mismatch check
    bad_vcf = tmp_path / "bad.vcf"
    bad_vcf.write_text("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\nchr1\t51\tbad\tT\tG\t.\tPASS\t.\n")
    with pytest.raises(ValueError, match="VCF REF mismatch"):
        score_vcf(bad_vcf, bed_path, fa_path, tata, check_ref=True)
    ok_res, _ = score_vcf(bad_vcf, bed_path, fa_path, tata, check_ref=False)
    assert len(ok_res) == 1

    # No-overlap VCF returns cleanly
    empty_vcf = tmp_path / "empty.vcf"
    empty_vcf.write_text(f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\nchr1\t10\tx\t{chrom_seq[9]}\tG\t.\tPASS\t.\n")
    empty_res, empty_attr = score_vcf(empty_vcf, bed_path, fa_path, tata, explain=True)
    assert empty_res == []
    assert isinstance(empty_attr, np.ndarray) and empty_attr.shape == (0, 4, 12)


def test_scan_promoters_composite_strands_weights_and_flexibility() -> None:
    tata_seq = "GTATAAAAGGCG"  # -32..-21 (12 bp)
    inr_seq = "CCAGTCAGTC"  # -4..+6 (10 bp)
    dpr_seq = "CCCTATCGTGTAAACTATA"  # +17..+35 (19 bp)

    tata = _make_motif_model("tata", tata_seq, -32, -21)
    inr = _make_motif_model("inr", inr_seq, -4, 6)
    dpr = _make_motif_model("dpr", dpr_seq, 17, 35)
    models = {"tata": tata, "inr": inr, "dpr": dpr}

    # Build a 260-bp background of 'G's (far from all consensuses), plant '+' promoter at TSS=60
    # and '-' promoter at TSS=180
    buf = list("G" * 260)

    def _plant_plus(tss: int, tata_shift: int = 0) -> None:
        buf[tss - 32 + tata_shift : tss - 20 + tata_shift] = list(tata_seq)
        buf[tss - 4 : tss + 6] = list(inr_seq)
        buf[tss + 16 : tss + 35] = list(dpr_seq)

    def _plant_minus(tss: int) -> None:
        for seq_s, (ts, te) in [(tata_seq, (-32, -21)), (inr_seq, (-4, 6)), (dpr_seq, (17, 35))]:
            ws, we = genomic_tss_window(tss, ts, te, "-")
            buf[ws:we] = list(reverse_complement(seq_s))

    _plant_plus(60)
    _plant_minus(180)
    dna = "".join(buf)

    res = scan_promoters(dna, models, strand="both", dtype=np.float64)
    plus = res["+"]
    minus = res["-"]
    assert isinstance(plus, dict) and isinstance(minus, dict)

    plus_pos = plus["tss_positions"]
    plus_comp = plus["composite"]
    plus_elems = plus["elements"]
    best_p_idx = int(np.argmax(plus_comp))
    assert int(plus_pos[best_p_idx]) == 60
    assert plus_elems["tata"][best_p_idx] == pytest.approx(2.0, abs=1e-12)
    assert plus_elems["inr"][best_p_idx] == pytest.approx(2.0, abs=1e-12)
    assert plus_elems["dpr"][best_p_idx] == pytest.approx(2.0, abs=1e-12)
    assert plus_comp[best_p_idx] == pytest.approx(6.0, abs=1e-12)

    minus_pos = minus["tss_positions"]
    minus_comp = minus["composite"]
    minus_elems = minus["elements"]
    best_m_idx = int(np.argmax(minus_comp))
    assert int(minus_pos[best_m_idx]) == 180
    assert minus_elems["tata"][best_m_idx] == pytest.approx(2.0, abs=1e-12)
    assert minus_elems["inr"][best_m_idx] == pytest.approx(2.0, abs=1e-12)
    assert minus_elems["dpr"][best_m_idx] == pytest.approx(2.0, abs=1e-12)
    assert minus_comp[best_m_idx] == pytest.approx(6.0, abs=1e-12)

    # Custom weights + stride=2
    res_w = scan_promoters(
        dna,
        models,
        weights={"tata": 2.0, "inr": 0.5, "dpr": 1.0},
        stride=2,
        strand="+",
        dtype=np.float64,
    )
    idx_60 = int(np.where(res_w["tss_positions"] == 60)[0][0])
    assert res_w["composite"][idx_60] == pytest.approx(2.0 * 2.0 + 0.5 * 2.0 + 1.0 * 2.0, abs=1e-12)

    # Spacing flexibility: shift TATA by +2 bp around TSS=60
    buf2 = list("G" * 160)
    buf2[60 - 30 : 60 - 18] = list(tata_seq)  # shifted +2 bp from -32..-21
    buf2[60 - 4 : 60 + 6] = list(inr_seq)
    buf2[60 + 16 : 60 + 35] = list(dpr_seq)
    dna_shifted = "".join(buf2)

    rigid = scan_promoters(dna_shifted, models, strand="+", dtype=np.float64)
    flex = scan_promoters(dna_shifted, models, flexibility={"tata": 2}, strand="+", dtype=np.float64)
    i60_r = int(np.where(rigid["tss_positions"] == 60)[0][0])
    i60_f = int(np.where(flex["tss_positions"] == 60)[0][0])
    assert rigid["elements"]["tata"][i60_r] < 1.9
    assert flex["elements"]["tata"][i60_f] == pytest.approx(2.0, abs=1e-12)
    assert flex["composite"][i60_f] == pytest.approx(6.0, abs=1e-12)

    # Sequence shorter than required span returns empty arrays cleanly
    short_res = scan_promoters("ACGT" * 5, models, strand="+")
    assert short_res["tss_positions"].shape == (0,)
    assert short_res["composite"].shape == (0,)

    # Unknown weights / flexibility keys must raise ValueError instead of silently ignoring
    with pytest.raises(ValueError, match="Unknown model label.*weights"):
        scan_promoters(dna, models, weights={"TATA": 2.0})
    with pytest.raises(ValueError, match="Unknown model label.*flexibility"):
        scan_promoters(dna, models, flexibility={"TATA": 2})

    # Chunked iter_scan_promoters with small chunk_size matches scan_promoters identically
    full_flex = scan_promoters(
        dna_shifted, models, flexibility={"tata": 2}, strand="both", dtype=np.float64
    )
    chunks = list(
        iter_scan_promoters(
            dna_shifted,
            models,
            flexibility={"tata": 2},
            strand="both",
            dtype=np.float64,
            chunk_size=7,
        )
    )
    for st in ("+", "-"):
        st_chunks = [c for c in chunks if c[0] == st]
        assert len(st_chunks) > 2
        ch_pos = np.concatenate([c[1] for c in st_chunks])
        ch_comp = np.concatenate([c[2] for c in st_chunks])
        np.testing.assert_array_equal(ch_pos, full_flex[st]["tss_positions"])  # type: ignore[index]
        np.testing.assert_allclose(ch_comp, full_flex[st]["composite"], rtol=0, atol=1e-12)  # type: ignore[index]
        for label in models:
            ch_el = np.concatenate([c[3][label] for c in st_chunks])
            np.testing.assert_allclose(
                ch_el, full_flex[st]["elements"][label], rtol=0, atol=1e-12  # type: ignore[index]
            )


def test_score_vcf_multimodel_ambiguous_explain_and_tss_indel_anchor(tmp_path: Path) -> None:
    # Build genome with TATA (-32..-21) and Inr (-4..+6) around '+' TSS=80 and '-' TSS=140
    # '+' TATA: [48, 60), upstream flank [44, 48) = 'TTAA'
    # '+' Inr:  [76, 86)
    # '-' TATA: [161, 173), upstream flank [173, 177) = 'GGCC' (5' upstream on '-' strand)
    chars = list("C" * 220)
    chars[44:48] = list("TTAA")
    chars[48:60] = list("GTATAAAAGGCG")
    chars[76:86] = list("CCAGTCAGTC")
    chars[161:173] = list(reverse_complement("GTATAAAAGGCG"))
    chars[173:177] = list("GGCC")
    # Put an N inside a second '+' TSS TATA window at TSS=190 -> [158, 170) overlaps; use separate chrom
    chrom1 = "".join(chars)
    chrom2 = "C" * 48 + "GTATANAAGGCG" + "C" * 100

    fa_path = tmp_path / "ref.fa"
    fa_path.write_text(f">chr1\n{chrom1}\n>chr2\n{chrom2}\n", encoding="utf-8")
    bed_path = tmp_path / "tss.bed"
    bed_path.write_text(
        "chr1\t80\t81\tg_plus\t0\t+\n"
        "chr1\t140\t141\tg_minus\t0\t-\n"
        "chr2\t80\t81\tg_amb\t0\t+\n",
        encoding="utf-8",
    )

    tata = _make_motif_model("tata", "GTATAAAAGGCG", -32, -21)
    inr = _make_motif_model("inr", "CCAGTCAGTC", -4, 6)

    vcf_path = tmp_path / "vars.vcf"
    vcf_path.write_text(
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        # 2-bp deletion inside '+' TATA [52, 55)
        f"chr1\t53\tdel_p\t{chrom1[52:55]}\t{chrom1[52]}\t.\tPASS\t.\n"
        # 2-bp deletion inside '-' TATA [165, 168)
        f"chr1\t166\tdel_m\t{chrom1[165:168]}\t{chrom1[165]}\t.\tPASS\t.\n"
        # Boundary-spanning deletion overlapping '+' TATA start [47, 50)
        f"chr1\t48\tbound_del\t{chrom1[47:50]}\t{chrom1[47]}\t.\tPASS\t.\n"
        # SNV inside '+' Inr
        f"chr1\t78\tinr_snv\t{chrom1[77]}\tG\t.\tPASS\t.\n"
        # SNV inside N-containing TATA on chr2
        f"chr2\t51\tamb_snv\t{chrom2[50]}\tC\t.\tPASS\t.\n",
        encoding="utf-8",
    )

    # Multi-model VCF with explain=True and allow_ambiguous=True (must NOT crash on N!)
    multi = score_vcf(
        vcf_path,
        bed_path,
        fa_path,
        {"tata": tata, "inr": inr},
        explain=True,
        allow_ambiguous=True,
        indel_anchor="tss",
        dtype=np.float64,
    )
    assert isinstance(multi, dict)
    tata_res, tata_attr = multi["tata"]
    inr_res, inr_attr = multi["inr"]
    assert isinstance(tata_attr, np.ndarray) and isinstance(inr_attr, np.ndarray)
    assert len(inr_res) == 1 and inr_res[0].var_id == "inr_snv"
    assert inr_attr.shape == (1, 4, 10)

    by_id = {r.var_id: (idx, r) for idx, r in enumerate(tata_res)}
    assert {"del_p", "del_m", "bound_del", "amb_snv"} <= set(by_id.keys())

    # Under indel_anchor='tss', upstream TATA deletion pulls 2 bases from 5' upstream flank
    # '+' upstream flank [46:48] is 'AA' -> alt_seq starts with 'AA' and preserves 3' end 'GGCG'
    _, r_dp = by_id["del_p"]
    assert r_dp.alt_seq == "AAGTATAAGGCG"

    # '-' upstream flank [173:175] is 'GG' -> reverse_complement('GG') == 'CC' at 5' start!
    _, r_dm = by_id["del_m"]
    assert r_dm.alt_seq.startswith(reverse_complement(chrom1[173:175]))
    assert r_dm.alt_seq.endswith(r_dm.wt_seq[-4:])

    # Ambiguous variant on chr2 yields NaN score and NaN attribution without crashing
    amb_idx, r_amb = by_id["amb_snv"]
    assert np.isnan(r_amb.wt_score) and np.isnan(r_amb.delta_score)
    assert np.all(np.isnan(tata_attr[amb_idx]))
    # Non-ambiguous variants still satisfy exact completeness
    dp_idx, _ = by_id["del_p"]
    assert tata_attr[dp_idx].sum() == pytest.approx(r_dp.delta_score, abs=1e-10)
