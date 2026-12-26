"""Tests for sequence logo and ISM heatmap plotting (zero-dep SVG and optional Matplotlib)."""

from __future__ import annotations

import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from harpe_svr import (
    plot_ism,
    plot_logo,
    render_ism_svg,
    render_logo_svg,
    save_ism,
    save_logo,
)


def test_render_logo_svg_pos_neg_zero_and_tss_labels(tmp_path: Path) -> None:
    seq = "CCAGTCAGTC"
    scores = np.zeros((4, len(seq)), dtype=np.float64)
    scores[1, 0] = 0.45
    scores[0, 2] = 0.90
    scores[2, 3] = -0.35
    scores[3, 4] = 0.60
    scores[0, 5] = -0.20
    scores[1, 5] = 0.15

    svg_path = tmp_path / "logo.svg"
    svg = render_logo_svg(
        scores,
        sequence=seq,
        tss_start=-4,
        title="Inr10 attribution",
        output_path=svg_path,
    )
    assert svg_path.is_file()
    assert svg_path.read_text(encoding="utf-8") == svg

    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    # Biological TSS coordinates on X-axis skip 0: -4, -3, -2, -1, +1, +2, ...
    x_labels = [
        el.text
        for el in root.iter()
        if el.tag.endswith("text") and el.attrib.get("text-anchor") == "middle" and el.text
    ]
    assert "-4" in x_labels and "-1" in x_labels and "+1" in x_labels and "+6" in x_labels
    assert "0" not in x_labels
    assert "Inr10 attribution" in x_labels
    paths = [el for el in root.iter() if el.tag.endswith("path")]
    assert len(paths) >= 6

    # Accepts (1, 4, L) singleton batch and all-zero matrix cleanly
    svg_batch = render_logo_svg(scores[None, :, :])
    ET.fromstring(svg_batch)

    svg_zero = render_logo_svg(np.zeros((4, 8), dtype=np.float64))
    ET.fromstring(svg_zero)

    with pytest.raises(ValueError, match="must have shape"):
        render_logo_svg(np.zeros((2, 4, 8)))
    with pytest.raises(ValueError, match="sequence length"):
        render_logo_svg(scores, sequence="ACGT")


def test_render_ism_svg_heatmap_and_wt_markers(tmp_path: Path) -> None:
    seq = "GTATAAAAGGCG"
    rng = np.random.default_rng(5)
    deltas = rng.normal(0.0, 0.3, size=(4, len(seq)))
    for p, ch in enumerate(seq):
        deltas["ACGT".index(ch), p] = 0.0

    svg_path = tmp_path / "ism.svg"
    svg = render_ism_svg(
        deltas,
        seq,
        tss_start=-32,
        title="TATA ISM",
        output_path=svg_path,
    )
    assert svg_path.is_file()
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    circles = [el for el in root.iter() if el.tag.endswith("circle")]
    assert len(circles) == len(seq)
    texts = [el.text for el in root.iter() if el.tag.endswith("text") and el.text]
    assert "-32" in texts and "TATA ISM" in texts

    # Also accepts (1, 4, L)
    ET.fromstring(render_ism_svg(deltas[None, :, :], seq))

    with pytest.raises(ValueError, match="sequence length"):
        render_ism_svg(deltas, "ACGT")


def test_save_logo_and_save_ism_dispatch(tmp_path: Path) -> None:
    seq = "ACGTACGT"
    mat = np.zeros((4, len(seq)), dtype=np.float64)
    mat[0, 0] = 0.5
    mat[3, 3] = -0.4

    logo_svg = save_logo(mat, tmp_path / "out_logo.svg", sequence=seq)
    ism_svg = save_ism(mat, seq, tmp_path / "out_ism.svg")
    assert logo_svg.is_file() and ism_svg.is_file()
    ET.fromstring(logo_svg.read_text(encoding="utf-8"))
    ET.fromstring(ism_svg.read_text(encoding="utf-8"))

    has_mpl = importlib.util.find_spec("matplotlib") is not None
    if has_mpl:
        logo_png = save_logo(mat, tmp_path / "out_logo.png", sequence=seq)
        ism_png = save_ism(mat, seq, tmp_path / "out_ism.png")
        assert logo_png.is_file() and logo_png.stat().st_size > 0
        assert ism_png.is_file() and ism_png.stat().st_size > 0
        plot_logo(mat, sequence=seq, output_path=tmp_path / "out_logo2.png")
        plot_ism(mat, seq, output_path=tmp_path / "out_ism2.png")
    else:
        with pytest.raises(ImportError, match=r"harpe-svr\[plot\]"):
            save_logo(mat, tmp_path / "out_logo.png", sequence=seq)
        with pytest.raises(ImportError, match=r"harpe-svr\[plot\]"):
            save_ism(mat, seq, tmp_path / "out_ism.png")


def test_plot_svg_all_positive_tick_collision_and_nan_safety() -> None:
    seq = "ACGTACGT"
    pos_only = np.zeros((4, len(seq)), dtype=np.float64)
    pos_only[0, :] = 1.0
    svg = render_logo_svg(pos_only, sequence=seq)
    root = ET.fromstring(svg)
    # y_min is -0.08 (very close to 0), so its tick label should be suppressed to avoid overlap
    y_labels = [
        el.text
        for el in root.iter()
        if el.tag.endswith("text") and el.attrib.get("text-anchor") == "end" and el.text
    ]
    assert "0" in y_labels
    assert "-0.08" not in y_labels

    nan_mat = pos_only.copy()
    nan_mat[:, 2] = np.nan
    ET.fromstring(render_logo_svg(nan_mat, sequence=seq))
    ET.fromstring(render_ism_svg(nan_mat, seq))
