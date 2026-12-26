"""Sequence logo and ISM heatmap visualization (zero-dependency SVG + optional Matplotlib)."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Literal

import numpy as np

DNA_BASES = ("A", "C", "G", "T")
DNA_COLORS: dict[str, str] = {
    "A": "#109648",
    "C": "#255C99",
    "G": "#F7B32B",
    "T": "#D62839",
}

# Unit-square [0, 1] x [0, 1] (top-down SVG coords) geometric paths for A, C, G, T.
_SVG_GLYPHS: dict[str, tuple[str, str]] = {
    "A": (
        (
            "M 0.05 1 L 0.42 0 L 0.58 0 L 0.95 1 L 0.76 1 L 0.68 0.75 L 0.32 0.75 L 0.24 1 Z "
            "M 0.37 0.59 L 0.63 0.59 L 0.50 0.20 Z"
        ),
        "evenodd",
    ),
    "C": (
        (
            "M 0.90 0.26 C 0.82 0.08 0.67 0 0.50 0 C 0.20 0 0.05 0.21 0.05 0.50 "
            "C 0.05 0.79 0.20 1 0.50 1 C 0.68 1 0.83 0.91 0.91 0.73 L 0.73 0.66 "
            "C 0.68 0.78 0.60 0.84 0.50 0.84 C 0.32 0.84 0.24 0.70 0.24 0.50 "
            "C 0.24 0.30 0.32 0.16 0.50 0.16 C 0.60 0.16 0.68 0.22 0.72 0.33 Z"
        ),
        "nonzero",
    ),
    "G": (
        (
            "M 0.92 0.46 L 0.50 0.46 L 0.50 0.62 L 0.74 0.62 C 0.71 0.76 0.62 0.84 0.49 0.84 "
            "C 0.32 0.84 0.23 0.70 0.23 0.50 C 0.23 0.30 0.32 0.16 0.50 0.16 "
            "C 0.61 0.16 0.69 0.22 0.74 0.33 L 0.91 0.26 C 0.84 0.09 0.69 0 0.50 0 "
            "C 0.20 0 0.05 0.21 0.05 0.50 C 0.05 0.79 0.20 1 0.49 1 C 0.74 1 0.92 0.84 0.92 0.54 Z"
        ),
        "nonzero",
    ),
    "T": (
        "M 0.05 0 L 0.95 0 L 0.95 0.17 L 0.59 0.17 L 0.59 1 L 0.41 1 L 0.41 0.17 L 0.05 0.17 Z",
        "nonzero",
    ),
}


def _normalize_matrix_4xl(arr: np.ndarray, name: str = "scores") -> np.ndarray:
    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim == 3 and mat.shape[0] == 1:
        mat = mat[0]
    if mat.ndim != 2 or mat.shape[0] != 4 or mat.shape[1] < 1:
        raise ValueError(f"{name} must have shape (4, L) or (1, 4, L), got {arr.shape}.")
    return mat


def _position_labels(seq_len: int, tss_start: int | None) -> list[str]:
    if tss_start is None:
        return [str(i) for i in range(seq_len)]
    labels: list[str] = []
    pos = int(tss_start)
    for _ in range(seq_len):
        if pos == 0:
            pos = 1
        labels.append(f"+{pos}" if pos > 0 else str(pos))
        pos += 1
    return labels


def _diverging_hex(val: float, vmax: float) -> str:
    """Map ``val`` in ``[-vmax, +vmax]`` to a blue-white-red hex color."""
    if vmax <= 0.0 or not np.isfinite(val):
        return "#F7F7F7"
    t = max(-1.0, min(1.0, val / vmax))
    if t >= 0.0:
        # #F7F7F7 -> #B2182B
        r = round(247 + (178 - 247) * t)
        g = round(247 + (24 - 247) * t)
        b = round(247 + (43 - 247) * t)
    else:
        u = -t
        # #F7F7F7 -> #2166AC
        r = round(247 + (33 - 247) * u)
        g = round(247 + (102 - 247) * u)
        b = round(247 + (172 - 247) * u)
    return f"#{r:02X}{g:02X}{b:02X}"


def render_logo_svg(
    scores: np.ndarray,
    *,
    sequence: str | None = None,
    tss_start: int | None = None,
    title: str | None = None,
    width: int | None = None,
    height: int = 220,
    output_path: str | Path | None = None,
) -> str:
    """Render a zero-dependency vector SVG DNA sequence logo from ``[4, L]`` attributions.

    Positive contributions stack above ``y = 0`` (largest on top); negative contributions
    stack below ``y = 0``. Works without Matplotlib and can be written directly to ``.svg``.
    """
    mat = _normalize_matrix_4xl(scores, "scores")
    seq_len = mat.shape[1]
    if sequence is not None and len(sequence) != seq_len:
        raise ValueError(f"sequence length ({len(sequence)}) != scores width ({seq_len}).")

    pad_left = 62.0
    pad_right = 20.0
    pad_top = 32.0 if title else 16.0
    pad_bottom = 44.0 if sequence else 30.0
    plot_w = float(width - pad_left - pad_right) if width is not None else max(320.0, 28.0 * seq_len)
    total_w = plot_w + pad_left + pad_right
    plot_h = max(80.0, float(height) - pad_top - pad_bottom)
    total_h = plot_h + pad_top + pad_bottom

    pos_totals = np.sum(np.maximum(mat, 0.0), axis=0)
    neg_totals = np.sum(np.minimum(mat, 0.0), axis=0)
    y_max = float(np.max(pos_totals)) if np.any(np.isfinite(pos_totals)) else 0.0
    y_min = float(np.min(neg_totals)) if np.any(np.isfinite(neg_totals)) else 0.0
    if y_max <= 0.0 and y_min >= 0.0:
        y_max, y_min = 1.0, -0.2
    else:
        span = max(y_max - y_min, 1e-9)
        y_max = max(0.0, y_max + 0.08 * span)
        y_min = min(0.0, y_min - 0.08 * span)
    y_span = max(y_max - y_min, 1e-9)

    def _y_px(v: float) -> float:
        return pad_top + (y_max - v) / y_span * plot_h

    y_zero = _y_px(0.0)
    col_w = plot_w / seq_len
    glyph_w = col_w * 0.88
    glyph_pad = (col_w - glyph_w) * 0.5

    parts: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w:.0f}" height="{total_h:.0f}" '
            f'viewBox="0 0 {total_w:.1f} {total_h:.1f}" font-family="DejaVu Sans, Arial, sans-serif">'
        ),
        f'<rect width="{total_w:.1f}" height="{total_h:.1f}" fill="#FFFFFF"/>',
    ]
    if title:
        parts.append(
            f'<text x="{pad_left + plot_w / 2:.1f}" y="20" text-anchor="middle" '
            f'font-size="13" font-weight="600" fill="#1F2937">{html.escape(title)}</text>'
        )

    # Y-axis ticks & zero line (suppress extreme tick labels that would collide with 0)
    tick_vals = sorted({y_min, 0.0, y_max})
    for tv in tick_vals:
        yp = _y_px(tv)
        stroke = "#6B7280" if tv == 0.0 else "#E5E7EB"
        sw = "1.0" if tv == 0.0 else "0.7"
        parts.append(
            f'<line x1="{pad_left:.1f}" y1="{yp:.1f}" x2="{pad_left + plot_w:.1f}" '
            f'y2="{yp:.1f}" stroke="{stroke}" stroke-width="{sw}"/>'
        )
        if tv == 0.0 or abs(yp - y_zero) >= 13.0:
            parts.append(
                f'<text x="{pad_left - 6:.1f}" y="{yp + 3.5:.1f}" text-anchor="end" '
                f'font-size="10" fill="#4B5563">{tv:.2g}</text>'
            )
    parts.append(
        f'<line x1="{pad_left:.1f}" y1="{pad_top:.1f}" x2="{pad_left:.1f}" '
        f'y2="{pad_top + plot_h:.1f}" stroke="#6B7280" stroke-width="1.0"/>'
    )

    # Draw stacked glyphs per position
    for p in range(seq_len):
        x0 = pad_left + p * col_w + glyph_pad
        col = mat[:, p]
        pos_items = sorted(
            [(float(col[b]), DNA_BASES[b]) for b in range(4) if col[b] > 0.0],
            key=lambda item: item[0],
        )
        y_cur = 0.0
        for val, base in pos_items:
            y_top = _y_px(y_cur + val)
            y_bot = _y_px(y_cur)
            gh = y_bot - y_top
            if gh >= 0.4:
                path_d, rule = _SVG_GLYPHS[base]
                parts.append(
                    f'<path d="{path_d}" fill="{DNA_COLORS[base]}" fill-rule="{rule}" '
                    f'transform="translate({x0:.2f},{y_top:.2f}) scale({glyph_w:.2f},{gh:.2f})"/>'
                )
            y_cur += val

        neg_items = sorted(
            [(float(col[b]), DNA_BASES[b]) for b in range(4) if col[b] < 0.0],
            key=lambda item: abs(item[0]),
        )
        y_cur = 0.0
        for val, base in neg_items:
            y_top = _y_px(y_cur)
            y_bot = _y_px(y_cur + val)
            gh = y_bot - y_top
            if gh >= 0.4:
                path_d, rule = _SVG_GLYPHS[base]
                parts.append(
                    f'<path d="{path_d}" fill="{DNA_COLORS[base]}" fill-rule="{rule}" '
                    f'transform="translate({x0:.2f},{y_top:.2f}) scale({glyph_w:.2f},{gh:.2f})"/>'
                )
            y_cur += val

    # X-axis labels (thin labels if very long)
    labels = _position_labels(seq_len, tss_start)
    step = max(1, int(np.ceil(seq_len / 24)))
    y_lbl = pad_top + plot_h + 15.0
    for p in range(seq_len):
        xc = pad_left + (p + 0.5) * col_w
        if p % step == 0 or p == seq_len - 1:
            parts.append(
                f'<text x="{xc:.1f}" y="{y_lbl:.1f}" text-anchor="middle" '
                f'font-size="9.5" fill="#4B5563">{labels[p]}</text>'
            )
        if sequence is not None and seq_len <= 80:
            ch = sequence[p].upper()
            col_c = DNA_COLORS.get(ch, "#6B7280")
            parts.append(
                f'<text x="{xc:.1f}" y="{y_lbl + 15.0:.1f}" text-anchor="middle" '
                f'font-size="10.5" font-weight="700" fill="{col_c}">{html.escape(ch)}</text>'
            )

    # Zero line overlay crispness
    parts.append(
        f'<line x1="{pad_left:.1f}" y1="{y_zero:.1f}" x2="{pad_left + plot_w:.1f}" '
        f'y2="{y_zero:.1f}" stroke="#374151" stroke-width="0.8"/>'
    )
    parts.append("</svg>")
    svg = "\n".join(parts)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(svg, encoding="utf-8")
    return svg


def render_ism_svg(
    deltas: np.ndarray,
    sequence: str,
    *,
    tss_start: int | None = None,
    title: str | None = None,
    width: int | None = None,
    height: int = 200,
    output_path: str | Path | None = None,
) -> str:
    """Render a zero-dependency vector SVG ISM diverging heatmap from ``[4, L]`` deltas."""
    mat = _normalize_matrix_4xl(deltas, "deltas")
    seq_len = mat.shape[1]
    seq_u = sequence.upper()
    if len(seq_u) != seq_len:
        raise ValueError(f"sequence length ({len(seq_u)}) != deltas width ({seq_len}).")

    pad_left = 44.0
    pad_right = 72.0
    pad_top = 32.0 if title else 14.0
    pad_bottom = 44.0
    plot_w = float(width - pad_left - pad_right) if width is not None else max(300.0, 26.0 * seq_len)
    total_w = plot_w + pad_left + pad_right
    plot_h = max(84.0, float(height) - pad_top - pad_bottom)
    total_h = plot_h + pad_top + pad_bottom

    finite = mat[np.isfinite(mat)]
    vmax = float(np.max(np.abs(finite))) if finite.size > 0 else 0.0
    cell_w = plot_w / seq_len
    cell_h = plot_h / 4.0

    parts: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w:.0f}" height="{total_h:.0f}" '
            f'viewBox="0 0 {total_w:.1f} {total_h:.1f}" font-family="DejaVu Sans, Arial, sans-serif">'
        ),
        f'<rect width="{total_w:.1f}" height="{total_h:.1f}" fill="#FFFFFF"/>',
    ]
    if title:
        parts.append(
            f'<text x="{pad_left + plot_w / 2:.1f}" y="20" text-anchor="middle" '
            f'font-size="13" font-weight="600" fill="#1F2937">{html.escape(title)}</text>'
        )

    for b, base in enumerate(DNA_BASES):
        y0 = pad_top + b * cell_h
        parts.append(
            f'<text x="{pad_left - 8:.1f}" y="{y0 + cell_h * 0.65:.1f}" text-anchor="end" '
            f'font-size="11" font-weight="700" fill="{DNA_COLORS[base]}">{base}</text>'
        )
        for p in range(seq_len):
            x0 = pad_left + p * cell_w
            fill = _diverging_hex(float(mat[b, p]), vmax)
            parts.append(
                f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{cell_w:.2f}" height="{cell_h:.2f}" '
                f'fill="{fill}" stroke="#E5E7EB" stroke-width="0.5"/>'
            )
            if seq_u[p] == base:
                parts.append(
                    f'<circle cx="{x0 + cell_w / 2:.2f}" cy="{y0 + cell_h / 2:.2f}" '
                    f'r="{min(cell_w, cell_h) * 0.16:.2f}" fill="#111827"/>'
                )

    # Outer border
    parts.append(
        f'<rect x="{pad_left:.1f}" y="{pad_top:.1f}" width="{plot_w:.1f}" height="{plot_h:.1f}" '
        f'fill="none" stroke="#6B7280" stroke-width="1.0"/>'
    )

    # Colorbar
    cb_x = pad_left + plot_w + 14.0
    cb_w = 12.0
    n_steps = 20
    step_h = plot_h / n_steps
    for i in range(n_steps):
        frac = 1.0 - 2.0 * (i + 0.5) / n_steps
        c = _diverging_hex(frac * max(vmax, 1.0), max(vmax, 1.0))
        parts.append(
            f'<rect x="{cb_x:.1f}" y="{pad_top + i * step_h:.2f}" width="{cb_w:.1f}" '
            f'height="{step_h + 0.5:.2f}" fill="{c}"/>'
        )
    parts.append(
        f'<rect x="{cb_x:.1f}" y="{pad_top:.1f}" width="{cb_w:.1f}" height="{plot_h:.1f}" '
        f'fill="none" stroke="#6B7280" stroke-width="0.8"/>'
    )
    parts.append(
        f'<text x="{cb_x + cb_w + 5:.1f}" y="{pad_top + 8:.1f}" font-size="9.5" fill="#4B5563">+{vmax:.2g}</text>'
    )
    parts.append(
        f'<text x="{cb_x + cb_w + 5:.1f}" y="{pad_top + plot_h / 2 + 3.5:.1f}" font-size="9.5" fill="#4B5563">0</text>'
    )
    parts.append(
        f'<text x="{cb_x + cb_w + 5:.1f}" y="{pad_top + plot_h:.1f}" font-size="9.5" fill="#4B5563">-{vmax:.2g}</text>'
    )

    # X-axis labels & WT sequence
    labels = _position_labels(seq_len, tss_start)
    step = max(1, int(np.ceil(seq_len / 24)))
    y_lbl = pad_top + plot_h + 15.0
    for p in range(seq_len):
        xc = pad_left + (p + 0.5) * cell_w
        if p % step == 0 or p == seq_len - 1:
            parts.append(
                f'<text x="{xc:.1f}" y="{y_lbl:.1f}" text-anchor="middle" '
                f'font-size="9.5" fill="#4B5563">{labels[p]}</text>'
            )
        if seq_len <= 80:
            ch = seq_u[p]
            parts.append(
                f'<text x="{xc:.1f}" y="{y_lbl + 15.0:.1f}" text-anchor="middle" '
                f'font-size="10.5" font-weight="700" fill="{DNA_COLORS.get(ch, "#6B7280")}">'
                f"{html.escape(ch)}</text>"
            )

    parts.append("</svg>")
    svg = "\n".join(parts)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(svg, encoding="utf-8")
    return svg


def _require_matplotlib() -> Any:
    try:
        import matplotlib.pyplot as plt

        return plt
    except ImportError as exc:
        raise ImportError(
            "Matplotlib is required for PNG/PDF plotting or Axes rendering. "
            "Install with `pip install harpe-svr[plot]`, or save directly to `.svg` "
            "using render_logo_svg() / render_ism_svg()."
        ) from exc


def plot_logo(
    scores: np.ndarray,
    *,
    sequence: str | None = None,
    tss_start: int | None = None,
    title: str | None = None,
    ax: Any = None,
    output_path: str | Path | None = None,
) -> Any:
    """Plot a DNA sequence logo on a Matplotlib ``Axes`` (requires ``harpe-svr[plot]``)."""
    plt = _require_matplotlib()
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import PathPatch
    from matplotlib.textpath import TextPath
    from matplotlib.transforms import Affine2D

    mat = _normalize_matrix_4xl(scores, "scores")
    seq_len = mat.shape[1]
    if sequence is not None and len(sequence) != seq_len:
        raise ValueError(f"sequence length ({len(sequence)}) != scores width ({seq_len}).")
    clean_mat = np.where(np.isfinite(mat), mat, 0.0)
    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(max(5.5, 0.35 * seq_len), 2.4))
    else:
        fig = ax.figure

    fp = FontProperties(family="DejaVu Sans", weight="bold")
    unit_paths = {}
    for base in DNA_BASES:
        tp = TextPath((0, 0), base, size=1, prop=fp)
        bb = tp.get_extents()
        unit_paths[base] = (tp, bb)

    pos_totals = np.sum(np.maximum(clean_mat, 0.0), axis=0)
    neg_totals = np.sum(np.minimum(clean_mat, 0.0), axis=0)
    for p in range(seq_len):
        col = clean_mat[:, p]
        y_pos = 0.0
        for val, base in sorted(
            [(float(col[b]), DNA_BASES[b]) for b in range(4) if col[b] > 0.0],
            key=lambda item: item[0],
        ):
            tp, bb = unit_paths[base]
            sx = 0.88 / max(bb.width, 1e-6)
            sy = val / max(bb.height, 1e-6)
            tf = (
                Affine2D()
                .translate(-bb.x0, -bb.y0)
                .scale(sx, sy)
                .translate(p - 0.44, y_pos)
                + ax.transData
            )
            ax.add_patch(PathPatch(tp, transform=tf, facecolor=DNA_COLORS[base], edgecolor="none"))
            y_pos += val

        y_neg = 0.0
        for val, base in sorted(
            [(float(col[b]), DNA_BASES[b]) for b in range(4) if col[b] < 0.0],
            key=lambda item: abs(item[0]),
        ):
            tp, bb = unit_paths[base]
            sx = 0.88 / max(bb.width, 1e-6)
            sy = abs(val) / max(bb.height, 1e-6)
            tf = (
                Affine2D()
                .translate(-bb.x0, -bb.y0)
                .scale(sx, sy)
                .translate(p - 0.44, y_neg + val)
                + ax.transData
            )
            ax.add_patch(PathPatch(tp, transform=tf, facecolor=DNA_COLORS[base], edgecolor="none"))
            y_neg += val

    y_max = float(np.max(pos_totals)) if pos_totals.size else 0.0
    y_min = float(np.min(neg_totals)) if neg_totals.size else 0.0
    if y_max <= 0.0 and y_min >= 0.0:
        y_lim_lo, y_lim_hi = -0.2, 1.0
    else:
        span = max(y_max - y_min, 1e-9)
        y_lim_lo = min(0.0, y_min - 0.08 * span)
        y_lim_hi = max(0.0, y_max + 0.08 * span)
    ax.set_xlim(-0.5, seq_len - 0.5)
    ax.set_ylim(y_lim_lo, y_lim_hi)
    ax.axhline(0.0, color="#374151", linewidth=0.8)

    labels = _position_labels(seq_len, tss_start)
    if sequence is not None and seq_len <= 60:
        labels = [f"{lbl}\n{ch.upper()}" for lbl, ch in zip(labels, sequence)]
    step = max(1, int(np.ceil(seq_len / 24)))
    ticks = list(range(0, seq_len, step))
    ax.set_xticks(ticks)
    ax.set_xticklabels([labels[i] for i in ticks], fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if title:
        ax.set_title(title)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
        if created_fig:
            plt.close(fig)
    return ax


def plot_ism(
    deltas: np.ndarray,
    sequence: str,
    *,
    tss_start: int | None = None,
    title: str | None = None,
    ax: Any = None,
    output_path: str | Path | None = None,
) -> Any:
    """Plot a diverging ISM heatmap on a Matplotlib ``Axes`` (requires ``harpe-svr[plot]``)."""
    plt = _require_matplotlib()
    mat = _normalize_matrix_4xl(deltas, "deltas")
    seq_len = mat.shape[1]
    seq_u = sequence.upper()
    if len(seq_u) != seq_len:
        raise ValueError(f"sequence length ({len(seq_u)}) != deltas width ({seq_len}).")

    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(max(5.5, 0.35 * seq_len), 2.3))
    else:
        fig = ax.figure

    finite = mat[np.isfinite(mat)]
    vmax = float(np.max(np.abs(finite))) if finite.size > 0 else 1.0
    if vmax <= 0.0:
        vmax = 1.0
    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    for p, ch in enumerate(seq_u):
        if ch in DNA_BASES:
            ax.scatter([p], [DNA_BASES.index(ch)], s=16, c="#111827", zorder=3)

    ax.set_yticks(range(4))
    ax.set_yticklabels(list(DNA_BASES), fontweight="bold")
    labels = _position_labels(seq_len, tss_start)
    step = max(1, int(np.ceil(seq_len / 24)))
    ticks = list(range(0, seq_len, step))
    ax.set_xticks(ticks)
    ax.set_xticklabels([labels[i] for i in ticks], fontsize=8)
    if title:
        ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
        if created_fig:
            plt.close(fig)
    return ax


def save_logo(
    scores: np.ndarray,
    output_path: str | Path,
    *,
    sequence: str | None = None,
    tss_start: int | None = None,
    title: str | None = None,
    backend: Literal["auto", "svg", "matplotlib"] = "auto",
) -> Path:
    """Save a sequence logo to ``.svg`` (zero dependencies) or ``.png``/``.pdf`` (Matplotlib)."""
    out = Path(output_path)
    if backend == "svg" or (backend == "auto" and out.suffix.lower() == ".svg"):
        render_logo_svg(
            scores,
            sequence=sequence,
            tss_start=tss_start,
            title=title,
            output_path=out,
        )
        return out
    plot_logo(scores, sequence=sequence, tss_start=tss_start, title=title, output_path=out)
    return out


def save_ism(
    deltas: np.ndarray,
    sequence: str,
    output_path: str | Path,
    *,
    tss_start: int | None = None,
    title: str | None = None,
    backend: Literal["auto", "svg", "matplotlib"] = "auto",
) -> Path:
    """Save an ISM heatmap to ``.svg`` (zero dependencies) or ``.png``/``.pdf`` (Matplotlib)."""
    out = Path(output_path)
    if backend == "svg" or (backend == "auto" and out.suffix.lower() == ".svg"):
        render_ism_svg(
            deltas,
            sequence,
            tss_start=tss_start,
            title=title,
            output_path=out,
        )
        return out
    plot_ism(deltas, sequence, tss_start=tss_start, title=title, output_path=out)
    return out
