#!/usr/bin/env python3
"""Render the observed A02 data-scale trend as a dependency-free SVG."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
RUNS = [
    (20_000, ROOT / "ara/s1-echo/evidence/s1_semantic_neighborhood_read_a01/smoke_20k_seed20001/summary.json"),
    (100_000, ROOT / "ara/s1-echo/evidence/s1_semantic_neighborhood_scale_a02/scale_100k_seed20001/summary.json"),
    (500_000, ROOT / "ara/s1-echo/evidence/s1_semantic_neighborhood_scale_a02/scale_500k_seed20001/summary.json"),
]
OUTPUT = ROOT / "ara/s1-echo/evidence/s1_semantic_neighborhood_scale_a02/semantic_neighborhood_scale_trend.svg"
WIDTH, HEIGHT = 1600, 620


def load_runs():
    rows = []
    for scale, path in RUNS:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        methods = value["methods"]
        rows.append({
            "scale": scale,
            "units": value["eval_units"],
            "tree": methods["treeheap16"]["top1_nll"],
            "raw": methods["raw_context"]["top1_nll"],
            "pca": methods["pca16"]["top1_nll"],
            "random": methods["random_projection16"]["top1_nll"],
            "jaccard": methods["treeheap16"]["ab_neighbor_jaccard_at10"],
        })
    return rows


def text(x, y, value, size=14, anchor="start", color="#222222", weight="400"):
    value = html.escape(str(value))
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
            f'text-anchor="{anchor}" fill="{color}" font-weight="{weight}">{value}</text>')


def line(x1, y1, x2, y2, color, width=1, dash=None, opacity=1.0):
    dashed = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color}" stroke-width="{width}" opacity="{opacity}"{dashed}/>')


def render_panel(parts, rows, box, title, y_min, y_max, y_ticks, series, gate_lines=()):
    left, top, right, bottom = box
    scales = [row["scale"] for row in rows]
    log_min, log_max = math.log10(scales[0]), math.log10(scales[-1])

    def px(value):
        return left + (math.log10(value) - log_min) / (log_max - log_min) * (right - left)

    def py(value):
        return bottom - (value - y_min) / (y_max - y_min) * (bottom - top)

    parts.append(text(left, top - 25, title, size=16, weight="600"))
    for tick in y_ticks:
        y = py(tick)
        parts.append(line(left, y, right, y, "#d9dee5", opacity=0.9))
        parts.append(text(left - 10, y + 5, f"{tick:.2f}", size=12, anchor="end", color="#555555"))
    parts.append(line(left, top, left, bottom, "#555555", width=1.2))
    parts.append(line(left, bottom, right, bottom, "#555555", width=1.2))
    for scale, label in zip(scales, ("20K", "100K", "500K")):
        x = px(scale)
        parts.append(line(x, bottom, x, bottom + 6, "#555555"))
        parts.append(text(x, bottom + 25, label, size=12, anchor="middle", color="#444444"))

    for value, color, dash, label in gate_lines:
        y = py(value)
        parts.append(line(left, y, right, y, color, width=1.4, dash=dash, opacity=0.7))
        parts.append(text(right - 4, y - 6, label, size=11, anchor="end", color=color))

    legend_x, legend_y = left + 8, top + 18
    for index, item in enumerate(series):
        label, values, color, marker, label_offset = item
        points = [(px(scale), py(value)) for scale, value in zip(scales, values)]
        polyline = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        parts.append(f'<polyline points="{polyline}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for (x, y), value in zip(points, values):
            if marker == "square":
                parts.append(f'<rect x="{x-4:.1f}" y="{y-4:.1f}" width="8" height="8" fill="{color}"/>')
            elif marker == "diamond":
                parts.append(f'<path d="M {x:.1f} {y-5:.1f} L {x+5:.1f} {y:.1f} L {x:.1f} {y+5:.1f} L {x-5:.1f} {y:.1f} Z" fill="{color}"/>')
            else:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}"/>')
            parts.append(text(x, y + label_offset, f"{value:.4f}", size=11, anchor="middle", color=color))
        ly = legend_y + index * 20
        parts.append(line(legend_x, ly - 4, legend_x + 22, ly - 4, color, width=2.5))
        parts.append(text(legend_x + 29, ly, label, size=11, color=color))


def main():
    rows = load_runs()
    colors = {"tree": "#1775b6", "raw": "#248a55", "pca": "#7851a9",
              "random": "#c94747", "stability": "#d17418"}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        text(WIDTH / 2, 38, "Observed semantic-neighborhood scale trend", size=24, anchor="middle", weight="600"),
        text(WIDTH / 2, 66,
             "Fixed: seed=20001 | targets=512 + parent closure | leaves=16 | background steps=240",
             size=14, anchor="middle", color="#444444"),
    ]

    render_panel(parts, rows, (70, 125, 520, 500),
                 "A. Sealed-C top-1 substitution NLL", 4.50, 4.74,
                 [4.50, 4.56, 4.62, 4.68, 4.74], [
                     ("TreeHeap-16", [r["tree"] for r in rows], colors["tree"], "circle", -10),
                     ("Raw context", [r["raw"] for r in rows], colors["raw"], "square", 17),
                     ("PCA-16", [r["pca"] for r in rows], colors["pca"], "circle", -10),
                     ("Random projection-16", [r["random"] for r in rows], colors["random"], "diamond", 18),
                 ])

    gap_random = [r["tree"] - r["random"] for r in rows]
    gap_raw = [r["tree"] - r["raw"] for r in rows]
    render_panel(parts, rows, (590, 125, 1040, 500),
                 "B. Compression/reference gaps", -0.03, 0.19,
                 [-0.02, 0.02, 0.06, 0.10, 0.14, 0.18], [
                     ("TreeHeap - random16", gap_random, colors["random"], "circle", -11),
                     ("TreeHeap - raw", gap_raw, colors["raw"], "square", -11),
                 ], gate_lines=[
                     (-0.02, colors["random"], "6 5", "random gate <= -0.02"),
                     (0.10, colors["raw"], "2 5", "raw gate <= 0.10"),
                 ])

    render_panel(parts, rows, (1110, 125, 1530, 500),
                 "C. A/B top-10 neighbor stability", 0.65, 0.90,
                 [0.65, 0.70, 0.75, 0.80, 0.85, 0.90], [
                     ("A/B neighbor Jaccard", [r["jaccard"] for r in rows],
                      colors["stability"], "circle", -12),
                 ])

    parts.append(text(WIDTH / 2, 548, "Records per NIO source (log scale)", size=13, anchor="middle"))
    units = "/".join(str(row["units"]) for row in rows)
    parts.append(text(WIDTH / 2, 584,
                      f"Observed points only; no extrapolation. Active units at 20K/100K/500K: {units}; token identities were not frozen.",
                      size=13, anchor="middle", color="#555555"))
    parts.append("</svg>")
    OUTPUT.write_text("\n".join(parts), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
