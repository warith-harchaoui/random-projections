#!/usr/bin/env python3
"""Build the two PatchNCE figures from data/patch_nce_*.csv, via sprezzature-figures.

Same convention as build_figures.py: no matplotlib, no Vega, hand-authored SVG
via ``make_figure``, converted to the PDF that pdflatex/tectonic embeds. Kept as
a standalone script rather than folded into build_figures.py's SIMS/FIGS lists
because this note is English-only (no French twin) and self-contained.

RUN IT WITH THE SPREZZATURE VENV so ``sprezzature_figures`` imports::

    ~/sprezzature-figures/.venv/bin/python figures/patch_nce_figures.py
"""

from __future__ import annotations

import csv
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGDIR = os.path.join(ROOT, "figures")
DATADIR = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.expanduser("~/sprezzature-figures"))
from sprezzature_figures.make_figure import make_figure  # noqa: E402


def read_csv(name: str) -> list[dict]:
    """Read a CSV from data/ into a list of row dicts."""
    with open(os.path.join(DATADIR, name)) as f:
        return list(csv.DictReader(f))


def loss_rows(every: int = 50) -> list[dict]:
    """(month=iteration, value=loss) rows for the training curve, downsampled.

    ``every=50`` on an 800-step run keeps the x-axis to about 17 category
    labels, legible at the chart's width; the raw per-step trace crowds the
    axis into unreadable rotated text.
    """
    rows = read_csv("patch_nce_trace.csv")
    return [
        {"month": str(int(r["iteration"])), "value": float(r["loss"])}
        for i, r in enumerate(rows)
        if i % every == 0 or i == len(rows) - 1
    ]


def recall_rows(image: str) -> list[dict]:
    """(region=encoder/distance, value=recall) rows for one image's bar chart."""
    label = {
        ("random", "pixel"): "random, pixel",
        ("random", "embedding"): "random, learned",
        ("trained", "pixel"): "trained, pixel",
        ("trained", "embedding"): "trained, learned",
    }
    return [
        {
            "region": label[(r["encoder"], r["distance"])],
            "value": float(r["recall"]),
        }
        for r in read_csv("patch_nce_recall.csv")
        if r["image"] == image
    ]


def build(name: str, kind: str, rows: list[dict], **opts) -> None:
    """Render one figure to SVG then convert it to the PDF the note embeds."""
    svg = os.path.join(FIGDIR, name + ".svg")
    pdf = os.path.join(FIGDIR, name + ".pdf")
    make_figure(kind, rows, out=svg, **opts)
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", pdf, svg], check=True)
    print(f"  wrote {os.path.basename(svg)} + {os.path.basename(pdf)}")


def main() -> int:
    """Build both PatchNCE figures."""
    build(
        "patch_nce_loss",
        "line",
        loss_rows(),
        title="Training the PatchNCE encoder",
        x_label="Adam iteration",
        y_label="PatchNCE loss",
        subtitle="800 steps on one image's patches",
        width=560,
        height=380,
    )
    build(
        "patch_nce_recall_astronaut",
        "bar",
        recall_rows("astronaut (train)"),
        title="Self-recall, astronaut (train)",
        subtitle="pixel vs. learned distance, random vs. trained encoder",
        x_label="encoder, distance",
        y_label="top-1 recall",
        width=460,
        height=380,
    )
    build(
        "patch_nce_recall_camera",
        "bar",
        recall_rows("camera (zero-shot)"),
        title="Self-recall, camera (zero-shot)",
        subtitle="pixel vs. learned distance, random vs. trained encoder",
        x_label="encoder, distance",
        y_label="top-1 recall",
        width=460,
        height=380,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
