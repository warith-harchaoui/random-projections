#!/usr/bin/env python3
"""Build every LaTeX figure from the CLI-simulation CSVs, via sprezzature-figures.

No matplotlib, no Vega: sprezzature-figures emits hand-authored SVG. We call its
Python API directly (the ``make_figure`` dispatcher) so axis labels, subtitle and
log scales are passed natively, then ``rsvg-convert`` turns each SVG into the vector
PDF that pdflatex/tectonic embeds::

    CLI simulation -> *.csv -> role-named rows -> make_figure(kind, rows, out=..., ...)
                   -> figures/<name>.svg -> rsvg-convert -f pdf -> figures/<name>.pdf

Each figure is emitted in French (``<name>_fr``) and English (``<name>``).

RUN IT WITH THE SPREZZATURE VENV so ``sprezzature_figures`` imports::

    ~/sprezzature-figures/.venv/bin/python figures/build_figures.py

(``--run-sims`` needs numpy/torch and must instead run under the project env.)
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGDIR = os.path.join(ROOT, "figures")
sys.path.insert(0, os.path.expanduser("~/sprezzature-figures"))
from sprezzature_figures.make_figure import make_figure  # noqa: E402

# Every experiment module that produces a CSV in ``data/`` (run under the project
# env with ``--run-sims``; datasets_cache.py, which needs the network, is separate).
SIMS = [
    "benchmark",
    "constructions_compare",
    "jl_concentration",
    "rp_vs_pca",
    "random_fourier_features",
    "rff_stacking",
    "distance_matrix_comparison",
    "optimized_jl",
    "deep_random_projection",
]


def read_csv(name: str) -> list[dict]:
    """Load a CSV from the repository root as a list of dict rows."""
    with open(os.path.join(ROOT, "data", name), newline="") as f:
        return list(csv.DictReader(f))


# The four real datasets, in canonical order: (csv key, pretty name, subtitle).
# Kept in sync with datasets.py; figures are built one panel per dataset.
DS_META = [
    ("bioresponse", "Bioresponse", "molecular descriptors, 1776 features, binary"),
    ("gina", "Gina", "AutoML challenge, 970 features, binary"),
    ("christine", "Christine", "AutoML challenge, 1636 features, binary"),
    ("newsgroups", "20 Newsgroups", "TF-IDF text, 2000 features, 20 classes"),
]


# ---- data builders: rows keyed by each chart's ROLE columns ----


def trace_rows(value_col: str, every: int = 60):
    """Downsampled (iteration, dataset, value) rows, one line per dataset."""
    src = read_csv("optimized_jl_trace.csv")
    out = []
    for pretty in [m[1] for m in DS_META]:
        rows = [r for r in src if r.get("dataset") == pretty]
        out += [
            {
                "hour": float(r["iteration"]),
                "platform": pretty,
                "sessions": float(r[value_col]),
            }
            for i, r in enumerate(rows)
            if i % every == 0 or i == len(rows) - 1
        ]
    return out


def rff_rows(names: dict, dataset=None):
    """Long (D, metric, error) rows for the two RFF error series, one dataset."""
    src = read_csv("rff_convergence.csv")
    rows = []
    for r in src:
        if dataset is not None and r.get("dataset") != dataset:
            continue
        rows.append(
            {
                "hour": float(r["n_components"]),
                "platform": names["kernel"],
                "sessions": float(r["kernel_relative_error"]),
            }
        )
        rows.append(
            {
                "hour": float(r["n_components"]),
                "platform": names["distance"],
                "sessions": float(r["distance_relative_error"]),
            }
        )
    return rows


def scatter_rows(name: str = "deep_scatter.csv", dataset=None):
    """Subsampled (d_ambient, d_projected) pairs from a scatter CSV, one dataset."""
    # Thousands of pairs overplot into solid blobs; a fixed subsample stays legible.
    import random

    src = read_csv(name)
    if dataset is not None:
        src = [r for r in src if r.get("dataset") == dataset]
    rng = random.Random(0)
    sample = src if len(src) <= 700 else rng.sample(src, 700)
    return [
        {"horsepower": float(r["d_ambient"]), "mpg": float(r["d_projected"])}
        for r in sample
    ]


def compare_scatter_rows(per_series: int = 450, dataset=None):
    """Before-vs-after distances of the learned and random projections, one dataset."""
    import random

    src = read_csv("distance_scatter_compare.csv")
    if dataset is not None:
        src = [r for r in src if r.get("dataset") == dataset]
    rng = random.Random(0)
    out = []
    for proj in ("random", "learned"):  # learned last, so it draws on top
        rows = [r for r in src if r["projection"] == proj]
        sample = rows if len(rows) <= per_series else rng.sample(rows, per_series)
        out += [
            {
                "horsepower": float(r["d_ambient"]),
                "mpg": float(r["d_projected"]),
                "segment": proj,
            }
            for r in sample
        ]
    return out


def deep_trace_rows(every: int = 40):
    """Downsampled (iteration, dataset, distortion) rows, one line per dataset."""
    src = read_csv("deep_trace.csv")
    out = []
    for pretty in [m[1] for m in DS_META]:
        rows = [r for r in src if r.get("dataset") == pretty]
        out += [
            {
                "hour": float(r["iteration"]),
                "platform": pretty,
                "sessions": float(r["distortion"]),
            }
            for i, r in enumerate(rows)
            if i % every == 0 or i == len(rows) - 1
        ]
    return out


def bench_rows(dataset, methods):
    """(k, method, accuracy) rows for one dataset, restricted to `methods`."""
    return [
        {
            "hour": float(r["k"]),
            "platform": r["method"],
            "sessions": float(r["accuracy"]),
        }
        for r in read_csv("benchmark.csv")
        if r["dataset"] == dataset and r["method"] in methods
    ]


def rp_pca_rows(dataset):
    """(k, method, distortion) rows for one dataset from the RP-vs-PCA sweep."""
    return [
        {
            "hour": float(r["k"]),
            "platform": r["method"],
            "sessions": float(r["distortion"]),
        }
        for r in read_csv("rp_vs_pca.csv")
        if r["dataset"] == dataset
    ]


def box_rows(csv_name, catcol, groupcol, valcol, dataset=None):
    """Rows for a grouped box plot: category (x), group (color), value.

    When ``dataset`` is given, only rows for that dataset (column ``dataset``) are
    kept, so one panel is built per dataset.
    """
    return [
        {"department": r[catcol], "group": r[groupcol], "salary": float(r[valcol])}
        for r in read_csv(csv_name)
        if dataset is None or r.get("dataset") == dataset
    ]


def kseries_rows(csv_name, xcol, scol, ycol, dataset=None):
    """Long (x, series, y) rows for a multi-series line from a k-vs-metric CSV.

    When ``dataset`` is given, only rows for that dataset (column ``dataset``) are
    kept, so one panel is built per dataset.
    """
    return [
        {"hour": float(r[xcol]), "platform": r[scol], "sessions": float(r[ycol])}
        for r in read_csv(csv_name)
        if dataset is None or r.get("dataset") == dataset
    ]


def heatmap_rows(panel: str, dataset=None):
    """(day=row, hour=col, activity=distance) cells for one seriated distance matrix."""
    return [
        {"day": int(r["row"]), "hour": int(r["col"]), "activity": float(r["distance"])}
        for r in read_csv("distance_matrix_comparison.csv")
        if r["panel"] == panel and (dataset is None or r.get("dataset") == dataset)
    ]


def _matrix_vrange(dataset: str) -> tuple:
    """Shared (vmin, vmax) across the before AND after panels of one dataset.

    Both heatmaps of a before/after pair must share one color scale, or a
    tighter matrix looks just as "hot" as a wider one and the comparison
    becomes misleading; this pools both panels' distances first.
    """
    vals = [
        float(r["distance"])
        for r in read_csv("distance_matrix_comparison.csv")
        if r.get("dataset") == dataset and r["panel"] in ("initial", "projected")
    ]
    return (min(vals), max(vals)) if vals else (0.0, 1.0)


def _matrix_opts(
    title: str, xlab: str, subtitle: str = "", vrange: tuple | None = None
) -> dict:
    """Shared before/after distance-matrix heatmap styling (square, no cell labels)."""
    o = dict(
        title=title,
        subtitle=subtitle,
        x_label=xlab,
        y_label="points",
        legend_label="distance",
        show_cell_labels=False,
        square=True,
        width=430,
        height=380,
    )
    if vrange is not None:
        o["vmin"], o["vmax"] = vrange
    return {"en": o, "fr": o}


FIGURES = [
    dict(
        name="optimized_jl_distortion",
        kind="line-multi",
        rows=lambda lang: trace_rows("distortion"),
        opts={
            lang: dict(
                title="Learned JL projection: distortion collapses",
                x_label="iteration",
                y_label="max distortion",
                subtitle="descent on (M, sigma^2), one line per dataset (log y)",
                log_y=True,
            )
            for lang in ("en", "fr")
        },
    ),
    dict(
        name="optimized_jl_variance",
        kind="line-multi",
        rows=lambda lang: trace_rows("sigma2"),
        opts={
            lang: dict(
                title="The sampler becomes deterministic (sigma^2 -> 0)",
                x_label="iteration",
                y_label="variance sigma^2",
                subtitle="the Gaussian sampler contracts to a single matrix (log y)",
                log_y=True,
            )
            for lang in ("en", "fr")
        },
    ),
    *[
        dict(
            name=f"rff_convergence_{ds}",
            kind="line-multi",
            rows=lambda lang, pretty=pretty: rff_rows(
                {"kernel": "kernel K", "distance": "distance d_K"}, dataset=pretty
            ),
            opts={
                lang: dict(
                    title=f"{pretty}: RFF converges to the kernel",
                    x_label="number of frequencies D",
                    y_label="Frobenius relative error",
                    subtitle=f"{sub}, log-log",
                    width=620,
                    height=430,
                    log_x=True,
                    log_y=True,
                )
                for lang in ("en", "fr")
            },
        )
        for ds, pretty, sub in DS_META
    ],
    *[
        dict(
            name=f"distance_before_after_{ds}",
            kind="scatter",
            rows=lambda lang, pretty=pretty: compare_scatter_rows(dataset=pretty),
            opts={
                lang: dict(
                    title=f"{pretty}: learned map vs random projection",
                    x_label="before: ambient distance",
                    y_label="after: projected distance (k=32)",
                    subtitle="each pair; the diagonal is exact preservation",
                    diagonal=True,
                    square=True,
                    width=560,
                    height=520,
                )
                for lang in ("en", "fr")
            },
        )
        for ds, pretty, sub in DS_META
    ],
    *[
        dict(
            name=f"deep_scatter_{ds}",
            kind="scatter",
            rows=lambda lang, pretty=pretty: scatter_rows(
                "deep_scatter.csv", dataset=pretty
            ),
            opts={
                lang: dict(
                    title=f"{pretty}: random deep net preserves distances",
                    x_label="ambient distance",
                    y_label="network distance (k=32)",
                    subtitle="random-weight ReLU network",
                    diagonal=True,
                    square=True,
                    width=620,
                    height=520,
                )
                for lang in ("en", "fr")
            },
        )
        for ds, pretty, sub in DS_META
    ],
    dict(
        name="deep_training",
        kind="line-multi",
        rows=lambda lang: deep_trace_rows(),
        opts={
            lang: dict(
                title="Training the deep network toward the JL guarantee",
                x_label="iteration",
                y_label="mean relative distortion",
                subtitle="Adam descent on pairwise distortion, per dataset (log y)",
                log_y=True,
            )
            for lang in ("en", "fr")
        },
    ),
    *[
        entry
        for ds, pretty, sub in DS_META
        for entry in (
            dict(
                name=f"distance_matrix_before_{ds}",
                kind="heatmap",
                rows=lambda lang, pretty=pretty: heatmap_rows(
                    "initial", dataset=pretty
                ),
                opts=_matrix_opts(
                    f"{pretty}: before (ambient)",
                    "points (clustered order)",
                    vrange=_matrix_vrange(pretty),
                ),
            ),
            dict(
                name=f"distance_matrix_after_{ds}",
                kind="heatmap",
                rows=lambda lang, pretty=pretty: heatmap_rows(
                    "projected", dataset=pretty
                ),
                opts=_matrix_opts(
                    f"{pretty}: after (k=32)",
                    "points (same order)",
                    vrange=_matrix_vrange(pretty),
                ),
            ),
        )
    ],
    *[
        dict(
            name=f"benchmark_{ds}",
            kind="line-multi",
            # Capped at 4 series: the house line-chart palette cycles through
            # 4 accessibility-tested hues and repeats past that (a 5th series
            # would silently reuse the 1st's color). RFF then JL already has
            # its own dedicated figure (rff_stacking_*), so it is the one
            # dropped here to make room for the new supervised variant.
            rows=lambda lang, ds=ds: bench_rows(
                ds,
                {
                    "PCA",
                    "random Gaussian",
                    "deep trained",
                    "deep trained (supervised)",
                },
            ),
            opts={
                lang: dict(
                    title=f"{pretty}: k-NN accuracy vs k",
                    x_label="embedding dimension k",
                    y_label="test accuracy",
                    subtitle=sub,
                    log_x=True,
                )
                for lang in ("en", "fr")
            },
        )
        for ds, pretty, sub in (
            (
                "bioresponse",
                "Bioresponse",
                "molecular descriptors, 1776 features, binary",
            ),
            ("gina", "Gina", "AutoML challenge, 970 features, binary"),
            ("christine", "Christine", "AutoML challenge, 1636 features, binary"),
            ("newsgroups", "20 Newsgroups", "TF-IDF text, 2000 features, 20 classes"),
        )
    ],
    *[
        dict(
            name=f"rff_stacking_{ds}",
            kind="line-multi",
            rows=lambda lang, pretty=pretty: kseries_rows(
                "rff_stacking.csv", "k", "series", "error", dataset=pretty
            ),
            opts={
                lang: dict(
                    title=f"{pretty}: RFF then JL keeps the kernel distance",
                    x_label="JL target dimension k",
                    y_label="Frobenius relative error",
                    subtitle="D=2000 Fourier features, then projected to k (log-log)",
                    width=620,
                    height=430,
                    log_x=True,
                    log_y=True,
                )
                for lang in ("en", "fr")
            },
        )
        for ds, pretty, sub in DS_META
    ],
    *[
        dict(
            name=f"rp_vs_pca_{ds}",
            kind="line-multi",
            rows=lambda lang, pretty=pretty: rp_pca_rows(pretty),
            opts={
                lang: dict(
                    title=f"{pretty}: random projection vs PCA",
                    x_label="target dimension k",
                    y_label="median distance distortion",
                    subtitle=f"{sub} (log x)",
                    width=620,
                    height=430,
                    log_x=True,
                )
                for lang in ("en", "fr")
            },
        )
        for ds, pretty, sub in DS_META
    ],
    *[
        dict(
            name=f"jl_concentration_{ds}",
            kind="line-multi",
            rows=lambda lang, pretty=pretty: kseries_rows(
                "jl_concentration.csv", "distortion", "k", "density", dataset=pretty
            ),
            opts={
                lang: dict(
                    title=f"{pretty}: distortion concentrates as k grows",
                    x_label="relative distortion of a squared distance",
                    y_label="density",
                    subtitle=sub,
                    width=620,
                    height=430,
                    x_domain=(-1.6, 1.6),
                    x_tick_step=0.2,
                    y_domain=(0.0, 6.5),
                    y_tick_step=0.5,
                    y_minor_step=0.1,
                )
                for lang in ("en", "fr")
            },
        )
        for ds, pretty, sub in DS_META
    ],
    *[
        dict(
            name=f"constructions_{ds}",
            kind="boxplot",
            rows=lambda lang, pretty=pretty: box_rows(
                "constructions_dist.csv",
                "k",
                "construction",
                "distortion",
                dataset=pretty,
            ),
            opts={
                lang: dict(
                    title=f"{pretty}: the three constructions agree",
                    x_label="target dimension k",
                    y_label="relative distortion",
                    subtitle=f"{sub} (log scale)",
                    width=620,
                    height=430,
                    log_y=True,
                )
                for lang in ("en", "fr")
            },
        )
        for ds, pretty, sub in DS_META
    ],
]


def build_one(fig: dict, lang: str) -> None:
    """Render one figure (given language) to SVG, then convert it to PDF."""
    stem = os.path.join(FIGDIR, fig["name"] + ("_fr" if lang == "fr" else ""))
    svg, pdf = stem + ".svg", stem + ".pdf"
    make_figure(fig["kind"], fig["rows"](lang), out=svg, **fig["opts"][lang])
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", pdf, svg], check=True)
    print(f"  wrote {os.path.basename(svg)} + {os.path.basename(pdf)}", flush=True)


def main() -> int:
    """CLI entry point: build the requested figures in the requested language(s)."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--run-sims",
        action="store_true",
        help="re-run the CLI simulations (needs the project env)",
    )
    ap.add_argument("--lang", choices=["fr", "en", "both"], default="en")
    ap.add_argument("--only", help="substring: build only matching figures")
    a = ap.parse_args()

    if a.run_sims:
        for s in SIMS:
            print(f"Running {s} ...", flush=True)
            subprocess.run(
                [sys.executable, "-m", f"random_projections.{s}"], check=True, cwd=ROOT
            )

    langs = ["fr", "en"] if a.lang == "both" else [a.lang]
    figs = [f for f in FIGURES if not a.only or a.only in f["name"]]
    for fig in figs:
        for lang in langs:
            print(f"[{fig['name']}] ({lang})", flush=True)
            build_one(fig, lang)
    print(f"\nDone: {len(figs)} figure(s) x {len(langs)} lang -> {FIGDIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
