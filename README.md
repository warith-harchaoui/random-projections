# Random Projections

Take a dataset that lives in thousands of dimensions and multiply every point by
a single matrix whose entries are drawn at random. The result lives in far fewer
dimensions, yet the distance between any two points barely changes. No inspection
of the data is needed, and the guarantee holds for any dataset. That surprising
fact is the Johnson-Lindenstrauss lemma (JL), and it is the reason a random
projection is a standard, cheap first step before nearest-neighbour search,
clustering, and large-scale learning.

This repository is a written note on random projections together with the code
that produces its every figure. The note is in `doc/`. Each claim it makes is
checked by a small experiment, and, so the reader can trust the numbers, every
experiment runs on the same four real, high-dimensional datasets rather than on
synthetic toys.

## The four datasets

All experiments use the same real datasets, fetched once from OpenML and cached
locally (see `random_projections/datasets.py`):

| Dataset       | Features | Classes | What it is                                  |
| ------------- | -------- | ------- | ------------------------------------------- |
| Bioresponse   | 1776     | 2       | molecular descriptors, predict a response   |
| Gina          | 970      | 2       | an AutoML-challenge digit task, tabularised |
| Christine     | 1636     | 2       | an AutoML-challenge dense table             |
| 20 Newsgroups | 2000     | 20      | the top TF-IDF features of newsgroup text   |

They span two regimes on purpose: dense numeric tables and sparse text.

## What the experiments show

Each module writes a table to `data/`, which the figures then read.

| Module                          | Question it answers                                                         |
| ------------------------------- | --------------------------------------------------------------------------- |
| `constructions_compare.py`      | Dense, sparse, and sign matrices all give the same distortion.              |
| `jl_concentration.py`           | The distortion tightens like `1/sqrt(k)` as the target dimension `k` grows. |
| `rp_vs_pca.py`                  | When a random projection beats principal component analysis (PCA), and when it does not. |
| `random_fourier_features.py`    | Random Fourier features (RFF) approximate a kernel as their number grows.   |
| `rff_stacking.py`               | Stacking RFF then a JL projection preserves the kernel geometry.            |
| `optimized_jl.py`               | A projection learned by optimisation beats a thousand random draws.         |
| `distance_matrix_comparison.py` | A learned map keeps the whole pairwise-distance matrix.                     |
| `deep_random_projection.py`     | A deep network preserves distances with random weights, and better once trained. |
| `benchmark.py`                  | Every method scored by a `k`-nearest-neighbours (`k`-NN) classifier.        |
| `patch_contrastive.py`          | A PatchNCE-trained encoder beats raw pixels at recognizing a jittered patch. |

## Layout

```
random_projections/   the library and the experiment scripts
data/                 tables the experiments write (read by the figures)
dataset_cache/        the cached datasets (.npz)
figures/              build_figures.py and the rendered PDFs
doc/                  the LaTeX note and its bibliography
tests/                pytest suite
```

## Install

```bash
pip install -r requirements.txt      # numpy, torch, scipy, scikit-learn
pip install -e .                     # optional: import random_projections anywhere
```

## Run

Every experiment runs as a module and writes its table to `data/`:

```bash
python -m random_projections.datasets_cache   # once, to fetch and cache the data
python -m random_projections.benchmark        # any experiment, same pattern
```

Rebuild the figures from the tables in `data/` (this uses
[sprezzature-figures](https://github.com/warith-harchaoui/sprezzature-figures),
hand-authored SVG, no matplotlib and no Vega):

```bash
~/sprezzature-figures/.venv/bin/python figures/build_figures.py --lang en
```

Build the note:

```bash
cd doc && tectonic RANDOM-PROJECTIONS-en.tex
```

A companion note, `doc/PATCH-DISTANCE-en.tex`, takes the same distance
question to image patches with a single-image PatchNCE experiment
(`random_projections/patch_contrastive.py`); it builds the same way.

Copy-and-paste API examples are in [`EXAMPLES.md`](EXAMPLES.md). Engineering and
writing conventions are in [`CODING.md`](CODING.md).

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## License

BSD-3-Clause.

## Author

Warith Harchaoui, <https://warith-harchaoui.github.io/>.
