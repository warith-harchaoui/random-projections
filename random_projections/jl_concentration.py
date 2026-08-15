"""Johnson-Lindenstrauss concentration: the distortion tightens as k grows.

The lemma rests on a concentration bound: for a random Gaussian projection, the
ratio of a projected squared distance to its ambient value has mean 1, and its
spread around 1 shrinks as the target dimension k grows. Here we make that visible
on real data. On a standardized subsample of each of Bioresponse, Gina, Christine,
and 20 Newsgroups we form sampled pairwise ratios ||Rv||^2/||v||^2, subtract 1, and
histogram the result for several values of k. The distribution is wide and
heavy-tailed at small k and collapses into a sharp spike at 0 as k grows, which is
exactly the statement that distances are preserved with high probability.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import csv

import numpy as np

from random_projections.datasets import DATASETS, PRETTY, load_points, sample_pair_diffs
from random_projections.paths import data


def distortions(diff: np.ndarray, k: int, trials: int, rng: np.random.Generator):
    """Signed relative distortions of the squared distances, over pairs and trials."""
    d = diff.shape[1]
    target = (diff**2).sum(axis=1)
    out = []
    for _ in range(trials):
        R = rng.normal(0.0, 1.0 / np.sqrt(k), size=(k, d))
        out.append(((diff @ R.T) ** 2).sum(axis=1) / target - 1.0)
    return np.concatenate(out)


def run_demo(n: int = 250, trials: int = 6) -> None:
    """Write ``jl_concentration.csv`` (dataset, distortion bin center, k, density)."""
    ks = [8, 32, 128, 512]
    edges = np.linspace(-1.0, 1.5, 61)
    centers = 0.5 * (edges[:-1] + edges[1:])
    with open(data("jl_concentration.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "distortion", "k", "density"])
        for name in DATASETS:
            X = load_points(name, n=n, seed=0)
            diff = sample_pair_diffs(X, n_pairs=4000, seed=2)
            rng = np.random.default_rng(1)  # independent of the data stream
            print(f"{PRETTY[name]}: X={X.shape}")
            for k in ks:
                vals = distortions(diff, k, trials, rng)
                dens, _ = np.histogram(vals, bins=edges, density=True)
                print(f"  k={k:4d}  std={vals.std():.3f}")
                for c, den in zip(centers, dens, strict=True):
                    w.writerow([PRETTY[name], f"{c:.4f}", f"k = {k}", f"{den:.6f}"])
    print("Saved to jl_concentration.csv")


if __name__ == "__main__":
    run_demo()
