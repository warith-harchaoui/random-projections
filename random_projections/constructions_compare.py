"""The three Johnson-Lindenstrauss constructions give the same distortion.

The dense Gaussian matrix, the sparse Achlioptas matrix (s=3, two thirds of the
entries zero), and the plain sign matrix (s=1, entries plus/minus 1/sqrt(k)) all
keep the same (1 +/- epsilon) guarantee at the same target dimension. Here we
check it on real data: on a standardized subsample of each of Bioresponse, Gina,
Christine, and 20 Newsgroups, we measure the relative distortion of the pairwise
squared distances
for each construction as the target dimension k grows. We export both the median
summary and the full per-pair distribution, so the figure can be a box plot: at
every k the three boxes sit on top of one another and all shrink like 1/sqrt(k);
the sparse and sign matrices, far cheaper to store and apply, are no worse than the
dense Gaussian one.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import csv

import numpy as np

from random_projections.datasets import DATASETS, PRETTY, load_points, sample_pair_diffs
from random_projections.paths import data


def _draw(kind: str, k: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """One projection matrix of the given construction, unbiased scaling."""
    if kind == "gaussian":
        return rng.normal(0.0, 1.0 / np.sqrt(k), size=(k, d))
    if (
        kind == "sparse"
    ):  # Achlioptas s = 3: +-sqrt(3/k) with prob 1/6 each, 0 with prob 2/3
        return np.sqrt(3.0 / k) * rng.choice(
            [1.0, 0.0, -1.0], size=(k, d), p=[1 / 6, 2 / 3, 1 / 6]
        )
    if kind == "sign":  # s = 1: +-1/sqrt(k) equiprobable
        return rng.choice([1.0, -1.0], size=(k, d)) / np.sqrt(k)
    raise ValueError(kind)


def _distortions(diff: np.ndarray, kind: str, k: int, rng: np.random.Generator):
    """Per-pair relative squared-distance distortions for one random draw."""
    d = diff.shape[1]
    target = (diff**2).sum(axis=1)
    out = ((diff @ _draw(kind, k, d, rng).T) ** 2).sum(axis=1)
    return np.abs(out / target - 1.0)


def typical_distortion(diff, kind, k, trials, rng) -> float:
    """Median (over pairs and trials) of the relative squared-distance distortion.

    The median rather than the mean: at very small k the ratio has a heavy right
    tail (a chi-squared with few degrees of freedom), so the mean is dominated by
    rare huge values and hides the fact that the three constructions agree.
    """
    return float(
        np.mean([np.median(_distortions(diff, kind, k, rng)) for _ in range(trials)])
    )


def distortion_samples(diff, kind, k, trials, rng, n_samples: int = 300) -> np.ndarray:
    """Return a per-pair distortion subsample (pooled over draws) for the box plot."""
    pooled = np.concatenate([_distortions(diff, kind, k, rng) for _ in range(trials)])
    if pooled.size > n_samples:
        pooled = pooled[rng.choice(pooled.size, size=n_samples, replace=False)]
    return pooled


def run_demo(n: int = 300, trials: int = 8) -> None:
    """Write the summary and distribution CSVs for the three constructions.

    ``constructions_compare.csv`` (dataset, k, construction, distortion) holds the
    median per box; ``constructions_dist.csv`` holds a sample of the raw per-pair
    distortions for the box plot. Both run over the three real datasets.
    """
    ks = [8, 32, 128, 512]
    kinds = {
        "gaussian": "Gaussian dense",
        "sparse": "Achlioptas sparse (s=3)",
        "sign": "signs (s=1)",
    }
    with (
        open(data("constructions_compare.csv"), "w", newline="") as f,
        open(data("constructions_dist.csv"), "w", newline="") as fd,
    ):
        w, wd = csv.writer(f), csv.writer(fd)
        w.writerow(["dataset", "k", "construction", "distortion"])
        wd.writerow(["dataset", "k", "construction", "distortion"])
        for name in DATASETS:
            X = load_points(name, n=n, seed=0)
            diff = sample_pair_diffs(X, n_pairs=3000, seed=2)
            rng = np.random.default_rng(1)  # projections independent of the data
            print(f"{PRETTY[name]}: X={X.shape}, {diff.shape[0]} sampled pairs")
            for k in ks:
                for kind, label in kinds.items():
                    dist = typical_distortion(diff, kind, k, trials, rng)
                    w.writerow([PRETTY[name], k, label, f"{dist:.6f}"])
                    for v in distortion_samples(diff, kind, k, trials, rng):
                        wd.writerow([PRETTY[name], k, label, f"{v:.6f}"])
                    print(f"  k={k:4d}  {label:26s}  distortion={dist:.4f}")
    print("Saved constructions_compare.csv and constructions_dist.csv")


if __name__ == "__main__":
    run_demo()
