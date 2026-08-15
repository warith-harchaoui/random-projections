"""Random projection versus PCA: when each one preserves distances better.

Principal component analysis keeps the k directions of largest variance, which is
the right thing to do when the data really live near a low-dimensional subspace:
almost all of every pairwise distance lies in the top directions, so PCA keeps it
and a random projection only adds noise. It is the wrong thing when the variance is
spread over many directions: PCA then throws away a fraction of every distance and
systematically shrinks it, while a random projection preserves distances without
bias at the same target dimension. This script measures both on each of the four
real datasets and reports the median relative distortion of the pairwise distances
as k grows, so each dataset's own spectrum decides which method wins.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import csv

import numpy as np

from random_projections.datasets import DATASETS, PRETTY, load_points
from random_projections.paths import data


def _median_distortion(X: np.ndarray, Z: np.ndarray) -> float:
    """Median over pairs of ``|dist_Z - dist_X| / dist_X``."""
    iu = np.triu_indices(X.shape[0], k=1)
    dx = np.linalg.norm(X[iu[0]] - X[iu[1]], axis=1)
    dz = np.linalg.norm(Z[iu[0]] - Z[iu[1]], axis=1)
    return float(np.median(np.abs(dz - dx) / dx))


def pca_distortion(X: np.ndarray, k: int) -> float:
    """Project onto the top-k principal components, then measure distance distortion."""
    Xc = X - X.mean(axis=0, keepdims=True)  # centering leaves distances unchanged
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    return _median_distortion(X, Xc @ vt[:k].T)


def rp_distortion(
    X: np.ndarray, k: int, trials: int, rng: np.random.Generator
) -> float:
    """Random Gaussian projection (unbiased for distances), averaged over trials."""
    d = X.shape[1]
    return float(
        np.mean(
            [
                _median_distortion(X, X @ rng.normal(0.0, 1.0 / np.sqrt(k), (k, d)).T)
                for _ in range(trials)
            ]
        )
    )


def run_demo(n: int = 300, trials: int = 8) -> None:
    """Write ``rp_vs_pca.csv`` (dataset, method, k, distortion) for all datasets."""
    ks = [8, 16, 32, 64, 128, 256]
    with open(data("rp_vs_pca.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "method", "k", "distortion"])
        for name in DATASETS:
            X = load_points(name, n=n, seed=0)
            rng = np.random.default_rng(1)  # projections independent of the data
            print(f"{PRETTY[name]}: X={X.shape}")
            for k in ks:
                pca = pca_distortion(X, k)
                rp = rp_distortion(X, k, trials, rng)
                w.writerow([PRETTY[name], "PCA", k, f"{pca:.6f}"])
                w.writerow([PRETTY[name], "random projection", k, f"{rp:.6f}"])
                print(f"  k={k:4d}  PCA={pca:.3f}  RP={rp:.3f}")
    print("Saved to rp_vs_pca.csv")


if __name__ == "__main__":
    run_demo()
