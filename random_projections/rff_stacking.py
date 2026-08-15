"""Stacking the two guarantees: random Fourier features, then a JL projection.

Random Fourier features turn a shift-invariant kernel into an explicit map
z: R^d -> R^D whose Euclidean distances approximate the kernel-induced distance
d_K. Because the z(x_i) are then an ordinary point cloud in R^D, a
Johnson-Lindenstrauss projection R can compress them to R^k with k chosen from the
number of points n alone, not from D. The composed map f = R . z should therefore
approximate the same kernel distance d_K at a target dimension k that does not
depend on D.

Here we check it: on one set of points we compute the true squared kernel distance
d_K^2 = 2 - 2 k(x, y), build D = 2000 random Fourier features, then project them to
k dimensions with a random Gaussian matrix and measure the Frobenius relative error
of the composed squared distances against d_K^2 as k grows. The error falls with k
toward the floor set by the finite-D Fourier approximation itself.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import csv

import numpy as np

from random_projections.datasets import DATASETS, PRETTY, load_points
from random_projections.paths import data
from random_projections.random_fourier_features import (
    RandomFourierFeatures,
    median_gamma,
    rbf_kernel,
)


def _sq_dists(Y: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(Y.shape[0], k=1)
    return ((Y[iu[0]] - Y[iu[1]]) ** 2).sum(axis=1)


def _frob_rel_error(approx: np.ndarray, target: np.ndarray) -> float:
    return float(np.linalg.norm(approx - target) / np.linalg.norm(target))


def run_demo(n: int = 200, big_d: int = 2000, trials: int = 6) -> None:
    """Write ``rff_stacking.csv`` (dataset, k, series, error) over the four datasets."""
    ks = [4, 8, 16, 32, 64, 128, 256]
    with open(data("rff_stacking.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "k", "series", "error"])
        for name in DATASETS:
            X = load_points(name, n=n, seed=0)
            gamma = median_gamma(X)
            iu = np.triu_indices(X.shape[0], k=1)
            kern = rbf_kernel(X, X, gamma=gamma)
            dk_sq = (2.0 - 2.0 * kern)[iu]  # true squared kernel distances
            rff = RandomFourierFeatures(n_components=big_d, gamma=gamma, seed=0)
            z = rff.fit_transform(X)
            rff_floor = _frob_rel_error(_sq_dists(z), dk_sq)  # finite-D floor
            rng = np.random.default_rng(1)  # projections independent of the data
            print(f"{PRETTY[name]}: gamma={gamma:.3g}, floor={rff_floor:.4f}")
            for k in ks:
                errs = [
                    _frob_rel_error(
                        _sq_dists(z @ rng.normal(0.0, 1.0 / np.sqrt(k), (k, big_d)).T),
                        dk_sq,
                    )
                    for _ in range(trials)
                ]
                w.writerow([PRETTY[name], k, "RFF then JL", f"{np.mean(errs):.6f}"])
                w.writerow([PRETTY[name], k, "RFF only (D=2000)", f"{rff_floor:.6f}"])
                print(f"  k={k:4d}  RFF->JL error={np.mean(errs):.4f}")
    print("Saved to rff_stacking.csv")


if __name__ == "__main__":
    run_demo()
