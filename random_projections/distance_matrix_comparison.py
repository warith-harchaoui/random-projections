"""Compare pairwise distance matrices before and after a JL projection.

Companion to :mod:`optimized_jl`: on each of the four real datasets it learns a
linear projection that preserves pairwise distances (see
:func:`fit_pairwise_projection`), then exports the ambient pairwise Euclidean
distance matrix side by side with the one induced in the projected space
(``k=32``), so the two can be plotted as matching heatmaps, plus a before-vs-after
scatter comparing the learned map to a random one, with pairs tagged same-class or
different-class from the real labels.

Both matrices are reordered with the same permutation, obtained by
agglomerative hierarchical clustering (average linkage) with the
optimal-leaf-ordering refinement of Bar-Joseph, Gifford & Jaakkola
(2001) on the ambient-space distances. This is the standard
"clustermap" seriation: it groups points that sit close together into
contiguous blocks, so the two heatmaps show whether that neighborhood
structure survives the projection.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import csv

import numpy as np
import torch
from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
from scipy.spatial.distance import squareform

from random_projections.datasets import DATASETS, PRETTY, load_points_xy
from random_projections.paths import data


def seriation_order(D: np.ndarray) -> np.ndarray:
    """Leaf order from optimal-leaf-ordering hierarchical clustering.

    Parameters
    ----------
    D : np.ndarray, shape (n, n)
        A symmetric distance matrix with a zero diagonal.

    Returns
    -------
    np.ndarray, shape (n,)
        Row/column permutation such that nearby points end up
        adjacent, per the leaf order of the reordered dendrogram.
    """
    condensed = squareform(D, checks=False)
    Z = linkage(condensed, method="average")
    Z = optimal_leaf_ordering(Z, condensed)
    return leaves_list(Z)


def fit_pairwise_projection(
    X: np.ndarray, k: int, iters: int = 2500, lr: float = 1e-2, seed: int = 0
) -> np.ndarray:
    """Learn a linear ``k x d`` projection that preserves pairwise distances.

    Unlike the point-norm objective of :mod:`optimized_jl` (which reproduces the
    paper and only constrains the norms of the unit-norm points, so it can collapse
    small within-cluster distances), this minimizes the mean relative distortion of
    the squared pairwise distances directly, the quantity the before/after figures
    actually measure. Optimizing for that objective lets the learned map preserve
    both the small within-cluster and the large between-cluster distances, and beat a
    random Gaussian projection at the same ``k``.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, d)
        Unit-norm data points.
    k : int
        Target dimension.
    iters : int
        Number of Adam steps.
    lr : float
        Adam learning rate.
    seed : int
        Random seed for the initial matrix.

    Returns
    -------
    np.ndarray of shape (k, d)
        The projection matrix (already scaled by ``1 / sqrt(k)``): project with
        ``X @ components.T``.
    """
    torch.manual_seed(seed)
    X_t = torch.tensor(X, dtype=torch.float32)
    n = X.shape[0]
    iu = torch.triu_indices(n, n, offset=1)
    diff = X_t[iu[0]] - X_t[iu[1]]
    target = diff.pow(2).sum(dim=1)  # squared ambient distances
    A = torch.nn.Parameter(torch.randn(k, X.shape[1]) / (k**0.5))
    opt = torch.optim.Adam([A], lr=lr)
    for _ in range(iters):
        opt.zero_grad()
        out = (diff @ A.t()).pow(2).sum(dim=1) / k  # squared projected distances
        loss = ((out - target).abs() / target).mean()
        loss.backward()
        opt.step()
    return A.detach().numpy() / (k**0.5)


def run_demo(n: int = 100, k: int = 32, iters: int = 1500) -> None:
    """Export seriated before/after distance matrices for each of the four datasets.

    For each dataset a learned distance-preserving projection to ``k`` dimensions is
    fit, and the ambient and projected pairwise distance matrices are seriated with a
    shared permutation. Pairs are tagged same-class or different-class from the real
    labels (the real-data analogue of the within/between-cluster split). Writes
    ``distance_matrix_comparison.csv`` (heatmap cells), ``distance_scatter_compare.csv``
    (learned vs random, tagged by class), and a summary CSV, each with a ``dataset``
    column.
    """
    fmat = open(data("distance_matrix_comparison.csv"), "w", newline="")
    fcmp = open(data("distance_scatter_compare.csv"), "w", newline="")
    fsum = open(data("distance_matrix_comparison_summary.csv"), "w", newline="")
    wmat, wcmp, wsum = csv.writer(fmat), csv.writer(fcmp), csv.writer(fsum)
    wmat.writerow(["dataset", "panel", "row", "col", "distance"])
    wcmp.writerow(["dataset", "d_ambient", "d_projected", "projection", "pair"])
    wsum.writerow(["dataset", "metric", "value"])

    for name in DATASETS:
        X, y = load_points_xy(name, n=n, seed=0)
        d = X.shape[1]
        components = fit_pairwise_projection(X, k, iters=iters, seed=0)
        Z = X @ components.T
        D_before = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
        D_after = np.linalg.norm(Z[:, None, :] - Z[None, :, :], axis=-1)

        rng = np.random.default_rng(1)  # a plain random projection, for comparison
        Z_random = X @ rng.normal(0.0, 1.0 / np.sqrt(k), size=(k, d)).T
        D_after_random = np.linalg.norm(
            Z_random[:, None, :] - Z_random[None, :, :], axis=-1
        )

        order = seriation_order(D_before)
        D_before_sorted = D_before[np.ix_(order, order)]
        D_after_sorted = D_after[np.ix_(order, order)]

        iu = np.triu_indices(n, k=1)
        correlation = float(np.corrcoef(D_before[iu], D_after[iu])[0, 1])
        relative_error = float(
            np.linalg.norm(D_after[iu] - D_before[iu]) / np.linalg.norm(D_before[iu])
        )
        print(
            f"{PRETTY[name]}: k={k}, corr={correlation:.4f}, "
            f"rel_err={relative_error:.4f}"
        )

        pretty = PRETTY[name]
        for i in range(n):
            for j in range(n):
                wmat.writerow([pretty, "initial", i, j, D_before_sorted[i, j]])
                wmat.writerow([pretty, "projected", i, j, D_after_sorted[i, j]])
        wsum.writerow([pretty, "pairwise_distance_correlation", correlation])
        wsum.writerow([pretty, "pairwise_distance_relative_error", relative_error])

        # Pairs tagged same-class / different-class from the real labels.
        same = y[iu[0]] == y[iu[1]]
        for after, proj in ((D_after, "learned"), (D_after_random, "random")):
            for a, b, s in zip(D_before[iu], after[iu], same, strict=True):
                regime = "same class" if s else "different class"
                wcmp.writerow([pretty, f"{a:.6f}", f"{b:.6f}", proj, regime])

    for fh in (fmat, fcmp, fsum):
        fh.close()
    print("Saved distance-matrix comparison CSVs (4 datasets)")


if __name__ == "__main__":
    run_demo()
