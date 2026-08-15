"""One benchmark, every method, on real high-dimensional tabular data.

We replaced the old 8x8 handwritten-digits set (64 features, nearly low-rank, the
easy case that flatters PCA) with real, higher-dimensional tabular datasets from
the same OpenML/TabICL lineage used to evaluate modern tabular models. Each is
cached once by :mod:`datasets_cache` and loaded from disk here, so the benchmark
never touches the network:

* ``bioresponse`` -- molecular descriptors predicting a biological response
  (binary), a few hundred real-valued features;
* ``gina`` -- an AutoML-challenge digit-discrimination task recast as 970 tabular
  features (binary);
* ``christine`` -- an AutoML-challenge dataset with 1636 dense features (binary);
* ``newsgroups`` -- the 2000 most informative TF-IDF features of 20 Newsgroups
  (twenty classes), the text / feature-hashing regime where projections shine.

For each dataset we reduce it to ``k`` dimensions with every method in this note
and measure how well a plain k-nearest-neighbors classifier does on held-out data
as a function of ``k``. The classifier is deliberately simple, so the accuracy
reflects the embedding, not a clever model. The methods, all implemented in this
repository except the data loader and the k-NN scorer, are:

* PCA: the top-k principal directions of the centered training data.
* Truncated SVD: the top-k singular directions of the raw training data.
* Random Gaussian projection and sparse (Achlioptas) projection: data-oblivious.
* Random Fourier features then a JL projection: approximate the RBF kernel with
  D features, then compress to k, so k-NN runs on the kernel geometry.
* Deep random projection, the same network trained label-free to preserve a
  denoised (PCA) geometry, and a supervised variant trained directly on the
  class labels with a contrastive loss.

The point is comparative and honest. On these genuinely high-dimensional sets the
data-oblivious projections are far more competitive than on the low-rank digits,
which is exactly the regime where random projections are the right tool. We report
whatever actually happens.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import csv
import os

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, normalize

from random_projections.deep_random_projection import DeepRandomProjection
from random_projections.paths import CACHE, data
from random_projections.random_fourier_features import RandomFourierFeatures

# Real, higher-dimensional tabular datasets, in the OpenML/TabICL lineage.
DATASETS = ("bioresponse", "gina", "christine", "newsgroups")


def _knn_accuracy(
    Z_train: np.ndarray, Z_test: np.ndarray, y_train: np.ndarray, y_test: np.ndarray
) -> float:
    clf = KNeighborsClassifier(n_neighbors=5).fit(Z_train, y_train)
    return float(clf.score(Z_test, y_test))


def _pca(
    Xtr: np.ndarray, Xte: np.ndarray, k: int, center: bool
) -> tuple[np.ndarray, np.ndarray]:
    mu = Xtr.mean(axis=0, keepdims=True) if center else 0.0
    _, _, vt = np.linalg.svd(Xtr - mu, full_matrices=False)
    v = vt[:k].T
    return (Xtr - mu) @ v, (Xte - mu) @ v


def _rp(Xtr: np.ndarray, Xte: np.ndarray, k: int, kind: str, rng: np.random.Generator):
    d = Xtr.shape[1]
    if kind == "gaussian":
        r = rng.normal(0.0, 1.0 / np.sqrt(k), size=(k, d))
    else:  # Achlioptas s = 3
        r = np.sqrt(3.0 / k) * rng.choice(
            [1.0, 0.0, -1.0], size=(k, d), p=[1 / 6, 2 / 3, 1 / 6]
        )
    return Xtr @ r.T, Xte @ r.T


def _rff_jl(
    Xtr: np.ndarray,
    Xte: np.ndarray,
    k: int,
    gamma: float,
    big_d: int,
    rng: np.random.Generator,
):
    rff = RandomFourierFeatures(n_components=big_d, gamma=gamma, seed=0)
    ztr, zte = rff.fit_transform(Xtr), rff.transform(Xte)
    r = rng.normal(0.0, 1.0 / np.sqrt(k), size=(k, big_d))
    return ztr @ r.T, zte @ r.T


def _pca_scores(X: np.ndarray, r: int) -> np.ndarray:
    """Top-``r`` principal-component scores of ``X`` (label-free denoised geometry)."""
    mu = X.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(X - mu, full_matrices=False)
    return (X - mu) @ vt[:r].T


def _deep(
    Xtr: np.ndarray,
    Xte: np.ndarray,
    k: int,
    mode: str,
    ytr: np.ndarray | None = None,
    fit_cap: int = 600,
):
    d = Xtr.shape[1]
    # The pairwise objective is fit on a capped subsample of the training rows
    # (all pairs among them are used); the learned map then transforms both splits.
    fit_X = Xtr if Xtr.shape[0] <= fit_cap else Xtr[:fit_cap]
    if mode == "trained":
        # Preserve the *cosine* geometry of the top-k principal-component scores:
        # a label-free denoised target (PCA), read on the unit sphere, which beats
        # the raw Euclidean one on every dataset here. The map carries a normalized
        # output head so it can actually represent that spherical geometry. A wider
        # net trained on all rows for longer closes most of the gap to the cosine-PCA
        # ceiling (in particular on the sparse-text set).
        net = DeepRandomProjection(
            d, k, hidden=256, depth=3, seed=0, normalize_output=True
        )
        big = Xtr if Xtr.shape[0] <= 900 else Xtr[:900]
        target = normalize(_pca_scores(Xtr, k)[: big.shape[0]])
        net.fit(big, iters=1300, train_weights=True, target=target)
    elif mode == "supervised":
        # Same architecture and budget as "trained", but the objective now sees
        # the labels directly: a contrastive loss that pulls same-class points
        # together and pushes different-class points apart, instead of matching a
        # label-free geometric target. See DeepRandomProjection.fit_supervised.
        assert ytr is not None
        net = DeepRandomProjection(
            d, k, hidden=256, depth=3, seed=0, normalize_output=True
        )
        big = Xtr if Xtr.shape[0] <= 900 else Xtr[:900]
        y_big = ytr[: big.shape[0]]
        net.fit_supervised(big, y_big, iters=1300)
    else:  # "random": the fair baseline, output gain fit to the best global scale
        net = DeepRandomProjection(d, k, hidden=128, depth=3, seed=0)
        net.fit(fit_X, iters=400, train_weights=False)
    return net.transform(Xtr), net.transform(Xte)


def _load(name: str) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(os.path.join(CACHE, name + ".npz"))
    return data["X"].astype(np.float64), data["y"]


def _median_sq_dist(
    X: np.ndarray, rng: np.random.Generator, pairs: int = 2000
) -> float:
    """Median squared distance over random pairs: the RBF bandwidth heuristic."""
    n = X.shape[0]
    i = rng.integers(0, n, size=pairs)
    j = rng.integers(0, n, size=pairs)
    sq = ((X[i] - X[j]) ** 2).sum(axis=1)
    sq = sq[sq > 0]
    return float(np.median(sq))


def run_one(
    name: str, writer: csv.writer, n_max: int = 1500, big_d: int = 1024
) -> None:
    """Benchmark every method on one cached dataset, writing rows to ``writer``."""
    X, y = _load(name)
    if X.shape[0] > n_max:  # stratified subsample for a tractable, comparable size
        X, _, y, _ = train_test_split(
            X, y, train_size=n_max, random_state=0, stratify=y
        )
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.3, random_state=0, stratify=y
    )
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)

    rng = np.random.default_rng(1)  # projections independent of the data
    gamma = 1.0 / _median_sq_dist(Xtr, rng)  # RBF bandwidth from the data scale
    ks = [k for k in (8, 16, 32, 64, 128) if k < Xtr.shape[1]]
    full = _knn_accuracy(Xtr, Xte, ytr, yte)
    print(
        f"{name}: X={X.shape}, classes={len(set(y.tolist()))}, "
        f"full-dim ({Xtr.shape[1]}) k-NN accuracy = {full:.3f}, gamma={gamma:.3g}",
        flush=True,
    )

    def rp_mean(kind: str, k: int) -> float:
        return float(
            np.mean(
                [
                    _knn_accuracy(*_rp(Xtr, Xte, k, kind, rng), ytr, yte)
                    for _ in range(3)
                ]
            )
        )

    for k in ks:
        rows = {
            "PCA": _knn_accuracy(*_pca(Xtr, Xte, k, center=True), ytr, yte),
            "truncated SVD": _knn_accuracy(*_pca(Xtr, Xte, k, center=False), ytr, yte),
            "random Gaussian": rp_mean("gaussian", k),
            "sparse (Achlioptas)": rp_mean("sparse", k),
            "RFF then JL": _knn_accuracy(
                *_rff_jl(Xtr, Xte, k, gamma, big_d, rng), ytr, yte
            ),
            "deep random": _knn_accuracy(
                *_deep(Xtr, Xte, k, mode="random"), ytr, yte
            ),
            "deep trained": _knn_accuracy(
                *_deep(Xtr, Xte, k, mode="trained"), ytr, yte
            ),
            "deep trained (supervised)": _knn_accuracy(
                *_deep(Xtr, Xte, k, mode="supervised", ytr=ytr), ytr, yte
            ),
        }
        for method, acc in rows.items():
            writer.writerow([name, k, method, f"{acc:.4f}"])
        print(
            f"  k={k:3d}  " + "  ".join(f"{m}={a:.2f}" for m, a in rows.items()),
            flush=True,
        )


def run_demo() -> None:
    """Write ``benchmark.csv`` (dataset, k, method, accuracy) for every dataset."""
    torch.manual_seed(0)
    available = [n for n in DATASETS if os.path.exists(os.path.join(CACHE, n + ".npz"))]
    if not available:
        raise SystemExit("No cached datasets found; run datasets_cache.py first.")
    with open(data("benchmark.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "k", "method", "accuracy"])
        for name in available:
            run_one(name, w)
    print("Saved to benchmark.csv")


if __name__ == "__main__":
    run_demo()
