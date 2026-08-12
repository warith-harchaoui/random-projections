"""The four real datasets every experiment in the note runs on.

Bioresponse, Gina, Christine, and 20 Newsgroups (cached by :mod:`datasets_cache`).
No MNIST, no synthetic data: every figure is computed on these same four real,
high-dimensional sets so the whole note speaks about real geometry. Features are
standardized (zero mean, unit variance per column, fit on the sample) and, for the
distortion experiments, a fixed subsample of points is used so pairwise-distance
computations stay tractable and comparable across figures.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import os

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset_cache")

# Canonical order, keys, pretty names, and one-line descriptors used everywhere.
DATASETS = ("bioresponse", "gina", "christine", "newsgroups")
PRETTY = {
    "bioresponse": "Bioresponse",
    "gina": "Gina",
    "christine": "Christine",
    "newsgroups": "20 Newsgroups",
}
SUBTITLE = {
    "bioresponse": "molecular descriptors, 419 features, binary",
    "gina": "AutoML challenge, 970 features, binary",
    "christine": "AutoML challenge, 1636 features, binary",
    "newsgroups": "TF-IDF text, 2000 features, 20 classes",
}


def _raw(name: str) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(os.path.join(CACHE, name + ".npz"))
    return data["X"].astype(np.float64), data["y"]


def load_points(name: str, n: int = 300, seed: int = 0) -> np.ndarray:
    """Return a standardized ``n``-point subsample for unsupervised distortion work.

    Returns the feature matrix only (labels are irrelevant to distance
    preservation). Standardization is fit on the returned sample.
    """
    X, y = _raw(name)
    if X.shape[0] > n:
        X, _, _, _ = train_test_split(X, y, train_size=n, random_state=seed, stratify=y)
    return StandardScaler().fit_transform(X)


def load_points_xy(
    name: str, n: int = 100, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Standardized ``n``-point subsample with labels (for class-tagged pairs)."""
    X, y = _raw(name)
    if X.shape[0] > n:
        X, _, y, _ = train_test_split(X, y, train_size=n, random_state=seed, stratify=y)
    return StandardScaler().fit_transform(X), y


def load_supervised(
    name: str, n_max: int = 1500, test_size: float = 0.3, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Standardized train/test split for the supervised benchmark and RP-vs-PCA."""
    X, y = _raw(name)
    if X.shape[0] > n_max:
        X, _, y, _ = train_test_split(
            X, y, train_size=n_max, random_state=seed, stratify=y
        )
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    scaler = StandardScaler().fit(Xtr)
    return scaler.transform(Xtr), scaler.transform(Xte), ytr, yte


def pairwise_diffs(X: np.ndarray) -> np.ndarray:
    """All unordered pair difference vectors ``x_i - x_j`` (i < j) of ``X``."""
    iu = np.triu_indices(X.shape[0], k=1)
    return X[iu[0]] - X[iu[1]]


def sample_pair_diffs(
    X: np.ndarray, n_pairs: int = 3000, seed: int = 0
) -> np.ndarray:
    """``n_pairs`` random distinct-pair difference vectors of ``X``.

    Distortion is a per-pair quantity, so a fixed sample of pairs is enough and
    keeps the projection matmuls cheap on high-dimensional real data (materializing
    all O(n^2) pairs would be far larger and no more informative).
    """
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    i = rng.integers(0, n, size=n_pairs)
    j = rng.integers(0, n, size=n_pairs)
    ok = i != j
    return X[i[ok]] - X[j[ok]]
