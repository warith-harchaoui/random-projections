"""Fetch the benchmark datasets once and cache them locally as .npz files.

OpenML downloads are slow and flaky, so we fetch each dataset a single time and
store a dense float32 feature matrix and integer labels under ``dataset_cache/``.
The benchmark then loads from the cache and never touches the network. The four
datasets are real, higher-dimensional, and drawn from the TabICL/OpenML lineage,
unlike the low-rank MNIST-style digits.
"""

from __future__ import annotations

import os

import numpy as np

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset_cache")
os.makedirs(CACHE, exist_ok=True)


def _save(name: str, X: np.ndarray, y: np.ndarray) -> None:
    path = os.path.join(CACHE, name + ".npz")
    np.savez_compressed(path, X=X.astype(np.float32), y=y.astype(np.int64))
    n_classes = len(set(y.tolist()))
    print(f"cached {name}: X={X.shape} classes={n_classes} -> {path}", flush=True)


def _openml(name: str, dataset_id: int) -> None:
    if os.path.exists(os.path.join(CACHE, name + ".npz")):
        print(f"{name}: already cached", flush=True)
        return
    from sklearn.datasets import fetch_openml

    d = fetch_openml(data_id=dataset_id, as_frame=False, parser="liac-arff")
    X = np.asarray(d.data, dtype=np.float64)
    _, y = np.unique(np.asarray(d.target), return_inverse=True)
    _save(name, X, y)


def cache_newsgroups() -> None:
    """Cache the 2000 most informative TF-IDF features of 20 Newsgroups."""
    if os.path.exists(os.path.join(CACHE, "newsgroups.npz")):
        print("newsgroups: already cached", flush=True)
        return
    from sklearn.datasets import fetch_20newsgroups_vectorized
    from sklearn.feature_selection import SelectKBest, chi2

    train = fetch_20newsgroups_vectorized(subset="train")
    # 130k sparse features are too many for the dense methods; keep the 2000 most
    # informative (chi-squared) and densify. Still high-dimensional and real text.
    Xk = SelectKBest(chi2, k=2000).fit_transform(train.data, train.target)
    _save("newsgroups", np.asarray(Xk.todense()), train.target)


if __name__ == "__main__":
    # OpenML data ids: Bioresponse=45019, gina=41158, christine=41142.
    for name, did in (("bioresponse", 45019), ("gina", 41158), ("christine", 41142)):
        try:
            _openml(name, did)
        except Exception as exc:  # noqa: BLE001
            print(f"{name}: FAILED {type(exc).__name__}: {str(exc)[:120]}", flush=True)
    try:
        cache_newsgroups()
    except Exception as exc:  # noqa: BLE001
        print(f"newsgroups: FAILED {type(exc).__name__}: {str(exc)[:120]}", flush=True)
    print("done", flush=True)
