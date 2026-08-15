"""Tests for the optimization-based Johnson-Lindenstrauss projection."""

from __future__ import annotations

import numpy as np
import torch

from random_projections.optimized_jl import (
    LearnedJLProjection,
    max_distortion,
    random_gaussian_distortion,
)


def _unit_norm_dataset(n: int, d: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X


def test_max_distortion_zero_for_exact_scaled_identity() -> None:
    """A properly scaled identity matrix has zero distortion on unit vectors."""
    k = 8
    X = torch.tensor(_unit_norm_dataset(5, k), dtype=torch.float32)
    A = torch.eye(k) * np.sqrt(k)  # A / sqrt(k) == identity
    assert max_distortion(A, X, k).item() < 1e-5


def test_random_gaussian_distortion_shape_and_nonnegativity() -> None:
    """Random Gaussian trial distortions have the requested shape and are >= 0."""
    X = _unit_norm_dataset(20, 50)
    distortions = random_gaussian_distortion(X, k=10, trials=25, seed=0)
    assert distortions.shape == (25,)
    assert np.all(distortions >= 0.0)


def test_learned_projection_output_shapes() -> None:
    """Fitting produces a projection matrix and transform of the expected shape."""
    n, d, k = 15, 30, 6
    X = _unit_norm_dataset(n, d)
    projector = LearnedJLProjection(n_components=k, iters=20, seed=0)
    Z = projector.fit_transform(X)
    assert projector.components_.shape == (k, d)
    assert Z.shape == (n, k)
    assert len(projector.distortion_trace_) == 20
    assert len(projector.sigma2_trace_) == 20


def test_learned_projection_reduces_distortion_below_random_average() -> None:
    """Enough optimization steps beat the average random Gaussian distortion."""
    n, d, k = 20, 60, 10
    X = _unit_norm_dataset(n, d, seed=1)
    projector = LearnedJLProjection(n_components=k, iters=800, seed=0)
    projector.fit(X)
    learned = max_distortion(
        torch.tensor(projector.M_, dtype=torch.float32),
        torch.tensor(X, dtype=torch.float32),
        k,
    ).item()
    random_distortions = random_gaussian_distortion(X, k, trials=200, seed=0)
    assert learned < random_distortions.mean()
