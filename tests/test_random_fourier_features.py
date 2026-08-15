"""Tests for the random Fourier feature approximation of the Gaussian kernel."""

from __future__ import annotations

import numpy as np

from random_projections.random_fourier_features import (
    RandomFourierFeatures,
    approximation_error,
    distance_approximation_error,
    kernel_induced_sq_distances,
    rbf_kernel,
)


def _dataset(n: int, d: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d))


def test_rbf_kernel_diagonal_is_one() -> None:
    """A kernel built from a probability distribution has k(x, x) = 1."""
    X = _dataset(10, 5)
    K = rbf_kernel(X, X, gamma=0.7)
    np.testing.assert_allclose(np.diag(K), 1.0, atol=1e-8)


def test_rbf_kernel_symmetric() -> None:
    """The Gaussian kernel matrix is symmetric."""
    X = _dataset(10, 5)
    K = rbf_kernel(X, X, gamma=0.7)
    np.testing.assert_allclose(K, K.T, atol=1e-8)


def test_random_fourier_features_output_shape() -> None:
    """The feature map has one row per sample and n_components columns."""
    X = _dataset(12, 6)
    Z = RandomFourierFeatures(n_components=50, gamma=0.5, seed=0).fit_transform(X)
    assert Z.shape == (12, 50)


def test_kernel_induced_sq_distances_diagonal_zero_and_symmetric() -> None:
    """The induced squared-distance matrix has a zero diagonal and is symmetric."""
    X = _dataset(10, 5)
    K = rbf_kernel(X, X, gamma=0.7)
    D = kernel_induced_sq_distances(K)
    np.testing.assert_allclose(np.diag(D), 0.0, atol=1e-8)
    np.testing.assert_allclose(D, D.T, atol=1e-8)


def test_kernel_induced_sq_distances_matches_two_minus_two_k() -> None:
    """For a normalized kernel, d_K(x, y)^2 reduces to 2 - 2 k(x, y)."""
    X = _dataset(10, 5)
    K = rbf_kernel(X, X, gamma=0.7)
    D = kernel_induced_sq_distances(K)
    np.testing.assert_allclose(D, 2.0 - 2.0 * K, atol=1e-8)


def test_kernel_approximation_error_decreases_with_more_components() -> None:
    """More random features give a tighter kernel approximation."""
    X = _dataset(60, 8)
    err_few = approximation_error(X, n_components=5, gamma=0.5, seed=0)
    err_many = approximation_error(X, n_components=1000, gamma=0.5, seed=0)
    assert err_many < err_few


def test_distance_approximation_error_decreases_with_more_components() -> None:
    """More random features give a tighter induced-distance approximation."""
    X = _dataset(60, 8)
    err_few = distance_approximation_error(X, n_components=5, gamma=0.5, seed=0)
    err_many = distance_approximation_error(X, n_components=1000, gamma=0.5, seed=0)
    assert err_many < err_few
