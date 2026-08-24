"""Approximate a shift-invariant kernel with an explicit random feature map.

Reproduces Rahimi & Recht, "Random Features for Large-Scale Kernel
Machines" (NIPS 2007): rather than paying the O(n^2) cost of a kernel
machine's Gram matrix, draw random frequencies from the kernel's own
Fourier transform (Bochner's theorem) and build a low-dimensional,
explicit feature map z(x) such that z(x)'z(y) approximates the kernel
k(x, y) directly. A linear method on z(X) then approximates the kernel
machine at a fraction of the cost.

This complements ``optimized_jl.py``: both draw structured random
matrices whose inner products approximate a target similarity, one
Euclidean (Johnson-Lindenstrauss), the other kernel-based (Bochner).

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import numpy as np

from random_projections.paths import data


def rbf_kernel(X: np.ndarray, Y: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Exact Gaussian (RBF) kernel matrix, ``k(x, y) = exp(-gamma ||x-y||^2)``.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples_X, n_features)
        First set of points.
    Y : np.ndarray of shape (n_samples_Y, n_features)
        Second set of points.
    gamma : float
        Kernel bandwidth parameter.

    Returns
    -------
    np.ndarray of shape (n_samples_X, n_samples_Y)
        Exact kernel matrix.
    """
    sq_dists = (X**2).sum(axis=1)[:, None] + (Y**2).sum(axis=1)[None, :] - 2 * X @ Y.T
    return np.exp(-gamma * np.maximum(sq_dists, 0.0))


class RandomFourierFeatures:
    """Explicit random feature map approximating the Gaussian kernel.

    Draws ``n_components`` frequencies ``omega ~ N(0, 2 * gamma * I)`` and
    phases ``b ~ Uniform(0, 2*pi)``, following the Bochner's-theorem
    construction of Rahimi & Recht (2007): ``z(x) = sqrt(2 / D) *
    cos(omega' x + b)``, so that ``E[z(x)' z(y)] = k(x, y)`` for the
    Gaussian kernel ``k(x, y) = exp(-gamma ||x - y||^2)``.

    Parameters
    ----------
    n_components : int
        Number of random features ``D``.
    gamma : float
        Kernel bandwidth parameter, matching :func:`rbf_kernel`.
    seed : int
        Random seed.

    Attributes
    ----------
    omega_ : np.ndarray of shape (n_features, n_components)
        Sampled random frequencies.
    b_ : np.ndarray of shape (n_components,)
        Sampled random phases.
    """

    def __init__(self, n_components: int, gamma: float = 1.0, seed: int = 0) -> None:
        self.n_components = n_components
        self.gamma = gamma
        self.seed = seed

    def fit(self, X: np.ndarray) -> RandomFourierFeatures:
        """Sample the random frequencies and phases for features of ``X``.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Data used only for its number of features.

        Returns
        -------
        RandomFourierFeatures
            The fitted instance (``self``), for chaining.
        """
        rng = np.random.default_rng(self.seed)
        n_features = X.shape[1]
        self.omega_ = rng.normal(
            0.0, np.sqrt(2 * self.gamma), size=(n_features, self.n_components)
        )
        self.b_ = rng.uniform(0.0, 2 * np.pi, size=self.n_components)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Map ``X`` to the random Fourier feature space.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Data points to map.

        Returns
        -------
        np.ndarray of shape (n_samples, n_components)
            Feature map ``z(X)``; ``z(X) @ z(Y).T`` approximates the
            Gaussian kernel matrix between ``X`` and ``Y``.
        """
        projection = X @ self.omega_ + self.b_
        return np.sqrt(2.0 / self.n_components) * np.cos(projection)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit on ``X``, then map it.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Data points to fit and map.

        Returns
        -------
        np.ndarray of shape (n_samples, n_components)
            Feature map ``z(X)``.
        """
        return self.fit(X).transform(X)


def approximation_error(
    X: np.ndarray, n_components: int, gamma: float = 1.0, seed: int = 0
) -> float:
    """Relative Frobenius error between the exact and the RFF-approximated Gram matrix.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
        Data points.
    n_components : int
        Number of random features ``D``.
    gamma : float
        Kernel bandwidth parameter.
    seed : int
        Random seed.

    Returns
    -------
    float
        ``||K_exact - K_approx||_F / ||K_exact||_F``.
    """
    K_exact = rbf_kernel(X, X, gamma=gamma)
    Z = RandomFourierFeatures(n_components, gamma=gamma, seed=seed).fit_transform(X)
    K_approx = Z @ Z.T
    return float(np.linalg.norm(K_exact - K_approx) / np.linalg.norm(K_exact))


def kernel_induced_sq_distances(K: np.ndarray) -> np.ndarray:
    """Squared distance matrix induced by a kernel's Gram matrix.

    The RKHS distance ``d_K(x, y)^2 = k(x, x) + k(y, y) - 2 k(x, y)`` is
    the squared Euclidean norm ``||phi(x) - phi(y)||^2`` between the
    kernel's own (implicit) feature-space lifts, so any Gram matrix,
    exact or approximated, induces a genuine Euclidean distance matrix.

    Parameters
    ----------
    K : np.ndarray of shape (n_samples, n_samples)
        A kernel (or approximated kernel) Gram matrix.

    Returns
    -------
    np.ndarray of shape (n_samples, n_samples)
        ``d_K(x_i, x_j)^2`` for every pair.
    """
    diag = np.diag(K)
    return np.maximum(diag[:, None] + diag[None, :] - 2 * K, 0.0)


def distance_approximation_error(
    X: np.ndarray, n_components: int, gamma: float = 1.0, seed: int = 0
) -> float:
    """Relative Frobenius error on the kernel-induced squared distances.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
        Data points.
    n_components : int
        Number of random features ``D``.
    gamma : float
        Kernel bandwidth parameter.
    seed : int
        Random seed.

    Returns
    -------
    float
        Relative Frobenius error between the exact and RFF-approximated
        ``d_K(x, y)^2`` matrices; equivalently, the error of treating
        ``||z(x) - z(y)||^2`` as a stand-in for the RKHS distance.
    """
    K_exact = rbf_kernel(X, X, gamma=gamma)
    Z = RandomFourierFeatures(n_components, gamma=gamma, seed=seed).fit_transform(X)
    K_approx = Z @ Z.T
    d_exact = kernel_induced_sq_distances(K_exact)
    d_approx = kernel_induced_sq_distances(K_approx)
    return float(np.linalg.norm(d_exact - d_approx) / np.linalg.norm(d_exact))


def median_gamma(X: np.ndarray, seed: int = 2, pairs: int = 2000) -> float:
    """RBF bandwidth from the data scale: 1 / median squared distance."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    i, j = rng.integers(0, n, pairs), rng.integers(0, n, pairs)
    sq = ((X[i] - X[j]) ** 2).sum(axis=1)
    sq = sq[sq > 0]
    return float(1.0 / np.median(sq))


def run_demo(n: int = 200) -> None:
    """Reproduce Rahimi & Recht's Claim 1 on each of the four real datasets.

    Writes ``rff_convergence.csv`` (dataset, n_components, kernel and distance
    relative errors): as the number D of random Fourier features grows, both errors
    fall to zero, on every dataset. The RBF bandwidth is set per dataset from the
    median squared distance.
    """
    import csv

    from random_projections.datasets import DATASETS, PRETTY, load_points

    component_counts = [2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]
    with open(data("rff_convergence.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "dataset",
                "n_components",
                "kernel_relative_error",
                "distance_relative_error",
            ]
        )
        for name in DATASETS:
            X = load_points(name, n=n, seed=0)
            gamma = median_gamma(X)
            print(f"{PRETTY[name]}: X={X.shape}, gamma={gamma:.3g}")
            for D in component_counts:
                kernel_err = approximation_error(X, D, gamma=gamma, seed=0)
                dist_err = distance_approximation_error(X, D, gamma=gamma, seed=0)
                print(f"  D={D:>6}  kernel={kernel_err:.4f}  distance={dist_err:.4f}")
                writer.writerow([PRETTY[name], D, kernel_err, dist_err])
    print("Saved convergence trace to rff_convergence.csv")


if __name__ == "__main__":
    run_demo()
