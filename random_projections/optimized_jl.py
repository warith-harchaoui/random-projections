"""Optimize a deterministic Johnson-Lindenstrauss projection matrix.

Reproduces Tsikouras, Caramanis & Tzamos, "Optimization Can Learn
Johnson Lindenstrauss Embeddings" (NeurIPS 2024): rather than drawing
a random projection matrix once, minimize the expected maximum
distortion of a Gaussian sampler A ~ N(M, sigma^2 I) over (M, sigma^2),
annealing sigma^2 toward zero with the variance-penalized objective of
their Eq. 4, until the mean M alone satisfies the Johnson-Lindenstrauss
guarantee for the specific dataset it was fit on.

The paper's own simulations (Section 5) run this with the Adam
optimizer rather than their exact second-order algorithm; this module
follows that practical route.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import numpy as np
import torch

from random_projections.paths import data


def max_distortion(A: torch.Tensor, X: torch.Tensor, k: int) -> torch.Tensor:
    """Maximum squared-norm distortion of the projection ``A / sqrt(k)``.

    Parameters
    ----------
    A : torch.Tensor, shape (k, d)
        Unnormalized candidate matrix; the projection itself is
        ``A / sqrt(k)``, matching the ``R_ij ~ N(0, 1/k)`` convention
        used throughout the note.
    X : torch.Tensor, shape (n, d)
        Unit-norm data points.
    k : int
        Target dimension.

    Returns
    -------
    torch.Tensor
        Scalar, ``max_j | ||A x_j||^2 / k - 1 |``.
    """
    sq_norms = (X @ A.T).pow(2).sum(dim=1) / k
    return (sq_norms - 1.0).abs().max()


class LearnedJLProjection:
    """Deterministic Johnson-Lindenstrauss projection learned by optimization.

    Parameters
    ----------
    n_components : int
        Target dimension ``k``.
    iters : int
        Number of Adam steps.
    lr : float
        Adam learning rate.
    sigma2_init : float
        Initial sampler variance; 1.0 recovers the standard Gaussian
        JL construction at ``M = 0``.
    reg_weight : float
        Weight of the ``sigma^2 / 2`` variance penalty from Eq. 4 of
        the paper; set to 0 to reproduce the plain Adam simulation of
        their Section 5 with no explicit variance annealing.
    seed : int
        Random seed.

    Attributes
    ----------
    components_ : np.ndarray, shape (n_components, n_features)
        The fitted, ready-to-use projection matrix (already includes
        the ``1 / sqrt(k)`` scaling).
    distortion_trace_ : list of float
        Sampled max-distortion at each iteration.
    sigma2_trace_ : list of float
        Sampler variance at each iteration.
    """

    def __init__(
        self,
        n_components: int,
        iters: int = 5000,
        lr: float = 1e-2,
        sigma2_init: float = 1.0,
        reg_weight: float = 0.5,
        seed: int = 0,
    ) -> None:
        self.n_components = n_components
        self.iters = iters
        self.lr = lr
        self.sigma2_init = sigma2_init
        self.reg_weight = reg_weight
        self.seed = seed

    def fit(self, X: np.ndarray) -> LearnedJLProjection:
        """Learn the projection matrix on unit-norm rows of ``X``.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Unit-norm data points.

        Returns
        -------
        LearnedJLProjection
            The fitted instance (``self``), for chaining.
        """
        torch.manual_seed(self.seed)
        n, d = X.shape
        k = self.n_components
        X_t = torch.tensor(X, dtype=torch.float32)

        M = torch.zeros(k, d, requires_grad=True)
        log_sigma2 = torch.tensor(float(np.log(self.sigma2_init)), requires_grad=True)
        optimizer = torch.optim.Adam([M, log_sigma2], lr=self.lr)

        distortion_trace = []
        sigma2_trace = []
        for _ in range(self.iters):
            optimizer.zero_grad()
            sigma2 = log_sigma2.exp()
            eps = torch.randn_like(M)
            A = M + sigma2.sqrt() * eps
            dist = max_distortion(A, X_t, k)
            loss = dist + self.reg_weight * sigma2
            loss.backward()
            optimizer.step()
            distortion_trace.append(dist.item())
            sigma2_trace.append(sigma2.item())

        self.M_ = M.detach().numpy()
        self.components_ = self.M_ / np.sqrt(k)
        self.distortion_trace_ = distortion_trace
        self.sigma2_trace_ = sigma2_trace
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project ``X`` with the fitted, deterministic matrix.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Data points to project.

        Returns
        -------
        np.ndarray of shape (n_samples, n_components)
            Projected points.
        """
        return X @ self.components_.T

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit on ``X``, then project it.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Unit-norm data points.

        Returns
        -------
        np.ndarray of shape (n_samples, n_components)
            Projected points.
        """
        return self.fit(X).transform(X)


def random_gaussian_distortion(
    X: np.ndarray, k: int, trials: int = 1000, seed: int = 0
) -> np.ndarray:
    """Max distortion of the standard random Gaussian JL construction.

    Parameters
    ----------
    X : np.ndarray, shape (n, d)
        Unit-norm data points.
    k : int
        Target dimension.
    trials : int
        Number of independent random matrices to draw.
    seed : int
        Random seed.

    Returns
    -------
    np.ndarray, shape (trials,)
        Max distortion ``max_j | ||R x_j||^2 - 1 |`` for each trial's
        ``R ~ N(0, 1/k)``.
    """
    rng = np.random.default_rng(seed)
    n, d = X.shape
    distortions = np.empty(trials)
    for t in range(trials):
        R = rng.normal(0.0, 1.0 / np.sqrt(k), size=(k, d))
        sq_norms = (X @ R.T) ** 2
        sq_norms = sq_norms.sum(axis=1)
        distortions[t] = np.abs(sq_norms - 1.0).max()
    return distortions


def run_demo(n: int = 100, k: int = 32, iters: int = 3000) -> None:
    """Fit the learned JL matrix on each of the four datasets and report the comparison.

    Writes ``optimized_jl_trace.csv`` (dataset, iteration, distortion, sigma2) and
    ``optimized_jl_summary.csv`` (dataset, series, distortion). Points are
    unit-normalized, since the objective controls norm preservation.
    """
    import csv

    from random_projections.datasets import DATASETS, PRETTY, load_points

    ftr = open(data("optimized_jl_trace.csv"), "w", newline="")
    fsm = open(data("optimized_jl_summary.csv"), "w", newline="")
    wtr, wsm = csv.writer(ftr), csv.writer(fsm)
    wtr.writerow(["dataset", "iteration", "distortion", "sigma2"])
    wsm.writerow(["dataset", "series", "distortion"])

    for name in DATASETS:
        X = load_points(name, n=n, seed=0)
        X = X / np.linalg.norm(X, axis=1, keepdims=True)  # objective controls norms
        projector = LearnedJLProjection(n_components=k, iters=iters, seed=0).fit(X)
        learned = max_distortion(
            torch.tensor(projector.M_, dtype=torch.float32),
            torch.tensor(X, dtype=torch.float32),
            k,
        ).item()
        rand = random_gaussian_distortion(X, k, trials=1000, seed=0)
        print(
            f"{PRETTY[name]}: learned={learned:.3f}  "
            f"random avg={rand.mean():.3f} min={rand.min():.3f} max={rand.max():.3f}"
        )
        pretty = PRETTY[name]
        for i, (dist, sig2) in enumerate(
            zip(projector.distortion_trace_, projector.sigma2_trace_, strict=True)
        ):
            wtr.writerow([pretty, i, dist, sig2])
        wsm.writerow([pretty, "learned", learned])
        wsm.writerow([pretty, "random (average)", rand.mean()])
        wsm.writerow([pretty, "random (minimum)", rand.min()])
        wsm.writerow([pretty, "random (maximum)", rand.max()])
    ftr.close()
    fsm.close()
    print("Saved optimized-JL trace and summary (4 datasets)")


if __name__ == "__main__":
    run_demo()
