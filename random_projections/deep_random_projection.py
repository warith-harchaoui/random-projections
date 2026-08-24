"""A deep network as a Johnson-Lindenstrauss embedding: random, then trained.

Two threads of the note's deep extension, both reproduced empirically on each of
the four real datasets (Bioresponse, Gina, Christine, 20 Newsgroups):

* **Random weights already preserve distances.** Giryes, Sapiro & Bronstein
  (IEEE Transactions on Signal Processing, 2016) prove that a deep network with
  random Gaussian weights performs a distance-preserving embedding -- a
  nonlinear generalization of the Johnson-Lindenstrauss lemma. Here an
  *untrained* ReLU network (He-initialized, so the ReLU keeps the variance) maps
  the pairwise distances almost linearly: after a single global rescaling its
  output distances track the ambient ones closely.

* **The map can be trained toward the guarantee.** Tsikouras, Pantis,
  Mitliagkas & Tzamos (arXiv:2510.19382, 2025) generalize the variance-reduction
  derandomization of the linear JL case to neural networks, with JL embeddings
  named as an explicit application: one can *optimize* a deep map so it satisfies
  the guarantee on a specific dataset. Here the network's weights are trained
  (Adam) to minimize the mean relative pairwise distortion, driving it well below
  the random network of the same architecture.

Distortion is measured on squared pairwise distances of unit-norm points, so a
value of ``0`` means every pairwise distance is preserved exactly; a trainable
scalar gain lets the network match the overall scale that its nonlinearity would
otherwise contract.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import csv

import numpy as np
import torch
from torch import nn

from random_projections.paths import data


def _pairwise_sq_dists(Y: torch.Tensor) -> torch.Tensor:
    """Squared distances of all unordered pairs (i < j) as a flat vector."""
    n = Y.shape[0]
    iu = torch.triu_indices(n, n, offset=1)
    diff = Y[iu[0]] - Y[iu[1]]
    return diff.pow(2).sum(dim=1)


def _pairwise_same_label(y: torch.Tensor) -> torch.Tensor:
    """Boolean flag, per unordered pair (i < j), of whether the two labels agree."""
    n = y.shape[0]
    iu = torch.triu_indices(n, n, offset=1)
    return y[iu[0]] == y[iu[1]]


def relative_distortion(
    out_sq: torch.Tensor, target_sq: torch.Tensor, reduce: str = "mean"
) -> torch.Tensor:
    """Relative pairwise distortion ``|out - target| / target``, mean or max reduced.

    Parameters
    ----------
    out_sq, target_sq : torch.Tensor
        Squared pairwise distances of, respectively, the embedding and the
        ambient data, aligned pair-for-pair.
    reduce : {"mean", "max"}
        Which reduction to return.

    Returns
    -------
    torch.Tensor
        Scalar distortion.
    """
    rel = (out_sq - target_sq).abs() / target_sq
    return rel.mean() if reduce == "mean" else rel.max()


class DeepRandomProjection(nn.Module):
    """Depth-``depth`` ReLU network with a trainable output gain, used as a JL map.

    With random He-initialized weights the network is already a
    distance-preserving embedding (Giryes et al., 2016); :meth:`fit` then
    optimizes it toward the Johnson-Lindenstrauss guarantee on a given dataset
    (Tsikouras et al., 2025).

    Parameters
    ----------
    in_dim : int
        Ambient dimension ``d``.
    out_dim : int
        Embedding dimension ``k``.
    hidden : int
        Width of the hidden layers.
    depth : int
        Number of linear layers (``depth - 1`` hidden ReLU layers).
    seed : int
        Random seed for weight initialization.

    Attributes
    ----------
    distortion_trace_ : list of float
        Mean relative pairwise distortion at each optimization step (filled by
        :meth:`fit`).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden: int = 256,
        depth: int = 3,
        seed: int = 0,
        normalize_output: bool = False,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        dims = [in_dim] + [hidden] * (depth - 1) + [out_dim]
        self.linears = nn.ModuleList(
            [
                nn.Linear(a, b, bias=False)
                for a, b in zip(dims[:-1], dims[1:], strict=True)
            ]
        )
        for lin in self.linears:
            # He init: variance 2/fan_in keeps the signal scale across ReLUs.
            nn.init.normal_(lin.weight, 0.0, (2.0 / lin.in_features) ** 0.5)
        self.log_gain = nn.Parameter(torch.zeros(()))
        # When set, the embedding is projected onto the unit sphere, so Euclidean
        # distances of the output become chordal (cosine) distances. This lets the
        # map preserve a cosine geometry, which the raw ReLU output cannot, and it
        # makes the distortion loss well conditioned when the target lives on a
        # sphere (all target distances of comparable size).
        self.normalize_output = normalize_output
        self.distortion_trace_: list[float] = []

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Embed ``X`` (rows are points) through the network and the output gain."""
        h = X
        last = len(self.linears) - 1
        for i, lin in enumerate(self.linears):
            h = lin(h)
            if i < last:
                h = torch.relu(h)
        if self.normalize_output:
            return torch.nn.functional.normalize(h, dim=1)
        return self.log_gain.exp() * h

    def fit(
        self,
        X: np.ndarray,
        iters: int = 3000,
        lr: float = 5e-3,
        train_weights: bool = True,
        target: np.ndarray | None = None,
    ) -> DeepRandomProjection:
        """Optimize the map to minimize mean relative pairwise distortion on ``X``.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, in_dim)
            Data points fed to the network.
        iters : int
            Number of Adam steps.
        lr : float
            Adam learning rate.
        train_weights : bool
            If ``True`` optimize all weights and the gain; if ``False`` optimize
            only the output gain (the fair "random network, best scale" baseline).
        target : np.ndarray of shape (n_samples, r), optional
            The geometry to preserve. By default the network preserves the
            pairwise distances of its own input ``X``; passing a different
            representation here (for example the top-``r`` principal-component
            scores of ``X``) trains the map to reproduce *that* geometry instead.
            This is what lets the map preserve a denoised geometry rather than the
            raw, noisy ambient one, still using no labels. A cosine-schedule on
            the learning rate is used when ``iters`` is large.

        Returns
        -------
        DeepRandomProjection
            The fitted instance (``self``).
        """
        X_t = torch.tensor(X, dtype=torch.float32)
        target_src = (
            X_t if target is None else torch.tensor(target, dtype=torch.float32)
        )
        target_sq = _pairwise_sq_dists(target_src).detach()
        params = list(self.parameters()) if train_weights else [self.log_gain]
        opt = torch.optim.Adam(params, lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters)
        self.distortion_trace_ = []
        for _ in range(iters):
            opt.zero_grad()
            out = _pairwise_sq_dists(self.forward(X_t))
            loss = relative_distortion(out, target_sq, reduce="mean")
            loss.backward()
            opt.step()
            sched.step()
            self.distortion_trace_.append(loss.item())
        return self

    def fit_supervised(
        self,
        X: np.ndarray,
        y: np.ndarray,
        iters: int = 1300,
        lr: float = 5e-3,
        margin: float = 2.0,
    ) -> DeepRandomProjection:
        """Train with the class labels instead of a distance target.

        :meth:`fit` never looks at ``y``: it only tries to keep the map's output
        distances close to some reference distances (the ambient ones, or a
        target such as PCA scores). This method optimizes a different quantity,
        a contrastive loss (Hadsell, Chopra & LeCun, CVPR 2006) that pulls
        same-class points together and pushes different-class points apart, so it
        can place classes on top of each other in the embedding even when doing
        so distorts the ambient geometry. Requires ``normalize_output=True`` (the
        loss is defined on the unit sphere, where squared Euclidean distance
        ranges over ``[0, 4]``).

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, in_dim)
            Data points fed to the network.
        y : np.ndarray of shape (n_samples,)
            Integer class labels, aligned with the rows of ``X``.
        iters : int
            Number of Adam steps.
        lr : float
            Adam learning rate.
        margin : float
            Squared-distance floor that different-class pairs are pushed past;
            pairs already farther than this stop contributing to the loss.

        Returns
        -------
        DeepRandomProjection
            The fitted instance (``self``).
        """
        if not self.normalize_output:
            raise ValueError("fit_supervised requires normalize_output=True")
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.long)
        same = _pairwise_same_label(y_t)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters)
        self.distortion_trace_ = []
        for _ in range(iters):
            opt.zero_grad()
            sq = _pairwise_sq_dists(self.forward(X_t))
            pull = sq[same].mean() if same.any() else sq.new_zeros(())
            push = torch.clamp(margin - sq[~same], min=0.0)
            push = push.mean() if (~same).any() else sq.new_zeros(())
            loss = pull + push
            loss.backward()
            opt.step()
            sched.step()
            self.distortion_trace_.append(loss.item())
        return self

    @torch.no_grad()
    def distortion(self, X: np.ndarray, reduce: str = "mean") -> float:
        """Relative pairwise distortion of the current map on ``X``."""
        X_t = torch.tensor(X, dtype=torch.float32)
        out = _pairwise_sq_dists(self.forward(X_t))
        target = _pairwise_sq_dists(X_t)
        return relative_distortion(out, target, reduce=reduce).item()

    @torch.no_grad()
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Embed ``X`` and return the result as a NumPy array."""
        return self.forward(torch.tensor(X, dtype=torch.float32)).numpy()


def run_demo(
    n: int = 120, k: int = 32, hidden: int = 256, depth: int = 3, iters: int = 1500
) -> None:
    """Fit random and trained deep embeddings on each of the four datasets.

    Writes ``deep_trace.csv`` (dataset, iteration, distortion), ``deep_summary.csv``
    (dataset, series, distortion), and ``deep_scatter.csv`` (dataset, ambient vs
    random-network distances), each with a ``dataset`` column.
    """
    from random_projections.datasets import DATASETS, PRETTY, load_points

    ftr = open(data("deep_trace.csv"), "w", newline="")
    fsm = open(data("deep_summary.csv"), "w", newline="")
    fsc = open(data("deep_scatter.csv"), "w", newline="")
    wtr, wsm, wsc = csv.writer(ftr), csv.writer(fsm), csv.writer(fsc)
    wtr.writerow(["dataset", "iteration", "distortion"])
    wsm.writerow(["dataset", "series", "distortion"])
    wsc.writerow(["dataset", "d_ambient", "d_projected"])

    for name in DATASETS:
        X = load_points(name, n=n, seed=0)
        d = X.shape[1]
        # Random network, output gain fit to the best global scale (fair baseline).
        random_net = DeepRandomProjection(d, k, hidden=hidden, depth=depth, seed=0)
        random_net.fit(X, iters=iters, train_weights=False)
        random_distortion = random_net.distortion(X, reduce="mean")
        # Same architecture, trained end to end toward the JL guarantee.
        trained_net = DeepRandomProjection(d, k, hidden=hidden, depth=depth, seed=0)
        trained_net.fit(X, iters=iters, train_weights=True)
        trained_distortion = trained_net.distortion(X, reduce="mean")

        X_t = torch.tensor(X, dtype=torch.float32)
        ambient = _pairwise_sq_dists(X_t).numpy() ** 0.5
        projected = (
            _pairwise_sq_dists(torch.tensor(random_net.transform(X))).numpy() ** 0.5
        )
        correlation = float(np.corrcoef(ambient, projected)[0, 1])
        print(
            f"{PRETTY[name]}: random corr={correlation:.3f} "
            f"dist={random_distortion:.3f}  trained dist={trained_distortion:.3f}"
        )

        pretty = PRETTY[name]
        for i, dist in enumerate(trained_net.distortion_trace_):
            wtr.writerow([pretty, i, dist])
        wsm.writerow([pretty, "random deep net", random_distortion])
        wsm.writerow([pretty, "trained deep net", trained_distortion])
        # Subsample scatter points to keep the CSV light.
        rng = np.random.default_rng(0)
        idx = rng.choice(ambient.size, size=min(1200, ambient.size), replace=False)
        for a, b in zip(ambient[idx], projected[idx], strict=True):
            wsc.writerow([pretty, f"{a:.6f}", f"{b:.6f}"])
    for fh in (ftr, fsm, fsc):
        fh.close()
    print("Saved deep trace, summary, and scatter (4 datasets)")


if __name__ == "__main__":
    run_demo()
