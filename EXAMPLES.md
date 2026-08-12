# Examples

Two standalone libraries, companions to the note in `doc/`. Install with:

```bash
pip install -r requirements.txt
```

## `optimized_jl.py` — learn a deterministic JL projection

Reproduces Tsikouras, Caramanis & Tzamos (NeurIPS 2024): instead of drawing
a random Johnson-Lindenstrauss matrix, optimize one directly against a
fixed dataset.

```python
import numpy as np
from optimized_jl import LearnedJLProjection, random_gaussian_distortion, max_distortion
import torch

rng = np.random.default_rng(0)
X = rng.normal(size=(100, 500))
X /= np.linalg.norm(X, axis=1, keepdims=True)  # unit-norm rows

projector = LearnedJLProjection(n_components=30, iters=2000, seed=0)
Z = projector.fit_transform(X)
print(Z.shape)
# (100, 30)

learned_distortion = max_distortion(
    torch.tensor(projector.M_, dtype=torch.float32),
    torch.tensor(X, dtype=torch.float32),
    k=30,
).item()
random_distortions = random_gaussian_distortion(X, k=30, trials=1000, seed=0)

print(f"learned:  {learned_distortion:.3f}")
print(f"random average: {random_distortions.mean():.3f}")
# learned:  0.09
# random average: 0.84
```

Full demo, matching the paper's own simulation setup, and figure data export:

```bash
python optimized_jl.py
# n=100, d=500, k=30, iters=5000
# learned matrix distortion:   0.0852
# random Gaussian, average:    0.8366
# random Gaussian, minimum:    0.4417
# random Gaussian, maximum:    19.1843
# Saved iteration trace to optimized_jl_trace.csv
# Saved summary to optimized_jl_summary.csv
```

## `random_fourier_features.py` — kernel approximation via Bochner's theorem

Reproduces Rahimi & Recht (NIPS 2007): approximate a shift-invariant kernel
(here, the Gaussian kernel) with an explicit, finite-dimensional random
feature map, so a kernel machine can be approximated by a fast linear method.

```python
import numpy as np
from random_fourier_features import RandomFourierFeatures, rbf_kernel, approximation_error

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 10))

K_exact = rbf_kernel(X, X, gamma=0.5)
Z = RandomFourierFeatures(n_components=500, gamma=0.5, seed=0).fit_transform(X)
K_approx = Z @ Z.T

print(f"relative error: {np.linalg.norm(K_exact - K_approx) / np.linalg.norm(K_exact):.3f}")
# relative error: 0.616

# The same feature map turns the kernel-induced distance
# d_K(x, y)^2 = k(x, x) + k(y, y) - 2 k(x, y) into an ordinary Euclidean
# distance ||z(x) - z(y)||^2 in R^D, which can then be compressed further
# with a second, standard Johnson-Lindenstrauss projection (see doc/).
err = approximation_error(X, n_components=500, gamma=0.5, seed=0)
print(f"same number via the library helper: {err:.3f}")
# same number via the library helper: 0.616
```

Full convergence sweep and figure data export:

```bash
python random_fourier_features.py
# n=200, d=10, gamma=0.5
#      D    kernel error    distance error
#      2          9.9129            0.8205
#   2000          0.3048            0.0249
# Saved convergence trace to rff_convergence.csv
```

## `distance_matrix_comparison.py` — before/after pairwise distances

Companion to `optimized_jl.py`: fits the same learned JL projection on a
synthetic dataset with real cluster structure (Gaussian blobs on the unit
sphere, since the paper's own isotropic benchmark has no neighborhood
structure to visualize — pairwise distances between isotropic points
concentrate around the same value in high dimension), then exports the
pairwise Euclidean distance matrix before and after projection, both
reordered by the same agglomerative-clustering (optimal leaf ordering)
permutation so nearby points sit next to each other in the heatmap.

```bash
python distance_matrix_comparison.py
# n=100, d=500, k=30, iters=5000
# pairwise-distance correlation (before vs. after): 0.9697
# pairwise-distance relative error (before vs. after): 0.1386
# Saved seriated distance matrices to distance_matrix_comparison.csv
# Saved summary to distance_matrix_comparison_summary.csv
```

## Figures

`figures/` contains hand-rendered SVGs (via
[sprezzature-figures](https://github.com/warith-harchaoui/sprezzature-figures),
no matplotlib) built from the CSV output of the demos above: distortion and
variance traces for the learned JL projection, a bar-chart summary against
the random baseline, the RFF convergence curves, a heatmap of the residual
kernel approximation error, and a seriated before/after pairwise-distance
comparison. `gui/index.html` presents all of them together; open it
directly in a browser, no server required.

## Tests

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```
