"""A PatchNCE loss for image-patch distance: contrastive, single-image.

Park, Efros, Zhang & Zhu introduce PatchNCE for unpaired image-to-image
translation (CVF/ECCV 2020, arXiv:2007.15651): for a patch at a given
location in the network's output, the *positive* is the corresponding patch
at that same location in the input, the *negatives* are every other patch
location *within the same image*, never patches drawn from other images in
the dataset, and an InfoNCE loss pulls the positive close while pushing the
negatives apart in a learned embedding space.

This module reproduces that mechanism in the single-image regime the rest
of this note's ``deep`` extension already uses for distance-preserving
maps (:mod:`random_projections.deep_random_projection`): with only one
image and no paired domain, the "corresponding patch under a different
view" is manufactured by a photometric and geometric jitter of the patch
itself (a crop shift, a brightness/contrast change, a horizontal flip),
standing in for CUT's cross-domain correspondence. The two maps this note's
``deep`` section already trains, described there, only ever *preserve* a
geometry that is already in the data; a PatchNCE encoder does the opposite,
it is trained to *create* a geometry serving a task, here "which patch is
this a jittered view of."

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


def extract_patches(
    image: np.ndarray, patch: int = 32, stride: int = 16
) -> tuple[np.ndarray, np.ndarray]:
    """Cut ``image`` into a grid of overlapping square patches.

    Parameters
    ----------
    image : np.ndarray of shape (H, W, 3), dtype uint8 or float
        The source image.
    patch : int
        Side length of each square patch, in pixels.
    stride : int
        Distance between consecutive patch top-left corners.

    Returns
    -------
    patches : np.ndarray of shape (n_patches, 3, patch, patch), float32 in [0, 1]
        The extracted patches, channel-first for PyTorch.
    coords : np.ndarray of shape (n_patches, 2)
        The (row, col) top-left pixel of each patch, in raster order.
    """
    img = image.astype(np.float32) / 255.0 if image.dtype == np.uint8 else image
    h, w = img.shape[:2]
    coords = [
        (r, c)
        for r in range(0, h - patch + 1, stride)
        for c in range(0, w - patch + 1, stride)
    ]
    patches = np.stack(
        [img[r : r + patch, c : c + patch].transpose(2, 0, 1) for r, c in coords]
    )
    return patches.astype(np.float32), np.array(coords)


def jitter(patches: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """Apply a random photometric and geometric jitter, patch by patch.

    Stands in for CUT's "same location, other domain" positive: a random
    brightness and contrast shift, plus a coin-flip horizontal mirror.
    Every patch in the batch gets its own independent jitter.

    Parameters
    ----------
    patches : torch.Tensor of shape (n, 3, patch, patch)
        Patches to jitter, values in ``[0, 1]``.
    rng : torch.Generator
        Source of randomness, for reproducibility.

    Returns
    -------
    torch.Tensor of shape (n, 3, patch, patch)
        The jittered patches, clamped back to ``[0, 1]``.
    """
    n = patches.shape[0]
    brightness = 0.3 * (torch.rand(n, 1, 1, 1, generator=rng) - 0.5)
    contrast = 1.0 + 0.4 * (torch.rand(n, 1, 1, 1, generator=rng) - 0.5)
    out = (patches - 0.5) * contrast + 0.5 + brightness
    flip = torch.rand(n, generator=rng) < 0.5
    out[flip] = out[flip].flip(dims=(-1,))
    return out.clamp(0.0, 1.0)


class PatchEncoder(nn.Module):
    """A shallow CNN mapping an image patch to a unit-norm embedding.

    Three convolutions with stride-2 downsampling, global average pooling,
    then a two-layer projection head, matching the small-encoder recipe
    common to contrastive patch losses (a full ResNet backbone is overkill
    for a single 32x32-patch, single-image experiment).

    Parameters
    ----------
    embed_dim : int
        Dimension of the output embedding, before its final unit-norm
        projection onto the sphere.
    width : int
        Channel width of the first convolution; doubles at each of the
        two following layers.
    """

    def __init__(self, embed_dim: int = 64, width: int = 32) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, width, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, 2 * width, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(2 * width, 4 * width, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Linear(4 * width, 4 * width),
            nn.ReLU(inplace=True),
            nn.Linear(4 * width, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed a batch of patches onto the unit sphere."""
        h = self.conv(x).flatten(1)
        return torch.nn.functional.normalize(self.head(h), dim=1)


def patch_nce_loss(
    anchor: torch.Tensor, positive: torch.Tensor, tau: float
) -> torch.Tensor:
    """Compute the PatchNCE / InfoNCE loss over one batch of anchor-positive pairs.

    For anchor ``i``, the positive is ``positive[i]`` and the negatives are
    every ``positive[j]`` with ``j != i``, drawn from the same batch, which
    for this module always means the same image: exactly the "negatives
    live in this image, not the dataset" rule PatchNCE is built on.

    Parameters
    ----------
    anchor, positive : torch.Tensor of shape (n, embed_dim)
        Unit-norm embeddings; ``positive[i]`` is the jittered view of
        ``anchor[i]``.
    tau : float
        Softmax temperature; smaller sharpens the distribution over
        negatives.

    Returns
    -------
    torch.Tensor
        Scalar cross-entropy loss, mean-reduced over the batch.
    """
    logits = anchor @ positive.T / tau
    target = torch.arange(anchor.shape[0], device=anchor.device)
    return torch.nn.functional.cross_entropy(logits, target)


def fit_patch_encoder(
    patches: np.ndarray,
    embed_dim: int = 64,
    width: int = 32,
    tau: float = 0.15,
    iters: int = 800,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 0,
) -> tuple[PatchEncoder, list[float]]:
    """Train a :class:`PatchEncoder` with the PatchNCE loss on one image's patches.

    Parameters
    ----------
    patches : np.ndarray of shape (n_patches, 3, patch, patch)
        Output of :func:`extract_patches`, the training pool.
    embed_dim, width : int
        :class:`PatchEncoder` hyperparameters.
    tau : float
        InfoNCE temperature.
    iters : int
        Number of Adam steps.
    batch_size : int
        Anchors sampled (with replacement) per step; negatives are the
        other members of the same mini-batch.
    lr : float
        Adam learning rate.
    seed : int
        Random seed, for both the network initialization and the sampler.

    Returns
    -------
    encoder : PatchEncoder
        The trained encoder.
    loss_trace : list of float
        PatchNCE loss at every step.
    """
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    x = torch.tensor(patches)
    encoder = PatchEncoder(embed_dim=embed_dim, width=width)
    opt = torch.optim.Adam(encoder.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters)
    loss_trace = []
    n = x.shape[0]
    for _ in range(iters):
        idx = torch.randint(0, n, (min(batch_size, n),), generator=rng)
        batch = x[idx]
        pos = jitter(batch, rng)
        opt.zero_grad()
        loss = patch_nce_loss(encoder(batch), encoder(pos), tau)
        loss.backward()
        opt.step()
        sched.step()
        loss_trace.append(loss.item())
    return encoder, loss_trace


@torch.no_grad()
def self_recall_under_jitter(
    encoder: PatchEncoder,
    patches: np.ndarray,
    query_idx: np.ndarray,
    n_views: int = 8,
    seed: int = 1,
) -> tuple[float, float]:
    """Top-1 self-recall under jitter, for raw pixels versus the learned embedding.

    For each query patch, generate ``n_views`` independently jittered
    copies (never seen at that exact jitter during training) and ask,
    under each distance, which of the full patch pool is nearest: a
    distance that "understands" this patch treats the correct original
    location as the closest match despite the jitter; raw pixel distance,
    which is sensitive to the brightness and mirror changes jitter
    introduces, need not.

    Parameters
    ----------
    encoder : PatchEncoder
        A trained (or untrained, for a random-network baseline) encoder.
    patches : np.ndarray of shape (n_patches, 3, patch, patch)
        The full patch pool queries are matched against.
    query_idx : np.ndarray of shape (n_queries,)
        Indices into ``patches`` to use as query anchors.
    n_views : int
        Independent jittered views generated per query.
    seed : int
        Random seed for the jitter generator.

    Returns
    -------
    pixel_recall, embed_recall : float
        Fraction of (query, view) pairs whose nearest neighbor under raw
        pixel L2 distance, respectively learned cosine distance, is the
        query's own original patch.
    """
    rng = torch.Generator().manual_seed(seed)
    all_patches = torch.tensor(patches)
    flat_pixels = all_patches.flatten(1)
    embeds = encoder(all_patches)

    hits_pixel = 0
    hits_embed = 0
    total = 0
    for qi in query_idx:
        views = jitter(all_patches[qi : qi + 1].repeat(n_views, 1, 1, 1), rng)
        view_flat = views.flatten(1)
        pixel_d = torch.cdist(view_flat, flat_pixels)
        hits_pixel += int((pixel_d.argmin(dim=1) == qi).sum())

        view_embeds = encoder(views)
        cos_d = 1.0 - view_embeds @ embeds.T
        hits_embed += int((cos_d.argmin(dim=1) == qi).sum())
        total += n_views
    return hits_pixel / total, hits_embed / total


def run_demo(
    patch: int = 32,
    stride: int = 16,
    n_queries: int = 40,
    iters: int = 800,
    seed: int = 0,
) -> None:
    """Train PatchNCE on one real image, evaluate self-recall, check transfer.

    Trains on ``skimage.data.astronaut()`` (real photograph, offline
    sample, no network access needed). Reports, before and after training,
    top-1 self-recall under jitter for raw pixel distance versus the
    learned embedding, both on held-out patches of the training image and,
    zero-shot, on a second unrelated image (``skimage.data.camera()``),
    to check whether anything generalizes beyond the single training image
    or the encoder only ever memorized it.

    Writes ``patch_nce_trace.csv`` (iteration, loss) and
    ``patch_nce_recall.csv`` (image, encoder, distance, recall) to
    ``data/``.
    """
    from skimage import data as skimage_data

    astronaut = skimage_data.astronaut()
    camera = np.stack([skimage_data.camera()] * 3, axis=-1)

    patches, coords = extract_patches(astronaut, patch=patch, stride=stride)
    n = patches.shape[0]
    rng = np.random.default_rng(seed)
    holdout = rng.choice(n, size=min(n_queries, n), replace=False)

    encoder, loss_trace = fit_patch_encoder(patches, iters=iters, seed=seed)
    random_encoder = PatchEncoder()  # untrained baseline, same architecture

    cam_patches, _ = extract_patches(camera, patch=patch, stride=stride)
    cam_idx = np.random.default_rng(seed + 1).choice(
        cam_patches.shape[0], size=min(n_queries, cam_patches.shape[0]), replace=False
    )

    rows = []
    for enc, enc_name in [(random_encoder, "random"), (encoder, "trained")]:
        pr, er = self_recall_under_jitter(enc, patches, holdout)
        rows.append(["astronaut (train)", enc_name, "pixel", pr])
        rows.append(["astronaut (train)", enc_name, "embedding", er])
        pr_c, er_c = self_recall_under_jitter(enc, cam_patches, cam_idx)
        rows.append(["camera (zero-shot)", enc_name, "pixel", pr_c])
        rows.append(["camera (zero-shot)", enc_name, "embedding", er_c])

    with open(data("patch_nce_trace.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iteration", "loss"])
        w.writerows(enumerate(loss_trace))

    with open(data("patch_nce_recall.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "encoder", "distance", "recall"])
        w.writerows(rows)

    for image, enc_name, dist, recall in rows:
        print(f"{image:20s} {enc_name:8s} {dist:10s} recall={recall:.3f}")
    print(f"Saved patch_nce_trace.csv ({len(loss_trace)} steps), patch_nce_recall.csv")


if __name__ == "__main__":
    run_demo()
