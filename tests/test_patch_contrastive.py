"""Tests for the PatchNCE single-image patch-distance loss."""

from __future__ import annotations

import numpy as np
import torch

from random_projections.patch_contrastive import (
    PatchEncoder,
    extract_patches,
    fit_patch_encoder,
    jitter,
    patch_nce_loss,
    self_recall_under_jitter,
)


def _random_image(h: int = 96, w: int = 96, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def test_extract_patches_shape_and_coords() -> None:
    """Patch count matches the grid a given stride carves out of the image."""
    image = _random_image(96, 96)
    patches, coords = extract_patches(image, patch=32, stride=16)
    n_per_side = (96 - 32) // 16 + 1
    assert patches.shape == (n_per_side * n_per_side, 3, 32, 32)
    assert coords.shape == (n_per_side * n_per_side, 2)
    assert patches.min() >= 0.0 and patches.max() <= 1.0


def test_jitter_preserves_shape_and_range() -> None:
    """A jittered batch keeps its shape and stays within [0, 1]."""
    patches, _ = extract_patches(_random_image(), patch=32, stride=16)
    x = torch.tensor(patches)
    out = jitter(x, torch.Generator().manual_seed(0))
    assert out.shape == x.shape
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_patch_nce_loss_rewards_the_correct_diagonal_match() -> None:
    """The correct match beats an unrelated one.

    When the true positive is already the closest match, the loss is
    lower than when the embeddings carry no information about pairing at
    all (random, unrelated anchor/positive batches).
    """
    torch.manual_seed(0)
    n, dim = 16, 8
    anchor = torch.nn.functional.normalize(torch.randn(n, dim), dim=1)
    aligned_loss = patch_nce_loss(anchor, anchor.clone(), tau=0.15)
    random_positive = torch.nn.functional.normalize(torch.randn(n, dim), dim=1)
    random_loss = patch_nce_loss(anchor, random_positive, tau=0.15)
    assert aligned_loss < random_loss


def test_fit_patch_encoder_reduces_the_loss() -> None:
    """Training moves the loss, not just produces finite numbers.

    A short run on a small patch pool drives the PatchNCE loss down.
    """
    patches, _ = extract_patches(_random_image(96, 96, seed=1), patch=32, stride=16)
    encoder, loss_trace = fit_patch_encoder(
        patches, embed_dim=16, width=8, iters=60, batch_size=8, seed=0
    )
    assert isinstance(encoder, PatchEncoder)
    assert len(loss_trace) == 60
    early = np.mean(loss_trace[:10])
    late = np.mean(loss_trace[-10:])
    assert late < early


def test_self_recall_returns_fractions_in_unit_interval() -> None:
    """Recall is a well-formed fraction.

    True for both a trained and an untrained encoder.
    """
    patches, _ = extract_patches(_random_image(96, 96, seed=2), patch=32, stride=16)
    rng = np.random.default_rng(0)
    query_idx = rng.choice(patches.shape[0], size=4, replace=False)

    for encoder in (
        PatchEncoder(embed_dim=16, width=8),
        fit_patch_encoder(
            patches, embed_dim=16, width=8, iters=40, batch_size=8, seed=0
        )[0],
    ):
        pixel_recall, embed_recall = self_recall_under_jitter(
            encoder, patches, query_idx, n_views=3
        )
        assert 0.0 <= pixel_recall <= 1.0
        assert 0.0 <= embed_recall <= 1.0
