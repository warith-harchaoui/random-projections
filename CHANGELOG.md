# Changelog

All notable changes to this repository are documented here. The format
follows [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added
- `doc/PATCH-DISTANCE-en.tex`, a companion note on PatchNCE (Park, Efros,
  Zhang & Zhu, CUT, ECCV 2020): a single-image contrastive patch-distance
  encoder, implemented in `random_projections/patch_contrastive.py` with a
  real experiment on `skimage.data.astronaut()`/`camera()` and its own
  Ralph Eyeball Loop pass on tables and TikZ figures.
- `tests/test_patch_contrastive.py`: fast, deterministic sanity coverage
  for the new module (shapes, loss ordering, training reduces the loss,
  recall values are well-formed fractions).
- CI (`.github/workflows/test.yml`): `pytest` and `ruff` on every push and
  pull request (Python 3.12), plus a weekly compatibility sweep across
  3.12-3.13.
- A `pre-push` git hook (`.githooks/pre-push`, opt in via `git config
  core.hooksPath .githooks`) running the same checks locally before a push
  reaches CI.
- `CONTRIBUTING.md`, documenting the above.
- `LICENSE` (BSD-3-Clause, the same license as scikit-learn) and matching
  `license`/`authors` metadata in `pyproject.toml`.

### Changed
- `doc/RANDOM-PROJECTIONS-en.tex` Section 9 ("A Deep Extension"): grounded
  the label-free trained-map paragraph historically (Sammon 1969, DrLIM
  /Hadsell-Chopra-LeCun 2006), and clarified that Tsikouras et al. 2025's
  actual contribution is a certified worst-case (1+-eps) guarantee via
  derandomization, not the training idea itself. Added a paragraph framing
  this note's label-free maps as complementary to, not competing with,
  representation encoders (autoencoders, DINO): an encoder creates a
  task-driven geometry, these maps only ever preserve one that already
  exists. Fixed one table overflowing its column width.
- Reformatted five pre-existing files with `ruff format` (mechanical, no
  behavior change).
