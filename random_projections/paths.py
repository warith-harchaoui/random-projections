"""Filesystem locations shared across the package: repo root, data, cache.

Keeping these in one place lets every experiment write its CSV to ``data/`` and
read the dataset cache from ``dataset_cache/`` regardless of the working
directory it is launched from.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CACHE = ROOT / "dataset_cache"
DATA.mkdir(exist_ok=True)


def data(name: str) -> str:
    """Return the absolute path of a generated CSV under ``data/``."""
    return str(DATA / name)
