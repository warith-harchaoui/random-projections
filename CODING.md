# Coding standard

This repository follows the engineering standard described at
<https://gist.github.com/warith-harchaoui/21e67f6eabd3052d3ae426d5e0b1e950>.
The parts that apply here (a library plus experiment scripts, a written note, and
its figures) are:

- **Layout.** Reusable code and experiment scripts live in the
  `random_projections/` package. Generated tables go to `data/`, cached datasets
  to `dataset_cache/`, figures to `figures/`, the note to `doc/`, tests to
  `tests/`.
- **Python.** NumPy-style docstrings and full type annotations on every function
  and class. Each module opens with a docstring stating what it does and why.
  Comments explain reasoning, not syntax.
- **Dependencies.** Runtime pins in `requirements.txt`, contributor tools in
  `requirements-dev.txt`. Package metadata in `pyproject.toml`.
- **Tests.** `pytest`, covering normal behaviour, error paths, and boundaries.
- **Linting.** `ruff` with the settings in `ruff.toml`.
- **Continuous integration.** GitHub Actions runs `pytest` and `ruff` on every
  push and pull request; a weekly job sweeps the full supported Python range.
  A `pre-push` git hook mirrors the same checks locally. See
  [`CONTRIBUTING.md`](CONTRIBUTING.md).
- **License.** BSD-3-Clause, the same license as scikit-learn.

There is no API, no graphical interface, no Model Context Protocol server, and
no Agent Skill: those sections of the standard are out of scope for this
repository.

Prose in this repository (the note, `README.md`, `LISEZMOI.md`) follows the
writing charters for English
(<https://gist.github.com/warith-harchaoui/f45304d066abc81dd7d4f059a1f4e45f>) and
French (<https://gist.github.com/warith-harchaoui/7cc42b038e86c5195ec09f0531111ba4>).
