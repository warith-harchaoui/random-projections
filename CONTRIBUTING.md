# Contributing

## Setup

```bash
pip install -r requirements.txt -r requirements-dev.txt
```

## Before you push

Install the repository's git hooks once per clone:

```bash
git config core.hooksPath .githooks
```

This activates `.githooks/pre-push`, which blocks a push on a lint or test
failure so a red local state never reaches CI: `ruff check`, `ruff format
--check`, then the full `pytest` suite. Bypass only when deliberate:
`git push --no-verify`.

## What CI checks

`.github/workflows/test.yml` runs two fast, blocking jobs on every push and
pull request: `pytest` on Python 3.12, and `ruff check` plus `ruff format
--check`. A third job, `compat`, sweeps the full supported range (Python
3.12 and 3.13, matching `requires-python` in `pyproject.toml`) on a weekly
schedule and on manual dispatch, rather than on every push, so the default
gate stays fast while compatibility drift still gets caught.

## Style

Ruff enforces linting and formatting; run `ruff check .` and `ruff format .`
before committing, or let the pre-push hook catch it. Engineering and
writing conventions are in [`CODING.md`](CODING.md).

## Docs

`doc/RANDOM-PROJECTIONS-en.tex` and its companion `doc/PATCH-DISTANCE-en.tex`
are the written notes this code supports. Compile with `latexmk -pdf
<name>.tex` (or `tectonic <name>.tex`) from inside `doc/`. If a source
change affects behavior described in `README.md`, `LISEZMOI.md`, or
`EXAMPLES.md`, update those too.
