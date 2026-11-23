# Contributing

auguRL is research software from a PhD project, kept by one person.

## Reporting a problem

Open an issue. Say what you ran, what you expected and what happened, with
the version of auguRL, of Python and of your operating system. For a
training, the files `versions.json` and `summary.json` of the run folder say
most of it. Please attach no data that you may not pass on.

For a security problem, see [SECURITY.md](SECURITY.md).

## Proposing a change

This repository is filled from a development repository, in one direction,
one commit for each version. A pull request is welcome and is read, but it
is not merged here: a change that is taken is made in the development
repository and arrives with the next version, with your name in the change
log if you wish. For anything larger than a correction, open an issue
first.

## Working on the code

```bash
uv sync --extra rl
source .venv/bin/activate
python -m pytest tests -q -p no:cacheprovider
```

On Windows the second line is `.venv\Scripts\activate`.

The suite includes three checks that a change has to pass: Ruff's lint and
format, and Pyright on `src`, with the settings of `pyproject.toml`. Before
you finish, run:

```bash
python -m ruff format src tests
python -m ruff check src tests
```

Tests that need nothing outside the package go to `tests/unit/`. Rules that
must hold for every problem are property tests in `tests/properties/`.
