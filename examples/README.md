# Examples

Each file in this folder is shown on a page of the documentation, and the
tests run it. Run one from the package folder, with the package installed:

```bash
python examples/first_plan.py
```

- A file `<name>.out` holds what `<name>.py` prints. A test compares the two
  on every run, so an example on a page cannot fall behind the code.
- `tiles.py` is the small made-up problem that several examples import.
- `settings/` holds the settings files that the pages show.
- `not_run/` holds examples that would train for long. The tests compile
  them and do not run them.
- `cluster/` holds a job script for a batch system, to be adapted.

The pages are in `docs/manual/`. They say what each example is for.
