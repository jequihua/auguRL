"""One portable folder per run, using only ordinary files and stdlib accounting.

Use ``with RunLog(directory, config, input_files=[...]) as run:`` around the
work being measured, then call ``write_plan`` and ``write_iteration`` as results
arrive. Inputs are copied byte for byte into the folder and hashed there, so
their recorded paths remain usable after moving the folder to another machine.
Peak memory is tracemalloc's peak Python allocation count, not process RSS or
worker memory. A run owns its tracing session and refuses an existing session.
"""

import csv
import hashlib
import json
import math
import platform
import shutil
import subprocess
import sys
import tempfile
import tracemalloc
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from time import perf_counter
from typing import cast

import yaml

from augurl.evaluate.base import validate_indicators
from augurl.solve.baselines import SolveResult

from .config import RunConfig, SettingsDumper


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False)


def write_json(path: Path, value) -> None:
    """Publish one complete JSON document for readers of an active run."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def library_versions() -> dict:
    """Return the versions of distributions imported by this process."""
    # Distribution metadata gives versions without importing optional libraries.
    loaded = {name.split(".", 1)[0] for name in sys.modules}
    distributions = {"augurl"}
    for module, names in metadata.packages_distributions().items():
        if module in loaded:
            distributions.update(names)
    libraries = {}
    for name in sorted(distributions):
        try:
            libraries[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            # Source-only imports may have no installed distribution metadata.
            libraries[name] = None
    return libraries


def _versions(repo_dir: str | Path | None) -> dict:
    libraries = library_versions()
    commit = None
    if repo_dir is not None:
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=repo_dir,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return {"python": platform.python_version(), "libraries": libraries, "git_commit": commit}


class RunLog:
    """A context manager that records one run in a new folder.

    Enter the context once. It needs its own Python memory tracing session.
    On exit the log records elapsed time, peak traced Python allocations
    in bytes and whether the run failed.

    Parameters
    ----------
    directory : str or Path
        Parent folder for the new run folder, created if necessary.
    config : RunConfig
        Run name, seed and allowed methods. The log takes a validated
        snapshot when constructed.
    input_files : iterable of paths
        Input files to copy into the run folder and hash for later checks.
    repo_dir : str or Path or None
        Optional Git working tree whose current commit is recorded when
        available.
    """

    def __init__(
        self,
        directory: str | Path,
        config: RunConfig,
        *,
        input_files: Iterable[str | Path] = (),
        repo_dir: str | Path | None = None,
    ):
        self.directory = Path(directory)
        self.repo_dir = repo_dir
        # Revalidate a snapshot, including any mutable list edited by the caller.
        self._config = RunConfig.model_validate(config.model_dump())
        self.input_files = tuple(Path(path) for path in input_files)
        self.folder: Path | None = None
        self._started: float | None = None

    @property
    def config(self) -> RunConfig:
        """A detached copy of the validated configuration for this run.

        Each read returns a fresh copy. Editing its methods leaves the log
        unchanged. Assigning to `config` raises `AttributeError`.
        """
        return self._config.model_copy(deep=True)

    def __enter__(self) -> "RunLog":
        if self.folder is not None:
            raise RuntimeError("a RunLog can only be entered once")
        if tracemalloc.is_tracing():
            raise RuntimeError("RunLog requires its own tracemalloc session")
        self.directory.mkdir(parents=True, exist_ok=True)
        self._started_at = datetime.now(UTC)
        self.folder = Path(
            tempfile.mkdtemp(
                prefix=f"{self._started_at:%Y%m%dT%H%M%S}_{self._config.name}_",
                dir=self.directory,
            )
        )
        tracemalloc.start()
        self._started = perf_counter()
        try:
            (self.folder / "config.yaml").write_text(
                yaml.dump(self._config.model_dump(mode="json"), Dumper=SettingsDumper, sort_keys=False),
                encoding="utf-8",
            )
            records = []
            if self.input_files:
                (self.folder / "inputs").mkdir()
            for index, source in enumerate(self.input_files):
                relative = Path("inputs") / f"{index:04d}_{source.name}"
                destination = self.folder / relative
                shutil.copyfile(source, destination)
                with destination.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                records.append(_json({"path": relative.as_posix(), "sha256": digest}))
            (self.folder / "inputs.txt").write_text(
                "".join(record + "\n" for record in records),
                encoding="utf-8",
            )
            (self.folder / "plans.jsonl").touch()
            with (self.folder / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow(("method", "seed", "iteration", "metrics"))
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def _check_method(self, method: str) -> None:
        if self._started is None:
            raise RuntimeError("write records inside the RunLog context")
        if method not in {item.name for item in self._config.methods}:
            raise ValueError(f"method {method!r} is not in the run configuration")

    def write_iteration(self, method: str, iteration: int, metrics: Mapping[str, float]) -> None:
        """Append an iteration's measurements to the run log.

        Parameters
        ----------
        method : str
            Method name listed in the run configuration.
        iteration : int
            Nonnegative iteration number.
        metrics : mapping from str to float
            Nonempty mapping of metric names to finite numerical values.
            The row in `metrics.csv` also records the method and run seed.
        """
        self._check_method(method)
        if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 0:
            raise ValueError("iteration must be a nonnegative integer")
        if not metrics or any(
            not isinstance(name, str) or not name or isinstance(value, bool) or not isinstance(value, (int, float))
            for name, value in metrics.items()
        ):
            raise ValueError("metrics must contain named numerical values")
        values = _json(dict(metrics))
        assert self.folder is not None
        with (self.folder / "metrics.csv").open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow((method, self._config.seed, iteration, values))

    def write_plan(self, method: str, result: SolveResult, *, instance_id: str | int | None = None) -> None:
        """Append a solver's measured plan and results to the run log.

        Parameters
        ----------
        method : str
            Method name listed in the run configuration.
        result : SolveResult
            Plan, measurements and solver costs to write to `plans.jsonl`.
            The choices must match those in the score's plan. The evaluation
            count must be a nonnegative Python integer and elapsed seconds
            a finite, nonnegative Python integer or float. Both exclude booleans.
        instance_id : str or int or None
            Optional identifier for the problem instance. Omit it when the
            result needs no instance label.

        Raises
        ------
        ValueError
            The method is undeclared, the instance ID is invalid, the plans
            disagree or the measurements or costs fail validation.

        Notes
        -----
        The log records the supplied score without rescoring. It cannot
        verify which solver, problem or seed produced the score.
        """
        self._check_method(method)
        if instance_id is not None and (isinstance(instance_id, bool) or not isinstance(instance_id, (str, int))):
            raise ValueError("instance_id must be a string, integer or None")
        choices = result.plan.choices
        score = result.score
        if choices != score.plan.choices:
            raise ValueError("plan choices differ from the scored plan")
        evaluations = result.evaluations
        if type(evaluations) is not int or evaluations < 0:
            raise ValueError("evaluations must be a nonnegative integer")
        seconds = result.seconds
        if type(seconds) not in (int, float) or not 0 <= seconds < math.inf:
            raise ValueError("seconds must be a finite nonnegative integer or float")
        indicators = validate_indicators(score.indicators)
        record = {
            "method": method,
            "seed": self._config.seed,
            "choices": sorted(choices),
            "account_balances": dict(score.state.balances),
            "indicators": dict(indicators.values),
            "indicator_units": dict(indicators.units),
            "error_bounds": dict(indicators.error_bounds),
            "domain_area": indicators.domain_area,
            "evaluator_route": indicators.route,
            "evaluator_settings": dict(indicators.settings),
            "objective": score.objective,
            "evaluations": evaluations,
            "seconds": seconds,
        }
        if instance_id is not None:
            record["instance_id"] = instance_id
        if indicators.recipe is not None:
            record["recipe"] = dict(indicators.recipe)
        line = _json(record)
        assert self.folder is not None
        with (self.folder / "plans.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        try:
            versions = _versions(self.repo_dir)  # Include libraries imported during the run.
            folder = cast(Path, self.folder)  # __enter__ sets the path before either route into __exit__.
            (folder / "versions.txt").write_text(_json(versions) + "\n", encoding="utf-8")
            _, peak = tracemalloc.get_traced_memory()
            started = cast(float, self._started)  # Both exit routes run after __enter__ starts the clock.
            resources = {
                "started_at": self._started_at.isoformat(),
                "finished_at": datetime.now(UTC).isoformat(),
                "seconds": perf_counter() - started,
                "peak_memory_bytes": peak,
                "memory_measurement": "tracemalloc: Python allocations; excludes process RSS and workers",
                "status": "completed" if exc_type is None else "failed",
            }
            (folder / "resources.json").write_text(_json(resources) + "\n", encoding="utf-8")
        finally:
            tracemalloc.stop()
            self._started = None
