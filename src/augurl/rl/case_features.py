"""Prepare the singleton gains for all environments in a case-folder run."""

import hashlib
import io
import json
import math
import os
import pickle
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from uuid import uuid4

import numpy as np

from augurl import __version__
from augurl.families.connectivity.adapter import ReferenceEvaluator, _warn_recompute
from augurl.families.connectivity.features import RestorationFeatures
from augurl.families.connectivity.graphab import graphab_paths
from augurl.io import config, load_problem
from augurl.io.load import CaseIdentity
from augurl.io.runlog import write_json

from .case_settings import build_case_producer
from .case_table import PreparedTable, add_table, check_statistics, load_table, read_table


@dataclass(frozen=True)
class _GainStatistics:
    """Older records can lack even the singleton count."""

    scores: int | None = None
    processes: int = 0
    seconds: float = 0.0


@dataclass
class _CaseFeatures:
    """Transport the gains and selected measurements. Each runner owns its problem."""

    unit_ids: tuple[int, ...]
    initial_objective: float
    gains: tuple[float, ...] | None
    groups: tuple[str, ...]
    identity: CaseIdentity | None = None
    neighborhood_metric: str = "starting_cost"
    table: PreparedTable | None = None
    _statistics: _GainStatistics = field(default=_GainStatistics(), compare=False)

    def __post_init__(self):
        self._problem = None
        self._features = None

    @property
    def statistics(self):
        # Prepared tables already carry all three fields, including in older checkpoints.
        return self.table or self._statistics

    def __reduce__(self):
        # Ray and RLlib copy/serialize the configuration for environments and checkpoints.
        # A prepared Problem contains mapping proxies and belongs to its environment.
        return type(self), (
            self.unit_ids,
            self.initial_objective,
            self.gains,
            self.groups,
            self.identity,
            self.neighborhood_metric,
            self.table,
            self._statistics,
        )

    def check_problem(self, problem):
        if problem.units.ids != self.unit_ids or not math.isclose(
            problem.initial_score.objective, self.initial_objective, rel_tol=1e-9
        ):
            raise ValueError("case differs from the case scored for the first gains")
        if self.statistics.scores is not None and self.gains is not None:
            if self.statistics.scores != len(problem.available_actions(problem.initial_score.plan)):
                raise ValueError("scores in first_gains.json differ from the legal first choices")

    def __call__(self, problem, score):
        return self._with_choices(problem, score, None)

    def _with_choices(self, problem, score, available):
        if self._problem is not problem:
            self.check_problem(problem)
            cost_attributes = {
                cost
                for intervention in problem.interventions.values()
                for cost in intervention.costs.values()
                if isinstance(cost, str)
            }
            attributes = tuple(name for name in problem.units.attributes if name not in cost_attributes)
            features = RestorationFeatures(
                groups=self.groups, attributes=attributes, neighborhood_metric=self.neighborhood_metric
            )
            if "first_gain" in self.groups:
                features.supply_first_gains(problem, self.gains)
            self._features = features
            self._problem = problem
        assert self._features is not None
        if available is None:
            rows, glob = self._features(problem, score)
        else:
            rows, glob = self._features._with_choices(problem, score, available)
        if self.table is not None:
            rows = np.column_stack((rows, self.table.rows))
        return rows, glob


_EMPTY_READING = "empty_reading.json"
_EMPTY_TERMS = "empty_reading.npy"


def _record_sha256(record):
    """Identify a record by all that it holds."""
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def _save_empty_reading(run_folder, problem):
    """Keep the Python scorer's reading of the empty plan for every later build of the run."""
    scorer = problem.evaluator
    # A class derived from the Python scorer may change what it returns, so only the scorer itself is saved.
    if type(scorer) is not ReferenceEvaluator:
        return
    initial = problem.initial_score
    record, terms = scorer._reading_record(initial.state, initial.indicators)
    record.update(version=__version__, terms=terms is not None)
    if terms is not None:
        saved = io.BytesIO()
        np.save(saved, terms, allow_pickle=False)
        record.update(terms_sha256=hashlib.sha256(saved.getvalue()).hexdigest())
        temporary = run_folder / (_EMPTY_TERMS + ".tmp")
        temporary.write_bytes(saved.getvalue())
        temporary.replace(run_folder / _EMPTY_TERMS)
    # The checksum is taken of the record as a later build reads it from the file.
    record = json.loads(json.dumps(record, allow_nan=False))
    record["sha256"] = _record_sha256(record)
    write_json(run_folder / _EMPTY_READING, record)


def _read_terms(saved):
    terms = np.load(io.BytesIO(saved), allow_pickle=False)
    if terms.ndim != 1 or terms.dtype != np.float64 or not np.isfinite(terms).all() or (terms < 0).any():
        raise ValueError("invalid empty-plan terms")
    return terms


def _load_empty_reading(run_folder, scorer):
    """Load a compatible reading and return the reason for any refusal."""
    try:
        data = (run_folder / _EMPTY_READING).read_bytes()
    except FileNotFoundError:
        if (run_folder / _EMPTY_TERMS).exists() or (run_folder / "first_gains.json").exists():
            return "unreadable record"
        return None
    record = json.loads(data)
    if record.pop("sha256") != _record_sha256(record):
        return "record checksum mismatch"
    if record["version"] != __version__:
        return "package version changed"
    if record["scorer"] != json.loads(json.dumps(dict(scorer.settings))):
        return "scoring recipe changed"
    if record.get("terms") is not bool(scorer.min_probability):
        return "missing or invalid terms"
    terms = None
    if record["terms"]:
        try:
            saved = (run_folder / _EMPTY_TERMS).read_bytes()
            if hashlib.sha256(saved).hexdigest() != record["terms_sha256"]:
                return "terms checksum mismatch"
            terms = _read_terms(saved)
        except Exception:
            return "missing or invalid terms"
    scorer._remember(record, terms)
    return None


def _remember_empty_reading(run_folder, scorer):
    """Offer the saved score only to the exact reference scorer. A failed read costs one fresh score."""
    if type(scorer) is not ReferenceEvaluator:
        return
    try:
        reason = _load_empty_reading(run_folder, scorer)
    except Exception:
        reason = "unreadable record"
    if reason:
        _warn_recompute(reason)


def _load_training_problem(settings, run_folder=None, identity=None):
    if settings.producer == "graphab":
        jar, command = graphab_paths(settings.graphab_jar, settings.java)
        missing = []
        if jar is None:
            missing.append("Graphab JAR missing")
        elif not jar.is_file():
            missing.append(f"Graphab JAR not found: {jar}")
        if command is None:
            missing.append("Java missing")
        if missing:
            raise ValueError("the Graphab training scorer needs its tools: " + ", ".join(missing))
    producer = build_case_producer(settings)
    try:
        cache_dir = None
        if run_folder is not None:
            _remember_empty_reading(run_folder, producer)
            cache_dir = run_folder / "footprints"
        return load_problem(
            settings.case_folder, settings.budget, producer=producer, cache_dir=cache_dir, case_identity=identity
        )
    except BaseException:
        producer.close()
        raise


def case_problem_factory(settings, run_folder, identity=None):
    """Rebuild the configured producer in the process that owns the problem."""
    return partial(_load_training_problem, settings, run_folder, identity)


def _gain_statistics(record, groups, table):
    if table is not None:
        return _GainStatistics()  # The table supplies its own checked statistics.
    with_gains = "first_gain" in groups
    if "seconds" not in record and "processes" not in record:
        if "scores" not in record:
            return _GainStatistics()
        # 0.2.0 saved gains even when the policy did not use them.
        with_gains = isinstance(record.get("gains"), list)
        record = dict(record, seconds=0.0, processes=0)
    return _GainStatistics(*check_statistics(record, with_gains=with_gains))


def load_case_features(
    run_folder, groups, neighborhood_metric="starting_cost", *, settings=None, require_binding=False
):
    """Read the preparation record, keeping any saved gains in the original polygon order."""
    saved = json.loads((run_folder / "first_gains.json").read_bytes())
    if not isinstance(saved, dict):
        raise ValueError("first_gains.json must contain an object")
    if saved.get("neighborhood_metric", "starting_cost") != neighborhood_metric:
        raise ValueError("neighborhood_metric in first_gains.json does not match the run settings")
    table = load_table(settings, saved, run_folder, require_binding=require_binding)
    gains = saved.get("gains")
    if gains is None and "first_gain" in groups:
        raise ValueError("first_gains.json holds no gains: the run was prepared without first_gain")
    digest = saved.get("case_sha256")
    return _CaseFeatures(
        tuple(saved["unit_ids"]),
        saved["empty_objective"],
        tuple(gains) if gains is not None else None,
        groups,
        CaseIdentity(digest) if digest else None,
        neighborhood_metric,
        table,
        _gain_statistics(saved, groups, table),
    )


def _score_actions(problem, initial, actions):
    return [problem.score(initial.plan.add(action), previous=initial).objective for action in actions]


def _remove_gain_work(folder):
    deadline = time.monotonic() + 10
    while True:
        try:
            shutil.rmtree(folder)
            return
        except FileNotFoundError:
            return
        except OSError:
            if os.name != "nt":
                raise
            if time.monotonic() >= deadline:
                return
            time.sleep(0.05)


def _stop_gain_process(process):
    if process.poll() is not None:
        return
    try:
        if os.name == "nt":
            # The venv launcher may have started a separate Python interpreter.
            taskkill = Path(os.environ["SystemRoot"]) / "System32" / "taskkill.exe"
            result = subprocess.run(
                [taskkill, "/F", "/T", "/PID", str(process.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            if result.returncode:
                try:
                    # A child that is ending by itself can make taskkill fail.
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    result.check_returncode()
        else:
            os.killpg(process.pid, signal.SIGKILL)
    finally:
        process.kill()
        process.wait()


@contextmanager
def _held_interrupt():
    """Hold an interrupt of the main thread back and deliver it when the block has ended."""
    held = []
    handler = signal.getsignal(signal.SIGINT)
    if threading.current_thread() is not threading.main_thread() or not callable(handler):
        yield held
        return
    signal.signal(signal.SIGINT, lambda number, frame: held.append(number))
    try:
        yield held
    finally:
        signal.signal(signal.SIGINT, handler)
        if held:
            signal.raise_signal(signal.SIGINT)


def _collect_first_gains(pending, objectives, count, held):
    """Put each child's results back in action order, stopping at an error or interrupt."""
    while pending and not held:
        for process, (index, output, errors) in list(pending.items()):
            status = process.poll()
            if status is None:
                continue
            del pending[process]
            if status != 0 or not output.is_file():
                lines = errors.read_text(encoding="utf-8", errors="replace").splitlines()
                last = lines[-1] if lines else ""
                raise RuntimeError(f"a process that scores the first gains failed with status {status}: {last}")
            objectives[index::count] = pickle.loads(output.read_bytes())
        if pending:
            time.sleep(0.05)


def _score_in_processes(factory, actions, count, folder):
    started = time.perf_counter()
    environment = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(entry for entry in sys.path if isinstance(entry, str)),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    objectives = [0.0] * len(actions)
    pending = {}
    # A child of a killed launch can outlive its folder and write a late reply.
    launch = uuid4().hex
    cleanup = ExitStack()
    # An interrupt between two instructions could miss a child or the folder: it waits for the cleanup.
    with _held_interrupt() as held:
        try:
            cleanup.callback(_remove_gain_work, folder)
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            for index in range(count):
                if held:
                    break
                inputs = folder / f"{launch}-{index}.in"
                output = folder / f"{launch}-{index}.out"
                errors = folder / f"{launch}-{index}.err"
                inputs.write_bytes(pickle.dumps((factory, list(actions[index::count]))))
                with errors.open("wb") as stderr:
                    process = subprocess.Popen(
                        [sys.executable, "-P", "-m", "augurl.rl.case_gain_process", inputs, output],
                        env=environment,
                        stderr=stderr,
                        start_new_session=os.name != "nt",
                    )
                    cleanup.callback(_stop_gain_process, process)
                    pending[process] = (index, output, errors)
            _collect_first_gains(pending, objectives, count, held)
            seconds = time.perf_counter() - started
        except BaseException as error:
            try:
                cleanup.close()
            except BaseException as cleanup_error:
                error.add_note(f"First-gain cleanup also failed: {cleanup_error}")
            raise
        cleanup.close()
    if held:
        raise KeyboardInterrupt
    return objectives, seconds


def _reuse_case(settings, run_folder):
    features = load_case_features(run_folder, settings.feature_groups, settings.neighborhood_metric, settings=settings)
    if features.identity is None:
        raise ValueError("first_gains.json lacks the case identity needed to continue training")
    factory = case_problem_factory(settings, run_folder, features.identity)
    with closing(factory()) as problem:
        features.check_problem(problem)
        _save_empty_reading(run_folder, problem)
    return factory, features


def prepare_case(settings, *, reuse_gains=False):
    """Score each legal singleton once when first_gain is used and return the training problem and feature callables.

    Gains are in case-file unit order, relative to the empty objective. A zero
    empty objective requires static rewards and observations without first_gain.
    An unavailable polygon has no legal singleton and its gain is zero, as in
    RestorationFeatures. Continuing from a checkpoint passes reuse_gains to read
    the saved record without rescoring any polygon.
    """
    run_folder = Path(settings.run_folder).resolve()
    work = run_folder / "first-gains-work"
    _remove_gain_work(work)
    if reuse_gains:
        return _reuse_case(settings, run_folder)
    identity = CaseIdentity()
    factory = case_problem_factory(settings, run_folder, identity)
    with closing(factory()) as problem:
        _save_empty_reading(run_folder, problem)
        initial = problem.initial_score
        if initial.objective == 0:
            if settings.reward_scale == "initial_objective":
                raise ValueError("reward_scale='initial_objective' requires a positive empty-plan objective")
            if "first_gain" in settings.feature_groups:
                raise ValueError("feature_groups with first_gain requires a nonzero empty-plan objective")
        unit_ids = problem.units.ids
        assert unit_ids is not None
        measurements = read_table(settings, problem.units)
        gains = None
        scores = processes = 0
        seconds = 0.0
        if "first_gain" in settings.feature_groups:
            actions = problem.available_actions(initial.plan)
            scores = len(actions)
            runners = settings.num_env_runners
            if runners == "auto":
                runners = config.resolve_env_runners(runners)
            count = min(scores, runners)
            if count >= 2:
                processes = count
                objectives, seconds = _score_in_processes(factory, actions, count, work)
            else:
                started = time.perf_counter()
                objectives = _score_actions(problem, initial, actions)
                seconds = time.perf_counter() - started if actions else 0.0
            values = [0.0] * len(unit_ids)
            for action, objective in zip(actions, objectives, strict=True):
                values[problem.units.index(action[1])] = float(
                    (objective - initial.objective) / (initial.objective or 1.0)
                )
            gains = tuple(values)
        empty_objective = float(initial.objective)
        record = {
            "scores": scores,
            "seconds": seconds,
            "processes": processes,
            "unit_ids": unit_ids,
            "empty_objective": empty_objective,
            "gains": gains,
            "gain_scale": "relative_to_empty" if initial.objective else "absolute",
            "case_sha256": identity.sha256,
        }
        if settings.neighborhood_metric == "grid":
            record["neighborhood_metric"] = "grid"
        table = add_table(settings, record, measurements)
        write_json(run_folder / "first_gains.json", record)
        return factory, _CaseFeatures(
            unit_ids,
            empty_objective,
            gains,
            settings.feature_groups,
            identity,
            settings.neighborhood_metric,
            table,
            _gain_statistics(record, settings.feature_groups, table),
        )
