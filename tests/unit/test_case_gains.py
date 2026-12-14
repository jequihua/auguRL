import importlib.util
import json
import os
import pickle
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import closing, suppress
from copy import deepcopy
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import rasterio
import shapefile

from augurl.families.connectivity import training_recipe
from augurl.families.connectivity.features import RestorationFeatures
from augurl.io import load_problem
from augurl.io.synthetic import write_synthetic_case
from augurl.problem import Problem
from augurl.rl import case_features, case_gain_process
from augurl.rl.case_features import _CaseFeatures, case_problem_factory, load_case_features, prepare_case
from augurl.rl.case_settings import CaseTrainingSettings


def test_first_gain_count_excludes_unavailable_polygons(tmp_path, monkeypatch):
    case = write_synthetic_case(tmp_path / "case", size=5, seed=17)
    settings = CaseTrainingSettings(
        case_folder=case, run_folder=tmp_path / "run", distance=10, budget=2, iterations=1, hours=1
    )
    available = Problem.available_actions
    monkeypatch.setattr(Problem, "available_actions", lambda problem, plan: available(problem, plan)[:2])
    prepare_case(settings)
    saved = json.loads((settings.run_folder / "first_gains.json").read_bytes())
    assert saved["unit_ids"] == [0, 1, 2, 3]
    assert saved["scores"] == 2
    assert saved["gains"][2:] == [0.0, 0.0]


@pytest.mark.parametrize("relative", ["river-holdout", "ghabx-case-study-datasets/river"])
def test_package_accepts_study_folder_names(tmp_path, relative):
    case = write_synthetic_case(tmp_path / relative, size=5, seed=17)
    with closing(load_problem(case, 2, training_recipe(), cache_dir=tmp_path / "cache")) as problem:
        assert problem.units.ids == (0, 1, 2, 3)
    settings = CaseTrainingSettings(
        case_folder=case, run_folder=tmp_path / "run", distance=10, budget=2, iterations=1, hours=1
    )
    factory, _ = prepare_case(settings)
    with closing(factory()) as problem:
        assert problem.units.ids == (0, 1, 2, 3)


@pytest.mark.parametrize("groups", [("first_gain",), ()])
def test_only_the_caller_scores_singletons_for_features(tmp_path, monkeypatch, groups):
    from ray import cloudpickle

    from augurl.rl.train import ProblemEnv, build_training_config

    case = write_synthetic_case(tmp_path / "case", size=5, seed=17)
    settings = CaseTrainingSettings(
        case_folder=case,
        run_folder=tmp_path / "run",
        distance=10,
        probability=0.2,
        cutoff=0.01,
        budget=2,
        iterations=1,
        hours=1,
        feature_groups=groups,
    )
    calls = []
    score_plan = Problem.score

    def counted(problem, plan, **kwargs):
        score = score_plan(problem, plan, **kwargs)
        if len(plan.choices) == 1:
            (action,) = plan.choices
            empty = problem.initial_score.objective
            calls.append((action[1], (score.objective - empty) / empty))
        return score

    monkeypatch.setattr(Problem, "score", counted)
    factory, features = prepare_case(settings)
    expected_units = [0, 1, 2, 3] if groups else []
    assert sorted(unit for unit, _ in calls) == expected_units
    record = json.loads((settings.run_folder / "first_gains.json").read_text(encoding="utf-8"))
    assert record["unit_ids"] == [0, 1, 2, 3]
    assert record["scores"] == len(calls)
    assert record["gain_scale"] == "relative_to_empty"
    assert record["gains"] == ([dict(calls)[unit] for unit in expected_units] if groups else None)
    assert len(list((settings.run_folder / "footprints").glob("*.npz"))) == 1

    # Both the continued driver and its new workers receive the original values.
    resumed_factory, resumed_features = prepare_case(settings, reuse_gains=True)
    assert resumed_features.gains == (tuple(record["gains"]) if groups else None)
    assert resumed_features.unit_ids == tuple(record["unit_ids"])
    assert resumed_features.initial_objective == record["empty_objective"]
    assert len(calls) == len(expected_units)

    config = build_training_config(factory, feature_function=features).env_config
    # The local environment receives a config copy; remote workers receive a
    # serialized configuration. Even a copy after first use must travel cleanly.
    for transfer in (deepcopy, lambda values: cloudpickle.loads(cloudpickle.dumps(values))):
        config = transfer(config)
        with closing(ProblemEnv(config)) as env:
            observation, _ = env.reset(seed=42)
            if groups:
                np.testing.assert_array_equal(observation["units"][:, -1], record["gains"])
            else:
                assert observation["units"].shape == (4, 2)
            env.reset(seed=42)
    resumed_config = build_training_config(resumed_factory, feature_function=resumed_features).env_config
    with closing(ProblemEnv(resumed_config)) as env:
        env.reset(seed=42)
    assert len(calls) == len(expected_units)


@pytest.mark.parametrize("changed", ["geometry", "attributes", "resistance", "grid"])
def test_continuation_refuses_replaced_case_inputs(tmp_path, changed):
    case = write_synthetic_case(tmp_path / "case", size=5, seed=17)
    settings = CaseTrainingSettings(
        case_folder=case, run_folder=tmp_path / "run", budget=2, distance=10, iterations=2, hours=1
    )
    factory, _ = prepare_case(settings)
    saved = (settings.run_folder / "first_gains.json").read_bytes()
    if changed == "grid":
        for layer in ("habitat", "resistance"):
            with rasterio.open(case / f"case_{layer}.tif", "r+") as raster:
                raster.transform = rasterio.Affine(1, 0, 0.1, 0, -1, 5)
    elif changed == "resistance":
        with rasterio.open(case / "case_resistance.tif", "r+") as raster:
            values = raster.read(1)
            values[values > 1] += 1
            raster.write(values, 1)
    else:
        path = case / "case_candidates.shp"
        with shapefile.Reader(str(path)) as reader:
            shapes = reader.shapes()
            ids = [record["id"] for record in reader.records()]
        if changed == "geometry":
            shapes = shapes[1:] + shapes[:1]
        with shapefile.Writer(str(path), shapeType=shapefile.POLYGON) as writer:
            writer.field("id", "N", decimal=0)
            if changed == "attributes":
                writer.field("value", "N", decimal=0)
            for polygon, unit_id in zip(shapes, ids, strict=False):
                writer.shape(polygon)
                writer.record(*([unit_id, 5] if changed == "attributes" else [unit_id]))

    with pytest.raises(ValueError, match="case_folder inputs differ"):
        prepare_case(settings, reuse_gains=True)
    # A worker loading after the driver's validation sees the same guard.
    with pytest.raises(ValueError, match="case_folder inputs differ"):
        factory()
    assert (settings.run_folder / "first_gains.json").read_bytes() == saved


def test_old_first_gains_can_be_used_for_judging(tmp_path):
    case = write_synthetic_case(tmp_path / "case", size=5, seed=17)
    settings = CaseTrainingSettings(
        case_folder=case, run_folder=tmp_path / "run", budget=2, distance=10, iterations=2, hours=1
    )
    prepare_case(settings)
    path = settings.run_folder / "first_gains.json"
    saved = json.loads(path.read_bytes())
    del saved["case_sha256"]
    path.write_text(json.dumps(saved), encoding="utf-8")
    features = load_case_features(settings.run_folder, settings.feature_groups)
    with closing(case_problem_factory(settings, settings.run_folder, features.identity)()) as problem:
        rows, _ = features(problem, problem.initial_score)
        np.testing.assert_array_equal(rows[:, -1], saved["gains"])
    with pytest.raises(ValueError, match="lacks the case identity"):
        prepare_case(settings, reuse_gains=True)


def _gain_settings(tmp_path, **options):
    return CaseTrainingSettings(
        case_folder=write_synthetic_case(tmp_path / "case", size=5, seed=17),
        run_folder=tmp_path / "run",
        budget=2,
        distance=10,
        iterations=1,
        hours=1,
        **options,
    )


@pytest.mark.parametrize("metric", ["starting_cost", "grid"])
@pytest.mark.parametrize("with_gains", [False, True])
def test_case_neighborhoods_survive_reuse_and_worker_transfer(tmp_path, monkeypatch, metric, with_gains):
    from ray import cloudpickle

    groups = ("surroundings", "plan_surroundings") + (("first_gain",) if with_gains else ())
    settings = _gain_settings(tmp_path, neighborhood_metric=metric, feature_groups=groups)
    factory, fresh = prepare_case(settings)
    path = settings.run_folder / "first_gains.json"
    original = path.read_bytes()
    record = json.loads(original)
    assert record["scores"] == (4 if with_gains else 0)
    if metric == "grid":
        assert record["neighborhood_metric"] == "grid"
    else:
        assert "neighborhood_metric" not in record

    with closing(factory()) as problem:
        initial = problem.initial_score
        action = problem.available_actions(initial.plan)[0]
        after = problem.score(initial.plan.add(action), previous=initial)
        direct = RestorationFeatures(groups=groups, neighborhood_metric=metric)
        expected = [direct(problem, score) for score in (initial, after)]
        other = "grid" if metric == "starting_cost" else "starting_cost"
        alternate = RestorationFeatures(groups=groups, neighborhood_metric=other)
        for score, (rows, _) in zip((initial, after), expected, strict=True):
            assert not np.array_equal(rows, alternate(problem, score)[0])

        def no_singletons(problem, plan, **kwargs):
            if plan.choices:
                pytest.fail("scored a singleton again")
            return score_plan(problem, plan, **kwargs)

        score_plan = Problem.score
        monkeypatch.setattr(Problem, "score", no_singletons)
        _, reused = prepare_case(settings, reuse_gains=True)
        assert reused == fresh
        assert path.read_bytes() == original
        fresh(problem, initial)
        worker = cloudpickle.loads(cloudpickle.dumps(fresh))
        assert worker._problem is None
        assert worker._features is None
        builders = [fresh, reused, worker]
        if metric == "starting_cost":
            legacy = _CaseFeatures(fresh.unit_ids, fresh.initial_objective, fresh.gains, groups, fresh.identity)
            assert legacy == fresh
            builders.append(legacy)
        for builder in builders:
            for score, (rows, glob) in zip((initial, after), expected, strict=True):
                actual, actual_glob = builder(problem, score)
                np.testing.assert_array_equal(actual, rows)
                np.testing.assert_array_equal(actual_glob, glob)


@pytest.mark.parametrize("metric", ["starting_cost", "grid"])
def test_reuse_checks_metric_even_without_surroundings_or_gains(tmp_path, metric):
    settings = _gain_settings(tmp_path, neighborhood_metric=metric, feature_groups=())
    prepare_case(settings)
    path = settings.run_folder / "first_gains.json"
    saved = json.loads(path.read_bytes())
    assert saved["gains"] is None
    if metric == "grid":
        assert saved.pop("neighborhood_metric") == "grid"
    else:
        assert "neighborhood_metric" not in saved
        saved["neighborhood_metric"] = "grid"
    for damaged in (saved, dict(saved, neighborhood_metric=None)):
        path.write_text(json.dumps(damaged), encoding="utf-8")
        with pytest.raises(ValueError) as error:
            prepare_case(settings, reuse_gains=True)
        assert "neighborhood_metric" in str(error.value)
        assert "first_gains.json" in str(error.value)
    path.write_bytes(b"{")
    with pytest.raises(json.JSONDecodeError):
        prepare_case(settings, reuse_gains=True)


def test_prepare_case_resolves_auto_workers_for_first_gains(tmp_path, monkeypatch):
    settings = _gain_settings(tmp_path, num_env_runners="auto")
    monkeypatch.setattr("augurl.io.config.available_processors", lambda: 3)

    def score(factory, actions, processes, work):
        assert processes == 2
        return [1.0] * len(actions), 0.0

    monkeypatch.setattr(case_features, "_score_in_processes", score)
    prepare_case(settings)
    record = json.loads((settings.run_folder / "first_gains.json").read_bytes())
    assert record["processes"] == 2


def test_unused_first_gains_score_only_the_empty_plan(tmp_path, monkeypatch):
    settings = _gain_settings(tmp_path, feature_groups=("geometry",), num_env_runners=3)
    scored = []
    score = Problem._score

    def counted(problem, plan, *args, **kwargs):
        result = score(problem, plan, *args, **kwargs)
        scored.append((len(plan.choices), result.objective))
        return result

    monkeypatch.setattr(Problem, "_score", counted)
    _, features = prepare_case(settings)
    assert scored == [(0, features.initial_objective)]
    assert features.gains is None
    assert len(features.identity.sha256) == 64
    record = settings.run_folder / "first_gains.json"
    original = record.read_bytes()
    assert json.loads(original) == {
        "unit_ids": [0, 1, 2, 3],
        "empty_objective": features.initial_objective,
        "gain_scale": "relative_to_empty",
        "case_sha256": features.identity.sha256,
        "scores": 0,
        "gains": None,
        "seconds": 0.0,
        "processes": 0,
    }

    _, resumed = prepare_case(settings, reuse_gains=True)
    assert resumed == features
    assert scored == [(0, features.initial_objective), (0, features.initial_objective)]
    assert record.read_bytes() == original


@pytest.mark.parametrize("workers", [0, 1])
def test_serial_first_gains_use_the_empty_plan_objective(tmp_path, workers):
    settings = _gain_settings(tmp_path, num_env_runners=workers)
    factory, features = prepare_case(settings)
    with closing(factory()) as problem:
        initial = problem.initial_score
        expected = [
            (problem.score(initial.plan.add(action), previous=initial).objective - initial.objective)
            / initial.objective
            for action in problem.available_actions(initial.plan)
        ]
    path = settings.run_folder / "first_gains.json"
    record = json.loads(path.read_bytes())
    assert features.gains == tuple(expected)
    assert record["gains"] == expected
    assert record["processes"] == 0
    assert record["seconds"] > 0

    del record["processes"], record["seconds"]
    path.write_text(json.dumps(record), encoding="utf-8")
    assert load_case_features(settings.run_folder, settings.feature_groups).gains == tuple(expected)


@pytest.mark.parametrize(("workers", "actions", "processes"), [(2, 4, 2), (3, 4, 3), (3, 2, 2), (3, 1, 0)])
def test_first_gains_from_processes_match_serial_gains(tmp_path, monkeypatch, workers, actions, processes):
    settings = _gain_settings(tmp_path)
    available = Problem.available_actions
    monkeypatch.setattr(Problem, "available_actions", lambda problem, plan: available(problem, plan)[:actions])
    _, serial = prepare_case(settings)
    parallel = settings.model_copy(update={"num_env_runners": workers, "run_folder": tmp_path / "parallel"})
    _, features = prepare_case(parallel)
    record = json.loads((parallel.run_folder / "first_gains.json").read_bytes())
    assert features.gains == serial.gains
    assert record["gains"] == list(serial.gains)
    assert record["scores"] == actions
    assert record["processes"] == processes
    assert record["seconds"] > 0
    assert not (parallel.run_folder / "first-gains-work").exists()


_ACTIONS = [("restore", 0), ("restore", 1)]
_BUSY_SECONDS = 60


def _busy_or_failing_factory(factory, parent_pid, ready, address):
    if os.getpid() == parent_pid:
        return factory()
    if (ready.parent / "first-gains-work" / "stale").exists():
        raise ValueError("stale work was still present when the child started")
    _, actions = pickle.loads(Path(sys.argv[1]).read_bytes())
    if actions[0][1] == 0:
        # Keep the connection open for the lifetime of the busy interpreter.
        with socket.create_connection(address, timeout=_BUSY_SECONDS) as connection:
            ready.write_text(str(time.monotonic()), encoding="utf-8")
            connection.recv(1)
        raise TimeoutError("the busy child finished waiting")
    deadline = time.monotonic() + _BUSY_SECONDS
    while not ready.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("the busy child never started")
        time.sleep(0.02)
    raise ArithmeticError("failed to score a candidate")


def test_failed_first_gain_process_ends_its_busy_sibling(tmp_path, monkeypatch):
    settings = _gain_settings(tmp_path, num_env_runners=2)
    work = settings.run_folder / "first-gains-work"
    work.mkdir(parents=True)
    (work / "stale").touch()
    ready = settings.run_folder / "busy"
    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(3)
        address = listener.getsockname()

        def build(*args):
            return partial(_busy_or_failing_factory, case_problem_factory(*args), os.getpid(), ready, address)

        monkeypatch.setattr(case_features, "case_problem_factory", build)
        with pytest.raises(RuntimeError) as caught:
            prepare_case(settings)
        assert str(caught.value) == (
            "a process that scores the first gains failed with status 1: ArithmeticError: failed to score a candidate"
        )
        assert time.monotonic() - float(ready.read_text(encoding="utf-8")) < _BUSY_SECONDS / 2
        with listener.accept()[0] as connection:
            connection.settimeout(3)
            # Terminating an interpreter can close its socket with a reset on Windows.
            with suppress(ConnectionResetError):
                assert connection.recv(1) == b""
    assert not (settings.run_folder / "first_gains.json").exists()
    assert not work.exists()


@pytest.mark.parametrize("record_gains", [{"gains": None}, {}])
def test_first_gain_group_requires_recorded_gains(tmp_path, record_gains):
    settings = _gain_settings(tmp_path, feature_groups=())
    prepare_case(settings)
    path = settings.run_folder / "first_gains.json"
    record = json.loads(path.read_bytes())
    del record["gains"]
    record.update(record_gains)
    path.write_text(json.dumps(record), encoding="utf-8")
    assert load_case_features(settings.run_folder, ()).gains is None
    with pytest.raises(ValueError) as caught:
        load_case_features(settings.run_folder, ("first_gain",))
    assert str(caught.value) == "first_gains.json holds no gains: the run was prepared without first_gain"


_THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def _report_threads(factory, folder):
    path = folder / f"threads-{os.getpid()}.json"
    path.write_text(json.dumps([os.environ.get(key) for key in _THREAD_VARIABLES]), encoding="utf-8")
    return factory()


def test_first_gain_processes_set_only_their_own_thread_limits(tmp_path, monkeypatch):
    settings = _gain_settings(tmp_path, num_env_runners=2)
    for key, count in zip(_THREAD_VARIABLES, ("2", "3", "4"), strict=True):
        monkeypatch.setenv(key, count)
    monkeypatch.setattr(
        case_features,
        "case_problem_factory",
        lambda *args: partial(_report_threads, case_problem_factory(*args), tmp_path),
    )
    prepare_case(settings)
    assert [os.environ[key] for key in _THREAD_VARIABLES] == ["2", "3", "4"]
    observed = {path.name: json.loads(path.read_bytes()) for path in tmp_path.glob("threads-*.json")}
    assert observed.pop(f"threads-{os.getpid()}.json") == ["2", "3", "4"]
    assert list(observed.values()) == [["1", "1", "1"], ["1", "1", "1"]]


def test_first_gain_process_scores_closes_and_reports_errors(tmp_path, monkeypatch, capsys):
    settings = _gain_settings(tmp_path)
    factory = case_problem_factory(settings, settings.run_folder)
    with closing(factory()) as problem:
        initial = problem.initial_score
        actions = problem.available_actions(initial.plan)[::-1]
        expected = [problem.score(initial.plan.add(action), previous=initial).objective for action in actions]
        assert case_features._score_actions(problem, initial, actions) == expected
    request, output = tmp_path / "request", tmp_path / "objectives"
    request.write_bytes(pickle.dumps((factory, actions)))
    closed = []
    close = Problem.close

    def count_close(problem):
        closed.append(problem)
        close(problem)

    monkeypatch.setattr(Problem, "close", count_close)
    assert case_gain_process._main(request, output) == 0
    assert pickle.loads(output.read_bytes()) == expected
    assert len(closed) == 1
    output.unlink()

    def refuse(problem, plan, **kwargs):
        raise ValueError("cannot score the candidate")

    monkeypatch.setattr(Problem, "score", refuse)
    assert case_gain_process._main(request, output) == 1
    assert capsys.readouterr().err.splitlines()[-1] == "ValueError: cannot score the candidate"
    assert len(closed) == 2
    assert not output.exists()


def test_first_gain_summary_counts_each_process_empty_plan_once(tmp_path):
    from augurl.rl.case_training import _prepare

    settings = _gain_settings(tmp_path, num_env_runners=2)
    summary = {"iterations": 0, "scores_total": 0}
    _prepare(settings, False, summary)
    assert summary["scores_first_gains"] == 4
    assert summary["scores_empty_plan"] == 3
    assert summary["scores_total"] == 7

    _prepare(settings, True, summary)
    assert summary["scores_first_gains"] == 4
    assert summary["scores_empty_plan"] == 4
    assert summary["scores_total"] == 8


def _report_origin(name):
    raise LookupError(Path(importlib.util.find_spec(name).origin).parent.name)


def test_first_gain_process_finds_modules_where_the_caller_finds_them(tmp_path, monkeypatch):
    for folder in ("caller", "elsewhere"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "gain_origin_probe.py").write_text("", encoding="utf-8")
    monkeypatch.chdir(tmp_path / "elsewhere")
    monkeypatch.setattr(sys, "path", [tmp_path / "elsewhere", str(tmp_path / "caller"), *sys.path])
    importlib.invalidate_caches()
    assert Path(importlib.util.find_spec("gain_origin_probe").origin).parent.name == "caller"
    with pytest.raises(RuntimeError) as caught:
        case_features._score_in_processes(
            partial(_report_origin, "gain_origin_probe"), _ACTIONS, 2, tmp_path / "first-gains-work"
        )
    assert str(caught.value) == "a process that scores the first gains failed with status 1: LookupError: caller"
    assert not (tmp_path / "first-gains-work").exists()
    assert "gain_origin_probe" not in sys.modules


def _interrupt_after(function, calls, counted):
    def interrupted(*args, **kwargs):
        result = function(*args, **kwargs)
        if counted(*args, **kwargs):
            calls.append(result)
            if len(calls) == 1:
                signal.raise_signal(signal.SIGINT)
        return result

    return interrupted


@pytest.mark.parametrize("moment", ["folder", "start"])
@pytest.mark.parametrize("raises", [True, False])
def test_interrupt_waits_for_first_gain_cleanup(tmp_path, monkeypatch, moment, raises):
    work = tmp_path / "first-gains-work"
    made, started, delivered = [], [], []

    def record(number, frame):
        delivered.append((number, work.exists(), [process.poll() is None for process in started]))
        if raises:
            raise KeyboardInterrupt

    if moment == "folder":
        monkeypatch.setattr(Path, "mkdir", _interrupt_after(Path.mkdir, made, lambda path, **options: path == work))
    monkeypatch.setattr(
        case_features.subprocess,
        "Popen",
        _interrupt_after(
            subprocess.Popen,
            started,
            lambda command, **options: "augurl.rl.case_gain_process" in command,
        ),
    )
    previous = signal.signal(signal.SIGINT, record)
    try:
        with pytest.raises(KeyboardInterrupt):
            case_features._score_in_processes(partial(time.sleep, _BUSY_SECONDS), _ACTIONS, 2, work)
        assert signal.getsignal(signal.SIGINT) is record
    finally:
        signal.signal(signal.SIGINT, previous)
        for process in started:
            case_features._stop_gain_process(process)
    assert len(started) == (0 if moment == "folder" else 1)
    assert delivered == [(signal.SIGINT, False, [False] * len(started))]


def test_first_gain_processes_start_outside_the_main_thread(tmp_path):
    caught = []

    def run():
        try:
            case_features._score_in_processes(partial(int, "x"), _ACTIONS, 2, tmp_path / "first-gains-work")
        except RuntimeError as error:
            caught.append(str(error))

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    assert caught == [
        "a process that scores the first gains failed with status 1: "
        "ValueError: invalid literal for int() with base 10: 'x'"
    ]


def test_first_gain_processes_use_a_work_folder_that_is_still_there(tmp_path):
    work = tmp_path / "first-gains-work"
    work.mkdir()
    (work / "stale").touch()
    with pytest.raises(RuntimeError) as caught:
        case_features._score_in_processes(partial(int, "x"), _ACTIONS, 2, work)
    assert str(caught.value) == (
        "a process that scores the first gains failed with status 1: "
        "ValueError: invalid literal for int() with base 10: 'x'"
    )
    assert not work.exists()


if os.name == "nt":

    @pytest.mark.parametrize("ends", [True, False])
    def test_failed_taskkill_is_an_error_only_while_the_process_runs(monkeypatch, ends):
        calls = []

        class Process:
            pid = 1

            def poll(self):
                return None

            def wait(self, timeout=None):
                calls.append(("wait", timeout))
                if timeout is not None and not ends:
                    raise subprocess.TimeoutExpired("worker", timeout)
                return 1

            def kill(self):
                calls.append(("kill",))

        monkeypatch.setattr(
            case_features.subprocess,
            "run",
            lambda command, **options: subprocess.CompletedProcess(command, 255),
        )
        if ends:
            case_features._stop_gain_process(Process())
        else:
            with pytest.raises(subprocess.CalledProcessError):
                case_features._stop_gain_process(Process())
        assert calls == [("wait", 10), ("kill",), ("wait", None)]
