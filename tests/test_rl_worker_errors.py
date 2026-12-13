"""An error on a sampling worker reaches the process that trains."""

import copy
import importlib
import json
import pickle
import re
import shutil
import sys
import time
import traceback
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import ray
import torch
from ray.rllib.env.single_agent_env_runner import SingleAgentEnvRunner

from augurl.core import Budget, Units
from augurl.evaluate.external.tool import ExternalToolError
from augurl.families.connectivity import Kernel
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.problem import Problem
from augurl.rl import train, worker_errors
from augurl.rl.callbacks import DropFailedEpisodes
from augurl.rl.case_metrics import CaseTrainingCallbacks
from augurl.rl.train import ProblemEnv, build_training_config, training_session
from augurl.rl.worker_errors import ReportingEnvRunner, WorkerErrors, raise_worker_error, worker_error_reports
from unit.training_child import report_ray_starts, run_training_child

REFUSAL = "the trial refuses this problem"
ONLY_HERE = "family_of_the_main_process"
WITHOUT_WORKERS = SimpleNamespace(num_env_runners=0)
ONE_WORKER = SimpleNamespace(num_env_runners=1)
TWO_WORKERS = SimpleNamespace(num_env_runners=2)


@pytest.fixture(autouse=True)
def restore_torch_threads():
    previous = torch.get_num_threads()
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def store(monkeypatch):
    """The session's actor without a Ray runtime: the calls reach one `WorkerErrors` in this process.

    A call gives its name with its result, and `get` records the name before it gives the result, so a test sees
    which calls the code waited for.
    """
    kept = WorkerErrors()
    kept.started, kept.handed, kept.waited = [], [], []
    kept.load = kept.handed.append

    def call(name):
        return SimpleNamespace(remote=lambda *arguments: (name, getattr(kept, name)(*arguments)))

    handle = SimpleNamespace(loaded=call("load"), record=call("record"), take=call("take"))

    def remote(**options):
        return lambda actor: SimpleNamespace(remote=lambda: kept.started.append((options, actor)) or handle)

    def get(pending):
        kept.waited.append(pending[0])
        return pending[1]

    local = SimpleNamespace(
        is_initialized=lambda: True, get_actor={"augurl-worker-errors": handle}.__getitem__, get=get, remote=remote
    )
    monkeypatch.setattr(worker_errors, "ray", local)
    return kept


def raised(error, cause=None):
    try:
        raise error from cause
    except Exception as caught:
        return caught


def in_the_context_of(error, context):
    error.__context__ = context
    return error


class NeedsTwo(Exception):
    def __init__(self, first, second):
        super().__init__(first)


def fail_to_load():
    raise LookupError("no")


class Family:
    class LoadsBadly(Exception):
        def __reduce__(self):
            return fail_to_load, ()


class NeverPickled(Exception):
    def __reduce__(self):
        raise pickle.PicklingError("no")


class NeverPickledEither(Exception):
    def __reduce__(self):
        raise TypeError("no")


class LoadsAsText(Exception):
    def __reduce__(self):
        return str, ("text",)


class NoText(Exception):
    def __str__(self):
        raise TypeError("no")


class RefusesNotes(Exception):
    __notes__ = ()


def problem():
    landscape = connectivity_landscape([[1, 0, 0], [0, 0, 1]], [[1, 20, 20], [20, 20, 1]], 1)
    return Problem(
        landscape,
        Units(landscape.shape),
        {"restore": Restore({1, 2, 3, 4}, 1)},
        Budget({"selections": 2}),
        ReferenceEvaluator(Kernel(5, 0.5)),
    )


def refuse(kind=ValueError, cause=None):
    raise kind(REFUSAL) from cause


def test_a_reported_error_is_raised_with_its_type_message_cause_and_the_whole_worker_traceback(store):
    worker_errors._report(raised(ValueError(REFUSAL), KeyError("layer")), 2)
    assert store.waited == ["record"]
    cause = IndexError("list index out of range")
    with pytest.raises(ValueError, match=f"^{REFUSAL}\n") as caught:
        raise_worker_error(cause)
    assert type(caught.value) is ValueError and str(caught.value) == REFUSAL
    assert caught.value.__cause__ is cause
    (note,) = caught.value.__notes__
    assert note.startswith(
        "Raised on sampling worker 2:\nKeyError: 'layer'\n\nThe above exception was the direct cause "
    )
    assert note.endswith(f"    raise error from cause\nValueError: {REFUSAL}\n")
    raise_worker_error()
    assert store.waited == ["record", "take", "take"]


def test_the_first_report_is_raised_once_and_every_other_is_dropped(store):
    worker_errors._report(raised(ValueError("first")), 1)
    worker_errors._report(raised(KeyError("second")), 2)
    with pytest.raises(ValueError, match="^first\n"):
        raise_worker_error()
    worker_errors._report(raised(KeyError("third")), 2)
    raise_worker_error()


@pytest.mark.parametrize(
    "error",
    [
        NeedsTwo("text", 2),
        Family.LoadsBadly("text"),
        LoadsAsText("text"),
        NeverPickled("text"),
        NeverPickledEither("text"),
    ],
    ids=["not_loaded", "loading_fails", "loads_as_text", "not_pickled", "pickling_fails"],
)
def test_an_error_that_cannot_be_sent_arrives_as_a_runtime_error_with_its_type_and_message(store, error):
    worker_errors._report(raised(error), 3)
    with pytest.raises(RuntimeError, match=f"^{type(error).__name__}: text\n") as caught:
        raise_worker_error()
    assert type(caught.value) is RuntimeError
    assert f"{type(error).__name__}: text" in caught.value.__notes__[0]


def test_the_error_of_an_external_scorer_arrives_as_itself_from_a_worker_and_through_a_copy(store):
    error = raised(ExternalToolError(["tool", "--run"], "last line", "exit status 3"))
    worker_errors._report(error, 1)
    with pytest.raises(ExternalToolError) as caught:
        raise_worker_error()
    assert caught.value.__notes__[0].startswith("Raised on sampling worker 1:\n")
    # Ray copies an error that leaves `Algorithm.train`, with and without sampling workers.
    for arrived in (caught.value, copy.copy(error)):
        assert type(arrived) is ExternalToolError and arrived is not error
        assert (arrived.args, arrived.command, arrived.output_tail) == (error.args, ("tool", "--run"), "last line")


def test_an_error_of_a_class_that_is_defined_where_it_is_raised_arrives_as_itself(store):
    class Local(Exception):
        pass

    worker_errors._report(raised(Local(REFUSAL)), 1)
    with pytest.raises(Local, match=f"^{REFUSAL}\n"):
        raise_worker_error()


def test_an_error_without_a_text_is_reported_by_its_type(store):
    worker_errors._report(raised(NoText()), 1)
    assert store.first[2] == "NoText"
    with pytest.raises(NoText) as caught:
        raise_worker_error()
    assert caught.value.__notes__[0].startswith("Raised on sampling worker 1:\n")


def test_an_error_that_refuses_a_note_is_raised_without_it(store):
    worker_errors._report(raised(RefusesNotes(REFUSAL)), 1)
    cause = IndexError("list index out of range")
    with pytest.raises(RefusesNotes, match=f"^{REFUSAL}$") as caught:
        raise_worker_error(cause)
    assert caught.value.__notes__ == () and caught.value.__cause__ is cause


@pytest.mark.parametrize("runner_index", [0, None])
def test_the_main_process_reports_nothing(store, runner_index):
    worker_errors._report(raised(ValueError(REFUSAL)), runner_index)
    assert store.first is None


def test_without_a_ray_runtime_nothing_is_reported_or_raised_and_none_starts():
    assert not ray.is_initialized()
    worker_errors._report(raised(ValueError(REFUSAL)), 1)
    raise_worker_error()
    assert not ray.is_initialized()


def test_a_report_that_fails_leaves_the_error_and_a_look_that_fails_raises_nothing(store, monkeypatch):
    monkeypatch.setattr(store, "record", MagicMock(side_effect=OSError("gone")))
    worker_errors._report(raised(ValueError(REFUSAL)), 1)
    store.record.assert_called_once()
    monkeypatch.setattr(store, "take", MagicMock(side_effect=OSError("gone")))
    raise_worker_error()
    store.take.assert_called_once()
    monkeypatch.setattr(worker_errors.ray, "get_actor", MagicMock(side_effect=ValueError("no actor")))
    worker_errors._report(raised(ValueError(REFUSAL)), 1)
    raise_worker_error()


@pytest.mark.parametrize("algorithm", ["ppo", "impala"])
def test_the_training_configuration_uses_the_reporting_worker_without_rllibs_wait(algorithm):
    minibatch = {"minibatch_size": 50, "train_batch_size": 50} if algorithm == "impala" else {}
    config = build_training_config(problem, algorithm=algorithm, **minibatch)
    assert config.env_runner_cls is ReportingEnvRunner
    assert config.delay_between_env_runner_restarts_s == 0
    assert config.restart_failed_env_runners is True
    assert config.max_num_env_runner_restarts == 1000


@pytest.mark.parametrize("kind", [ValueError, OSError])
def test_a_worker_reports_the_error_of_a_call_and_ends_and_returns_the_result_of_another(store, kind):
    runner = ReportingEnvRunner(config=build_training_config(problem, hidden=8), worker_index=2)
    try:
        assert runner.apply(lambda worker, plus, times: (worker.worker_index + plus) * times, 5, times=3) == 21
        with pytest.raises(SystemExit) as ended:
            runner.apply(func=lambda worker: sys.exit(3))
        assert ended.value.code == 3 and store.first is None
        started = time.monotonic()
        with pytest.raises(SystemExit) as ended:
            runner.apply(func=lambda worker: refuse(kind))
        assert ended.value.code == 1
        assert time.monotonic() - started < 5
        assert store.waited == ["record"]
        with pytest.raises(kind, match=f"^{REFUSAL}\n") as caught:
            raise_worker_error()
        assert caught.value.__notes__[0].startswith("Raised on sampling worker 2:\n")
        assert "in refuse\n" in caught.value.__notes__[0]
    finally:
        runner.stop()


def refuse_after_the_first_choice(problem, score, kind=ValueError):
    if score.plan.choices:
        refuse(kind, KeyError("layer"))
    return np.ones((len(problem.units.ids), 2)), np.zeros(1)


@pytest.mark.parametrize("kind", [ValueError, OSError])
def test_an_error_of_a_step_leaves_sampling_as_itself_with_its_cause_and_its_traceback(kind):
    features = partial(refuse_after_the_first_choice, kind=kind)
    runner = ReportingEnvRunner(
        config=build_training_config(problem, feature_function=features, hidden=8), worker_index=1
    )
    try:
        with pytest.raises(kind, match=f"^{REFUSAL}$") as caught:
            runner.sample()
        assert type(caught.value) is kind
        assert type(caught.value.__cause__) is KeyError and caught.value.__context__ is None
        trace = "".join(traceback.format_exception(caught.value))
        assert "in refuse_after_the_first_choice\n" in trace and "RuntimeError" not in trace
    finally:
        runner.stop()


def test_sampling_passes_its_options_on_and_returns_the_episodes():
    runner = ReportingEnvRunner(config=build_training_config(problem, hidden=8), worker_index=1)
    try:
        assert len(runner.sample(num_episodes=3)) == 3
    finally:
        runner.stop()


@pytest.mark.parametrize(
    ("error", "cause"),
    [
        (RuntimeError("its own text"), ValueError(REFUSAL)),
        (RuntimeError(), None),
        (in_the_context_of(RuntimeError(), ValueError(REFUSAL)), None),
        (NotImplementedError(), ValueError(REFUSAL)),
        (KeyError(), ValueError(REFUSAL)),
    ],
    ids=[
        "a_runtime_error_with_a_message",
        "a_runtime_error_without_a_cause",
        "a_runtime_error_with_a_context_alone",
        "a_derived_error",
        "another_error",
    ],
)
def test_sampling_keeps_every_other_error(monkeypatch, error, cause):
    def sample(runner, **options):
        raise error from cause

    runner = ReportingEnvRunner(config=build_training_config(problem, hidden=8), worker_index=1)
    monkeypatch.setattr(SingleAgentEnvRunner, "sample", sample)
    try:
        with pytest.raises(type(error)) as caught:
            runner.sample()
        assert caught.value is error
    finally:
        runner.stop()


@pytest.mark.parametrize("kind", [ValueError, OSError])
def test_a_worker_reports_the_error_of_its_construction(store, kind):
    with pytest.raises(kind, match=f"^{REFUSAL}$"):
        ReportingEnvRunner(config=build_training_config(partial(refuse, kind), hidden=8), worker_index=1)
    assert store.waited == ["record"]
    with pytest.raises(kind, match=f"^{REFUSAL}\n") as caught:
        raise_worker_error()
    assert caught.value.__notes__[0].startswith("Raised on sampling worker 1:\n")


def test_a_worker_reports_no_interrupt_of_its_construction(store):
    with pytest.raises(KeyboardInterrupt):
        ReportingEnvRunner(config=build_training_config(partial(refuse, KeyboardInterrupt), hidden=8), worker_index=1)
    assert store.first is None


@pytest.mark.parametrize("callbacks", [DropFailedEpisodes, CaseTrainingCallbacks])
def test_a_reported_error_ends_the_iteration_before_its_counts_are_read(store, callbacks):
    worker_errors._report(raised(ValueError(REFUSAL)), 1)
    algorithm = MagicMock()
    with pytest.raises(ValueError, match=f"^{REFUSAL}\n"):
        callbacks().on_train_result(algorithm=algorithm, result={})
    assert algorithm.mock_calls == []


@pytest.mark.parametrize("is_evaluation", [False, True])
@pytest.mark.parametrize("callbacks", [DropFailedEpisodes, CaseTrainingCallbacks])
def test_a_reported_error_ends_the_training_when_rllib_has_brought_a_worker_back(store, callbacks, is_evaluation):
    recreated = {"algorithm": MagicMock(), "env_runner_group": MagicMock(), "env_runner_indices": [1]}
    callbacks().on_env_runners_recreated(**recreated, is_evaluation=is_evaluation)
    worker_errors._report(raised(ValueError(REFUSAL)), 1)
    with pytest.raises(ValueError, match=f"^{REFUSAL}\n"):
        callbacks().on_env_runners_recreated(**recreated, is_evaluation=is_evaluation)


@pytest.mark.parametrize("config", [ONE_WORKER, TWO_WORKERS])
def test_one_actor_keeps_the_reports_and_has_loaded_the_configuration_when_the_block_begins(store, config):
    with worker_error_reports(config):
        assert (store.handed, store.waited) == ([config], ["load"])
    assert store.started == [({"num_cpus": 0, "name": "augurl-worker-errors"}, WorkerErrors)]


def test_no_actor_keeps_reports_without_workers(store):
    with worker_error_reports(WITHOUT_WORKERS):
        pass
    assert (store.started, store.handed) == ([], [])


def test_a_configuration_that_cannot_be_loaded_ends_the_session_before_its_block(store):
    store.load = MagicMock(side_effect=ImportError("No module named 'family'"))
    entered = []
    with pytest.raises(ImportError, match="^No module named 'family'$"):
        with worker_error_reports(TWO_WORKERS):
            entered.append(True)
    assert entered == []


def test_a_report_that_waits_when_the_block_ends_without_an_error_is_dropped(store):
    with worker_error_reports(TWO_WORKERS):
        worker_errors._report(raised(ValueError(REFUSAL)), 1)
    assert store.first is not None and not store.taken


def test_a_workers_error_that_was_raised_in_the_block_leaves_it_as_itself(store):
    with pytest.raises(ValueError, match="^first\n") as caught:
        with worker_error_reports(TWO_WORKERS):
            worker_errors._report(raised(ValueError("first")), 1)
            try:
                raise_worker_error()
            finally:
                worker_errors._report(raised(KeyError("second")), 2)
    assert caught.value.__cause__ is None


@pytest.mark.parametrize("left", [IndexError("list index out of range"), OSError("gone")], ids=["index", "os"])
def test_a_report_replaces_the_error_that_leaves_the_block_and_names_it_as_its_cause(store, left):
    with pytest.raises(ValueError, match=f"^{REFUSAL}\n") as caught:
        with worker_error_reports(TWO_WORKERS):
            worker_errors._report(raised(ValueError(REFUSAL)), 1)
            raise left
    assert caught.value.__cause__ is left


@pytest.mark.parametrize("error", [IndexError("its own"), KeyboardInterrupt()], ids=["no_report", "an_interrupt"])
def test_the_block_keeps_its_own_error_without_a_report_and_an_interrupt_with_one(store, error):
    with pytest.raises(type(error)) as caught:
        with worker_error_reports(TWO_WORKERS):
            if isinstance(error, KeyboardInterrupt):
                worker_errors._report(raised(ValueError(REFUSAL)), 1)
            raise error
    assert caught.value is error


class EndOfCases(StopIteration):
    pass


@pytest.fixture
def session(monkeypatch, tmp_path):
    backend = MagicMock()
    backend.is_initialized.return_value = False
    monkeypatch.setattr(train, "ray", backend)
    monkeypatch.setattr(train, "check_local_node", MagicMock())
    monkeypatch.setattr(train, "windows_ray_start_ports", nullcontext)
    monkeypatch.setattr(train, "ray_runtime_directory", lambda callback: nullcontext(str(tmp_path)))
    monkeypatch.setattr(train, "training_storage", lambda directory: None)
    algorithm = MagicMock()
    config = SimpleNamespace(num_env_runners=2, algo_class=MagicMock(return_value=algorithm))
    return training_session(config, tmp_path), config, backend, algorithm


@pytest.mark.parametrize("kind", [StopIteration, EndOfCases])
@pytest.mark.parametrize("when", ["reports", "build", "failed_build", "block", "iteration"])
def test_a_reported_stop_iteration_reaches_the_caller_as_itself(store, session, kind, when):
    context, config, backend, algorithm = session
    left = OSError("gone")
    error = raised(kind(REFUSAL))
    error.add_note("reset 4")
    note = "Raised on sampling worker 2:\n" + "".join(traceback.format_exception(error))
    entered = False

    def build(**kwargs):
        worker_errors._report(error, 2)
        if when == "failed_build":
            raise left
        return algorithm

    if when == "reports":
        context = worker_error_reports(TWO_WORKERS)
    elif when in ("build", "failed_build"):
        config.algo_class.side_effect = build
    with pytest.raises(kind) as caught:
        with context:
            entered = True
            if when in ("build", "failed_build"):
                pytest.fail("the session was entered")
            worker_errors._report(error, 2)
            if when == "iteration":
                raise_worker_error()
            raise left
    assert entered is (when not in ("build", "failed_build"))
    if when != "reports":
        assert store.handed == [config]
    assert type(caught.value) is kind and str(caught.value) == REFUSAL
    assert caught.value.__notes__ == ["reset 4", note]
    assert caught.value.__cause__ is (None if when in ("build", "iteration") else left)
    assert store.taken
    raise_worker_error()
    if when != "reports":
        backend.shutdown.assert_called_once_with(wait_for_processes=True)
        if when == "failed_build":
            algorithm.stop.assert_not_called()
        else:
            algorithm.stop.assert_called_once_with()


@pytest.mark.parametrize("kind", [StopIteration, RuntimeError])
def test_the_session_leaves_the_callers_stop_iteration_and_runtime_error_alone(store, session, kind):
    context, _, backend, algorithm = session
    error = kind("generator raised StopIteration")
    cause = StopIteration("the caller's cause")
    with pytest.raises(kind) as caught:
        with context:
            raise error from cause
    assert caught.value is error and caught.value.__cause__ is cause
    algorithm.stop.assert_called_once_with()
    backend.shutdown.assert_called_once_with(wait_for_processes=True)


def test_the_session_leaves_a_runtime_error_from_stop_iteration_at_startup_alone(store, session):
    context, config, backend, algorithm = session
    cause = StopIteration("the caller's cause")
    error = raised(RuntimeError("generator raised StopIteration"), cause)
    config.algo_class.side_effect = error
    with pytest.raises(RuntimeError) as caught:
        with context:
            pytest.fail("the session was entered")
    assert caught.value is error and caught.value.__cause__ is cause
    algorithm.stop.assert_not_called()
    backend.shutdown.assert_called_once_with(wait_for_processes=True)


def test_the_session_as_a_decorator_starts_a_new_context_for_each_call(store, session):
    context, _, backend, algorithm = session

    @context
    def train_once():
        assert backend.init.call_count == backend.shutdown.call_count + 1
        return backend.init.call_count

    assert (train_once(), train_once()) == (1, 2)
    assert backend.shutdown.call_count == algorithm.stop.call_count == 2


class TrainingFailed(RuntimeError):
    pass


@pytest.mark.parametrize("when", ["reports", "failed_build", "block"])
@pytest.mark.parametrize("kind", [RuntimeError, TrainingFailed, NeverPickled, StopIteration])
def test_a_report_replaces_a_departing_stop_iteration(store, session, kind, when):
    context, config, backend, algorithm = session
    left = EndOfCases("the caller's error")
    error = raised(kind(REFUSAL))
    note = "Raised on sampling worker 2:\n" + "".join(traceback.format_exception(error))

    def fail(**kwargs):
        worker_errors._report(error, 2)
        raise left

    if when == "reports":
        context = worker_error_reports(TWO_WORKERS)
    elif when == "failed_build":
        config.algo_class.side_effect = fail
    expected = RuntimeError if kind is NeverPickled else kind
    with pytest.raises(expected) as caught:
        with context:
            if when == "failed_build":
                pytest.fail("the session was entered")
            fail()
    assert type(caught.value) is expected
    assert str(caught.value) == (f"NeverPickled: {REFUSAL}" if kind is NeverPickled else REFUSAL)
    assert caught.value.__notes__ == [note] and caught.value.__cause__ is left
    assert store.taken
    if when != "reports":
        backend.shutdown.assert_called_once_with(wait_for_processes=True)
        assert algorithm.stop.call_count == (when == "block")


class RefusedOnWorkerTwo(ProblemEnv):
    def __init__(self, config):
        if config.worker_index == 2:
            refuse()
        super().__init__(config)


def _scenario(number):
    if number == 1:
        refuse()
    return problem()


def _sessions(directory):
    """Five real trainings with two sampling workers each; one JSON line for each."""
    options = {"num_env_runners": 2, "train_batch_size": 8, "minibatch_size": 4, "num_epochs": 1, "hidden": 8}
    impala = {**options, "algorithm": "impala", "train_batch_size": 50, "minibatch_size": 50}
    # A module that the main process has imported and that no process of Ray finds.
    here = directory / "here"
    here.mkdir()
    (here / f"{ONLY_HERE}.py").write_text("def factory():\n    raise AssertionError\n", encoding="utf-8")
    sys.path.insert(0, str(here))
    only_here = importlib.import_module(ONLY_HERE)
    sys.path.remove(str(here))
    configs = {
        "a_factory_of_the_main_process": build_training_config(only_here.factory, **options),
        "every_worker_at_its_build": build_training_config(refuse, **options),
        "worker_two_at_its_build": build_training_config(problem, **options).environment(env=RefusedOnWorkerTwo),
        "a_generated_problem": build_training_config(scenario_factory=_scenario, scenario_ids=range(4), **options),
        "a_step_with_impala": build_training_config(problem, feature_function=refuse_after_the_first_choice, **impala),
    }
    trained = {"a_generated_problem", "a_step_with_impala"}
    with report_ray_starts():
        for name, config in configs.items():
            started = time.monotonic()
            reached, iterations, kept = False, 0, []
            result = {"type": None, "message": None, "cause": None, "notes": []}
            try:
                with training_session(config, directory / name, on_runtime_error=kept.append) as algorithm:
                    # The seconds count from here: the start of Ray and of the workers depends on the machine.
                    reached, started = True, time.monotonic()
                    for _ in range(20 if name in trained else 0):
                        algorithm.train()
                        iterations += 1
            except Exception as error:
                result = {
                    "type": type(error).__name__,
                    "message": str(error),
                    "cause": type(error.__cause__).__name__,
                    "notes": getattr(error, "__notes__", []),
                }
            seconds = time.monotonic() - started
            row = {"name": name, **result, "reached": reached, "iterations": iterations, "seconds": seconds}
            row["kept"] = kept
            print(json.dumps(row), flush=True)


@pytest.fixture(scope="module")
def sessions(tmp_path_factory):
    directory = tmp_path_factory.mktemp("sessions")
    stdout = run_training_child([sys.executable, str(Path(__file__).resolve()), str(directory)], timeout=300)
    # Ray's own lines about a worker that ended reach standard output too.
    rows = {row["name"]: row for row in map(json.loads, (line for line in stdout.splitlines() if line[:1] == "{"))}
    # A session that an error ends keeps Ray's folder for its logs, and no later training removes it.
    for row in rows.values():
        for folder in row["kept"]:
            if Path(folder).name.startswith("ar-"):
                shutil.rmtree(folder, ignore_errors=True)
    return rows


@pytest.mark.parametrize(
    ("name", "causes", "workers", "resets", "reached"),
    [
        # RLlib's own error for no worker at all, which the refusal replaces.
        ("every_worker_at_its_build", ["IndexError"], "12", 0, False),
        # RLlib builds the algorithm on the worker that is left; the session ends before the caller's block.
        ("worker_two_at_its_build", ["NoneType"], "2", 0, False),
        # The error of a reset carries the note of the reset too.
        ("a_generated_problem", ["NoneType"], "12", 1, True),
        # The refusal ends the iteration, or replaces the error that RLlib raises for a worker it has lost.
        ("a_step_with_impala", ["NoneType", "ValueError"], "12", 0, True),
    ],
)
def test_a_refusal_on_a_sampling_worker_ends_a_real_training_with_that_refusal(
    sessions, name, causes, workers, resets, reached
):
    result = sessions[name]
    assert (result["type"], result["message"]) == ("ValueError", REFUSAL) and result["cause"] in causes, result
    *earlier, note = result["notes"]
    assert note.startswith("Raised on sampling worker ") and note[26] in workers, result
    assert f"in refuse\n    raise kind(REFUSAL) from cause\nValueError: {REFUSAL}\n" in note
    assert len(earlier) == resets, result
    for line in earlier:
        assert re.fullmatch(rf"Raised by reset \d+ of runner {note[26]}, for the problem 1\.", line), result
    # The error left the block's first lines or a call of `train`, never the end of twenty iterations.
    assert (result["reached"], result["iterations"] < 20) == (reached, True), result
    # RLlib waits 60 seconds before it ends a worker whose call failed, as in the last two trainings.
    assert not reached or result["seconds"] < 60, result
    assert [Path(folder).exists() for folder in result["kept"]] == [False], result


def test_a_factory_that_workers_cannot_import_ends_a_real_training_with_rays_error_that_names_the_module(sessions):
    result = sessions["a_factory_of_the_main_process"]
    assert result["type"] == "RayTaskError(RaySystemError)", result
    assert f"No module named '{ONLY_HERE}'" in result["message"], result
    assert (result["cause"], result["notes"], result["reached"]) == ("NoneType", [], False), result
    assert [Path(folder).exists() for folder in result["kept"]] == [False], result


if __name__ == "__main__":
    _sessions(Path(sys.argv[1]))
