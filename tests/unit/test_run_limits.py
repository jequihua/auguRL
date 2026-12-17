"""Time limits, interruptions and cleanup during a training launch."""

import _thread
import faulthandler
import io
import json
import logging
import os
import re
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest
import yaml
from learner_algorithm import algorithm_with_learner
from pydantic import ValidationError

from augurl.__main__ import main
from augurl.io import RunSettings
from augurl.rl import case_judging, case_training, run_training, train
from augurl.rl.case_metrics import iteration_record


def _wait_for_the_limit():
    until = time.monotonic() + 20
    while time.monotonic() < until:
        time.sleep(0.01)
    raise AssertionError("the limit did not stop the stage")


@pytest.fixture(autouse=True)
def exits(monkeypatch):
    statuses = []
    monkeypatch.setattr(run_training, "_CLEANUP_SECONDS", 5.0)
    monkeypatch.setattr(run_training.os, "_exit", statuses.append)
    # The real timer would end the test process.
    monkeypatch.setattr(run_training, "faulthandler", Mock())
    yield statuses
    assert statuses == []


@pytest.fixture
def launch(tmp_path, monkeypatch):
    algorithm = algorithm_with_learner()
    start = Mock()

    @contextmanager
    def session(config, directory, *, on_runtime_error):
        try:
            start()
            yield algorithm
        except BaseException:
            on_runtime_error(str(directory))
            raise

    def record(result, iteration, seconds):
        return {
            "iteration": iteration,
            "seconds": seconds,
            "episodes": 4,
            "scores": 1,
            "undelivered_episodes_iteration": 0,
        }

    monkeypatch.setattr(run_training, "training_session", session)
    monkeypatch.setattr(run_training, "iteration_record", record)
    monkeypatch.setattr(run_training, "library_versions", lambda: {})

    def run(train_hook=None, *, start_hook=None, prepare=None, iterations=2, hours=1, policy_scorer=None, **options):
        start.side_effect = start_hook
        algorithm.train.side_effect = train_hook
        settings = RunSettings(run_folder=tmp_path / "run", iterations=iterations, hours=hours, **options)
        return run_training.train_run(
            settings,
            prepare or (lambda *_: (lambda: None, None)),
            policy_scorer=policy_scorer,
            build_config=MagicMock(),
        )

    return run


def _slow_cleanup(monkeypatch, train_hook, seconds):
    algorithm = MagicMock()
    algorithm.train.side_effect = train_hook

    @contextmanager
    def session(config, directory, *, on_runtime_error):
        try:
            yield algorithm
        finally:
            time.sleep(seconds)

    monkeypatch.setattr(run_training, "training_session", session)


def _check_limit_status(error, train_command, monkeypatch, capsys):
    assert type(error) is TimeoutError
    for failure, status in [(error, 75), (TimeoutError(str(error)), 1)]:
        monkeypatch.setattr(case_training, "_train_case", Mock(side_effect=failure))
        assert main(train_command) == status
        assert capsys.readouterr().err.splitlines() == [f"augurl: {error}"]


def test_iteration_limit_ends_the_launch(tmp_path, launch, train_command, monkeypatch, capsys):
    calls = iter((lambda: None, _wait_for_the_limit))
    with pytest.raises(TimeoutError, match=r"^sample_timeout_s: iteration 2 did not finish within 1 seconds") as caught:
        launch(lambda: next(calls)(), sample_timeout_s=1)
    folder = tmp_path / "run"
    summary = json.loads((folder / "summary.json").read_bytes())
    assert summary["launches"][-1]["lost_iteration"] == 2
    assert json.loads((folder / "iterations/0001.json").read_bytes())["limit_seconds"] == 1.0
    assert summary["status"] == "failed"
    assert summary["stop_reason"] == "TimeoutError"
    _check_limit_status(caught.value, train_command, monkeypatch, capsys)


def test_start_limit_ends_the_launch(tmp_path, launch, train_command, monkeypatch, capsys):
    started = time.monotonic()
    with pytest.raises(
        TimeoutError, match=r"^start_timeout_s: Ray and the sampling workers were not ready after 1 seconds"
    ) as caught:
        launch(start_hook=_wait_for_the_limit, start_timeout_s=1)
    assert time.monotonic() - started < 3
    summary = json.loads((tmp_path / "run/summary.json").read_bytes())
    assert summary["status"] == "failed"
    assert summary["stop_reason"] == "TimeoutError"
    assert summary["launches"][-1]["start_limit_seconds"] == 1.0
    _check_limit_status(caught.value, train_command, monkeypatch, capsys)


@pytest.mark.parametrize(("stage", "lost_iteration"), [("start", None), ("iteration", 1)])
def test_deadline_stops_a_stage(launch, monkeypatch, stage, lost_iteration):
    monkeypatch.setattr(run_training, "can_start_iteration", lambda *_: True)
    hooks = {"start_hook" if stage == "start" else "train_hook": _wait_for_the_limit}
    summary = launch(iterations=1, hours=0.0003, **hooks)
    assert summary["status"] == "finished"
    assert summary["stop_reason"] == f"deadline_during_{stage}"
    assert summary["launches"][-1]["lost_iteration"] == lost_iteration


def test_auto_start_limit_follows_the_problem_build(launch):
    def prepare(settings, continuing, summary):
        summary["launches"][-1]["problem_build_seconds"] = 2.0
        return lambda: None, None

    summary = launch(prepare=prepare, iterations=1)
    assert summary["launches"][-1]["start_limit_seconds"] == 906.0


@pytest.mark.parametrize(("continuing", "expected"), [(False, 3.3), (True, 3.5)])
def test_problem_build_leaves_out_the_first_gains(tmp_path, monkeypatch, continuing, expected):
    monkeypatch.setattr(case_training, "perf_counter", Mock(side_effect=[10.0, 13.5]))
    stats = SimpleNamespace(scores=1, processes=0, seconds=0.2)
    features = SimpleNamespace(table=None, statistics=stats)
    monkeypatch.setattr(case_training, "prepare_case", Mock(return_value=(None, features)))
    (tmp_path / "first_gains.json").write_text('{"seconds": 0.2}', encoding="utf-8")
    summary = {"iterations": 0, "scores_total": 0, "launches": [{}]}
    case_training._prepare(SimpleNamespace(run_folder=tmp_path), continuing, summary)
    assert summary["launches"][-1]["problem_build_seconds"] == expected


def test_auto_limit_follows_the_longest_iteration(launch, tmp_path):
    def training_step():
        started = time.monotonic()
        while time.monotonic() - started < 0.2:
            time.sleep(0.01)

    launch(training_step, iterations=3)
    folder = tmp_path / "run" / "iterations"
    first, second, third = [json.loads((folder / f"{i:04d}.json").read_bytes())["limit_seconds"] for i in range(1, 4)]
    assert first is None
    assert 900.6 <= second <= 902
    assert third >= second


def test_an_interrupt_of_the_user_stays_an_interrupt(launch):
    with pytest.raises(KeyboardInterrupt):
        launch(Mock(side_effect=KeyboardInterrupt), sample_timeout_s=60)


def test_no_limit_outside_the_main_thread(launch, tmp_path):
    with ThreadPoolExecutor(max_workers=1) as pool:
        summary = pool.submit(
            launch,
            lambda: time.sleep(1.5),
            start_hook=lambda: time.sleep(1.2),
            iterations=1,
            sample_timeout_s=1,
            start_timeout_s=1,
        ).result()
    assert summary["status"] == "finished"
    assert summary["launches"][-1]["start_limit_seconds"] is None
    assert json.loads((tmp_path / "run/iterations/0001.json").read_bytes())["limit_seconds"] is None


def test_cleanup_that_hangs_ends_the_process(launch, exits, capsys, monkeypatch):
    monkeypatch.setattr(run_training, "_CLEANUP_SECONDS", 0.2)
    _slow_cleanup(monkeypatch, _wait_for_the_limit, 0.6)
    with pytest.raises(TimeoutError):
        launch(sample_timeout_s=1)
    assert exits == [75]
    exits.clear()
    assert capsys.readouterr().err.splitlines()[-1] == (
        "augurl: the launch did not end within 0 seconds after its time limit; "
        "the process exits. Continue the run with --continue."
    )


@pytest.mark.parametrize("ignored", [True, False])
def test_a_sigint_from_outside_goes_to_the_handler_before(launch, ignored):
    received = []

    def record(number, frame):
        received.append(number)

    def training_step():
        try:
            signal.raise_signal(signal.SIGINT)
        except KeyboardInterrupt as error:
            raise AssertionError("the external SIGINT interrupted the stage") from error
        _wait_for_the_limit()

    handler = signal.SIG_IGN if ignored else record
    previous = signal.signal(signal.SIGINT, handler)
    try:
        with pytest.raises(TimeoutError, match=r"^sample_timeout_s: iteration 1 "):
            launch(training_step, sample_timeout_s=1)
        assert signal.getsignal(signal.SIGINT) == handler
        assert received == ([] if ignored else [signal.SIGINT])
    finally:
        signal.signal(signal.SIGINT, previous)


def test_an_interrupt_on_its_way_lands_before_the_record(launch, tmp_path, monkeypatch):
    interrupt = threading.Timer(0.5, _thread.interrupt_main)
    monkeypatch.setattr(_thread, "interrupt_main", interrupt.start)
    try:
        with pytest.raises(TimeoutError, match=r"^sample_timeout_s: iteration 1 "):
            launch(lambda: time.sleep(1.2), sample_timeout_s=1)
    finally:
        interrupt.cancel()
    assert not (tmp_path / "run/iterations/0001.json").exists()


@pytest.mark.parametrize(
    "result", [{}, {"env_runners": {}}, {"env_runners": {"case_returns": {"count": float("nan")}}}]
)
def test_an_empty_round_names_its_cause(result):
    with pytest.raises(RuntimeError) as caught:
        iteration_record(result, 3, 1.0)
    assert (
        str(caught.value)
        == "iteration 3 received no episode: every sampling worker failed or was restarting during the round"
    )


@pytest.mark.parametrize("setting", ["sample_timeout_s", "start_timeout_s"])
@pytest.mark.parametrize("value", ["auto", 1, 2.5, 604800])
def test_time_limits_accept(tmp_path, setting, value):
    settings = RunSettings(run_folder=tmp_path, iterations=2, hours=1, **{setting: value})
    assert getattr(settings, setting) == value


@pytest.mark.parametrize("setting", ["sample_timeout_s", "start_timeout_s"])
@pytest.mark.parametrize("value", [0, 0.5, 604801, True, "fast", float("nan"), None])
def test_time_limits_refuse(tmp_path, setting, value):
    with pytest.raises(
        ValidationError, match=f"{setting} must be auto or a number of seconds from 1 to 604800 inclusive"
    ):
        RunSettings(run_folder=tmp_path, iterations=2, hours=1, **{setting: value})


@pytest.mark.parametrize("error", [KeyboardInterrupt(), RuntimeError()])
def test_session_stops_the_algorithm_unless_interrupted(tmp_path, tmp_path_factory, monkeypatch, error):
    ray = Mock()
    ray.is_initialized.return_value = False
    monkeypatch.setattr(train, "ray", ray)
    monkeypatch.setattr(train, "check_local_node", Mock())
    monkeypatch.setattr(train, "training_storage", Mock())
    parent = tmp_path_factory.mktemp("t")
    runtime = parent / "ray"
    runtime.mkdir()
    monkeypatch.setattr(train.tempfile, "gettempdir", lambda: str(parent))
    monkeypatch.setattr(train.tempfile, "mkdtemp", lambda **kwargs: str(runtime))
    config = SimpleNamespace(num_env_runners=0, algo_class=Mock())
    with pytest.raises(type(error)), train.training_session(config, tmp_path) as algorithm:
        raise error
    if isinstance(error, KeyboardInterrupt):
        algorithm.stop.assert_not_called()
    else:
        algorithm.stop.assert_called_once_with()
    ray.shutdown.assert_called_once_with(wait_for_processes=True)


@pytest.fixture
def train_command(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text("case_folder: case\nbudget: 2\ndistance: 5\nhours: 1\niterations: 1\n", encoding="utf-8")
    return ["train", str(path), "--run-folder", str(tmp_path / "run")]


@pytest.mark.parametrize(
    ("error", "status", "last", "trace"),
    [
        (TimeoutError("iteration limit"), 1, "augurl: iteration limit", False),
        (TypeError("producer must be reference"), 1, "augurl: producer must be reference", False),
        (yaml.YAMLError("bad\nindent"), 1, "augurl: bad indent", False),
        (KeyError("env_runners"), 1, "augurl: KeyError: 'env_runners'", True),
        (AssertionError(), 1, "augurl: AssertionError", True),
    ],
)
def test_cli_exit_status_and_last_line(train_command, monkeypatch, capsys, error, status, last, trace):
    monkeypatch.setattr(case_training, "_train_case", Mock(side_effect=error))
    assert main(train_command) == status
    lines = capsys.readouterr().err.splitlines()
    if trace:
        assert lines[0] == "Traceback (most recent call last):"
        assert lines[-1] == last
    else:
        assert lines == [last]


@pytest.mark.parametrize("command", ["train", "train_then_judge", "judge"])
def test_file_timeouts_do_not_request_continuation(train_command, monkeypatch, capsys, command):
    timeout = TimeoutError("file unavailable")
    training = Mock(side_effect=timeout) if command == "train" else Mock(return_value={"iterations": 1})
    judge = Mock(side_effect=timeout)
    monkeypatch.setattr(case_training, "_train_case", training)
    monkeypatch.setattr(case_judging, "judge_case", judge)
    assert main(["judge", train_command[-1]] if command == "judge" else train_command) == 1
    assert training.called == (command != "judge")
    assert judge.called == (command != "train")
    assert capsys.readouterr().err.splitlines() == ["augurl: file unavailable"]


@pytest.mark.parametrize("kind", [ValueError, TypeError, RuntimeError, OSError, TimeoutError])
@pytest.mark.parametrize("context", ["reset", "worker_with_reset", "worker_without_reset", "worker"])
def test_cli_shows_worker_context_before_the_last_line(train_command, monkeypatch, capsys, kind, context):
    error = kind("missing\nlayer")
    error.add_note("unrelated note")
    reset = "Raised by reset 4 of runner 2, for the problem 'west'."
    trace = ["Raised on sampling worker 2:", "Traceback (most recent call last):", f"{kind.__name__}: missing", "layer"]
    if context != "worker":
        error.add_note(reset)
    if context == "worker_with_reset":
        trace.append(reset)
    if context != "reset":
        error.add_note("\n".join(trace) + "\n")
    monkeypatch.setattr(case_training, "_train_case", Mock(side_effect=error))
    assert main(train_command) == 1
    expected = [] if context == "reset" else trace
    if context in ("reset", "worker_without_reset"):
        expected = [*expected, reset]
    assert capsys.readouterr().err.splitlines() == [*expected, "augurl: missing layer"]


@pytest.mark.parametrize(("iterations", "finished"), [(1, 0), (3, 2)])
def test_cli_continues_later_without_judging_an_unfinished_run(tmp_path, monkeypatch, capsys, iterations, finished):
    path = tmp_path / "settings.yaml"
    path.write_text(
        f"case_folder: case\nbudget: 2\ndistance: 5\nhours: 1\niterations: {iterations}\n", encoding="utf-8"
    )
    judge = Mock(side_effect=AssertionError("an unfinished run is not judged"))
    monkeypatch.setattr(case_judging, "judge_case", judge)
    monkeypatch.setattr(case_training, "_train_case", Mock(return_value={"iterations": finished}))
    assert main(["train", str(path), "--run-folder", str(tmp_path / "run")]) == 75
    assert capsys.readouterr().err.splitlines()[-1] == (
        f"augurl: {finished} of {iterations} iterations have finished; continue the run with --continue"
    )
    judge.assert_not_called()


def test_cli_judges_a_finished_run(train_command, tmp_path, monkeypatch):
    judge = Mock()
    monkeypatch.setattr(case_judging, "judge_case", judge)
    monkeypatch.setattr(case_training, "_train_case", Mock(return_value={"iterations": 1}))
    assert main(train_command) == 0
    judge.assert_called_once()
    assert judge.call_args.args == (tmp_path / "run", None)


def test_progress_lines(train_command, monkeypatch, capsys):
    def report_progress(*args, **kwargs):
        logging.getLogger("augurl.rl.run_training").info("launch 1: preparing the problem")
        return {"iterations": 0}

    monkeypatch.setattr(case_training, "_train_case", report_progress)
    logger = logging.getLogger("augurl")
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    assert main(train_command) == 75
    pair = r"\d\d"
    timestamp = rf"\d{{4}}-{pair}-{pair} {pair}:{pair}:{pair}"
    assert re.search(
        rf"^{timestamp} augurl: launch 1: preparing the problem$",
        capsys.readouterr().err,
        re.MULTILINE,
    )
    assert logger.handlers == handlers
    assert logger.level == level
    assert logger.propagate == propagate


def test_copy_of_ray_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(run_training, "_LOG_FILE_BYTES", 10)
    runtime = tmp_path / "runtime"
    older = runtime / "session_1/logs"
    older.mkdir(parents=True)
    (older / "old.out").write_bytes(b"old")
    newer = runtime / "session_2/logs"
    (newer / "events").mkdir(parents=True)
    (newer / "raylet.out").write_bytes(b"ready")
    (newer / "events/big.log").write_bytes(b"x" * 11)

    target = tmp_path / "copy"
    assert run_training._copy_ray_logs(runtime, target) is True
    assert sorted(path.relative_to(target).as_posix() for path in target.rglob("*")) == ["raylet.out", "skipped.txt"]
    assert (target / "raylet.out").read_bytes() == b"ready"
    assert (target / "skipped.txt").read_bytes() == b"events/big.log\n"
    empty = tmp_path / "empty"
    (empty / "session_1/logs").mkdir(parents=True)
    assert run_training._copy_ray_logs(empty, tmp_path / "empty-copy") is False
    assert run_training._copy_ray_logs(tmp_path / "missing", tmp_path / "missing-copy") is False


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"sample_timeout_s": 1}, RuntimeError("a sampling worker died")),
        ({"hours": 0.0003}, RuntimeError("a sampling worker died")),
        ({"hours": 0.0003}, KeyboardInterrupt()),
    ],
)
def test_an_iteration_error_before_the_limit_keeps_its_message(launch, monkeypatch, tmp_path, options, error):
    def fail():
        time.sleep(0.5)
        raise error

    monkeypatch.setattr(run_training, "can_start_iteration", lambda *_: True)
    _slow_cleanup(monkeypatch, fail, 1.0)
    with pytest.raises(type(error)) as caught:
        launch(iterations=1, **options)
    assert caught.value is error
    summary = json.loads((tmp_path / "run/summary.json").read_bytes())
    assert summary["status"] == "failed"
    assert summary["stop_reason"] == type(error).__name__


@pytest.mark.parametrize("options", [{"sample_timeout_s": 1}, {"hours": 0.0003}])
def test_an_iteration_error_survives_a_slow_scorer_close(launch, monkeypatch, tmp_path, options):
    error = RuntimeError("a sampling worker died")

    def fail():
        time.sleep(0.5)
        raise error

    @contextmanager
    def policy_scorer(settings):
        try:
            yield Mock()
        finally:
            time.sleep(1.0)

    monkeypatch.setattr(run_training, "can_start_iteration", lambda *_: True)
    with pytest.raises(RuntimeError) as caught:
        launch(fail, iterations=1, policy_scorer=policy_scorer, **options)
    assert caught.value is error
    summary = json.loads((tmp_path / "run/summary.json").read_bytes())
    assert summary["status"] == "failed"
    assert summary["stop_reason"] == "RuntimeError"


def test_a_deadline_beyond_the_longest_timer(launch, monkeypatch):
    failures = []
    monkeypatch.setattr(threading, "excepthook", failures.append)
    summary = launch(lambda: time.sleep(0.2), iterations=1, hours=2000)
    assert summary["status"] == "finished"
    assert failures == []


@pytest.mark.parametrize("options", [{"start_timeout_s": 1}, {"hours": 0.0003}])
def test_a_start_error_before_the_limit_keeps_its_message(launch, monkeypatch, tmp_path, options):
    def fail():
        time.sleep(0.5)
        raise RuntimeError("a sampling worker could not start")

    copy = Mock(side_effect=lambda *_: time.sleep(1.0))
    monkeypatch.setattr(run_training, "_copy_ray_logs", copy)
    monkeypatch.setattr(run_training, "can_start_iteration", lambda *_: True)
    with pytest.raises(RuntimeError, match=r"^a sampling worker could not start$"):
        launch(start_hook=fail, **options)
    copy.assert_called_once()
    summary = json.loads((tmp_path / "run/summary.json").read_bytes())
    assert summary["status"] == "failed"
    assert summary["stop_reason"] == "RuntimeError"


def test_the_exit_timer_does_not_cut_the_copy_of_the_logs(launch, monkeypatch, exits):
    monkeypatch.setattr(run_training, "_CLEANUP_SECONDS", 0.2)
    copy = Mock(side_effect=lambda *_: time.sleep(0.6))
    monkeypatch.setattr(run_training, "_copy_ray_logs", copy)
    with pytest.raises(TimeoutError, match=r"^start_timeout_s: "):
        launch(start_hook=_wait_for_the_limit, start_timeout_s=1)
    copy.assert_called_once()
    assert exits == []


def test_each_limit_arms_the_last_resort_and_the_end_of_its_stage_cancels_it(launch, monkeypatch):
    monkeypatch.setattr(run_training, "_LAST_RESORT_SECONDS", 7.0)
    launch(start_timeout_s=100, sample_timeout_s=50)
    armed = call.dump_traceback_later
    cancelled = call.cancel_dump_traceback_later()
    assert run_training.faulthandler.mock_calls == [
        armed(112.0, exit=os.name != "nt"),
        cancelled,
        armed(62.0, exit=os.name != "nt"),
        cancelled,
        armed(62.0, exit=os.name != "nt"),
        cancelled,
        cancelled,
    ]


def test_the_last_resort_stays_after_the_limit_until_ray_has_shut_down(launch, monkeypatch):
    timer = run_training.faulthandler
    during_cleanup = []

    @contextmanager
    def session(config, directory, *, on_runtime_error):
        algorithm = MagicMock()
        algorithm.train.side_effect = _wait_for_the_limit
        try:
            yield algorithm
        finally:
            during_cleanup.append(timer.mock_calls[-1])

    monkeypatch.setattr(run_training, "training_session", session)
    with pytest.raises(TimeoutError):
        launch(sample_timeout_s=1)
    # Armed with the limit for 1 + 5 + 60 seconds, and again for 5 + 60 when the limit fired.
    armed = call.dump_traceback_later
    assert during_cleanup == [armed(65.0, exit=os.name != "nt")]
    assert timer.mock_calls[-3:] == [
        armed(66.0, exit=os.name != "nt"),
        armed(65.0, exit=os.name != "nt"),
        call.cancel_dump_traceback_later(),
    ]


def test_a_timer_that_the_end_of_its_stage_replaced_arms_no_last_resort(launch):
    armed = []

    def fire_from_the_main_thread():
        timers = [thread for thread in threading.enumerate() if isinstance(thread, threading.Timer)]
        [timer] = [thread for thread in timers if not thread.finished.is_set()]
        run_training.faulthandler.reset_mock()
        # The main thread is not the stage's timer, as a timer is not that the end of its stage has replaced.
        timer.function("start")
        armed.extend(run_training.faulthandler.mock_calls)

    launch(start_hook=fire_from_the_main_thread, start_timeout_s=100, sample_timeout_s=50)
    assert armed == []


def test_no_last_resort_outside_the_main_thread(launch):
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(launch, start_timeout_s=100, sample_timeout_s=50).result()
    assert run_training.faulthandler.mock_calls == []


class _NoDescriptor:
    def write(self, text):
        return len(text)


class _FailingDescriptor(_NoDescriptor):
    def fileno(self):
        raise OSError("no descriptor")


def _closed_file(tmp_path):
    stream = (tmp_path / "closed").open("w")
    stream.close()
    return stream


@pytest.mark.parametrize(
    ("stream", "seconds"),
    [
        (lambda tmp_path: None, 1000.0),
        (lambda tmp_path: io.StringIO(), 1000.0),
        (lambda tmp_path: _NoDescriptor(), 1000.0),
        (lambda tmp_path: _FailingDescriptor(), 1000.0),
        (_closed_file, 1000.0),
        (lambda tmp_path: sys.stderr, threading.TIMEOUT_MAX + 180),
    ],
    ids=[
        "no stream",
        "a stream in memory",
        "no descriptor",
        "a descriptor that fails",
        "a closed file",
        "a time beyond the timer",
    ],
)
def test_the_launch_goes_on_where_the_last_resort_cannot_be_armed(tmp_path, monkeypatch, stream, seconds):
    monkeypatch.setattr(run_training, "faulthandler", faulthandler)
    monkeypatch.setattr(sys, "stderr", stream(tmp_path))
    try:
        run_training._arm_last_resort(seconds)
    finally:
        faulthandler.cancel_dump_traceback_later()
