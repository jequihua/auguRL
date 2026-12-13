"""Time limits on a real launch with two sampling workers."""

import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from augurl.core import Budget, Units
from augurl.families.connectivity import Kernel
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.io import RunSettings
from augurl.problem import Problem
from augurl.rl.run_training import _Watchdog, train_run
from unit.training_child import report_ray_starts, run_training_child


def _launch(stage, directory):
    driver = os.getpid()
    claim = directory / f"{stage}.claimed"

    def wait_in_one_worker():
        if os.getpid() != driver:
            try:
                claim.touch(exist_ok=False)
            except FileExistsError:
                return
            threading.Event().wait()

    def build_problem():
        if stage == "start":
            wait_in_one_worker()
        scores = 0
        reference = ReferenceEvaluator(Kernel(5, 0.5))

        def evaluate(state):
            nonlocal scores
            scores += 1
            if stage == "iteration" and scores == 2:
                wait_in_one_worker()
            return reference.evaluate(state)

        evaluator = SimpleNamespace(
            name=reference.name,
            provides=reference.provides,
            prepare=reference.prepare,
            evaluate=evaluate,
            close=reference.close,
        )
        landscape = connectivity_landscape([[1, 0, 0], [0, 0, 1]], [[1, 20, 20], [20, 20, 1]], 1)
        return Problem(
            landscape, Units(landscape.shape), {"restore": Restore({1, 2, 4}, 1)}, Budget({"selections": 1}), evaluator
        )

    settings = RunSettings(
        run_folder=directory / "run",
        num_env_runners=2,
        train_batch_size=8,
        minibatch_size=4,
        num_epochs=1,
        hidden=8,
        scoring="end_only",
        iterations=1 if stage == "death" else 2,
        hours=1,
        **{"start": {"start_timeout_s": 45}, "iteration": {"sample_timeout_s": 5}}.get(stage, {}),
    )
    times = {}

    class TimedWatchdog(_Watchdog):
        def arm(self, seconds, current):
            if current == stage:
                times["armed"] = time.monotonic()
            super().arm(seconds, current)

        def _fire(self, current):
            if current == stage:
                times["fired"] = time.monotonic()
            super()._fire(current)

    with report_ray_starts(), patch("augurl.rl.run_training._Watchdog", TimedWatchdog):
        try:
            train_run(settings, lambda *_: (build_problem, None))
        except Exception as error:
            times["returned"] = time.monotonic()
            result = {"type": type(error).__name__, "message": str(error)}
        else:
            result = {"type": None, "message": ""}
    print(json.dumps({**result, **times}), flush=True)


def _child_result(tmp_path, stage, **variables):
    env = dict(
        os.environ,
        RAY_USAGE_STATS_ENABLED="0",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        **variables,
    )
    stdout = run_training_child([sys.executable, str(Path(__file__).resolve()), stage, str(tmp_path)], env=env)
    return json.loads(stdout.splitlines()[-1])


@contextmanager
def _stuck_launch(tmp_path, stage):
    result = _child_result(tmp_path, stage)
    summary = json.loads((tmp_path / "run" / "summary.json").read_bytes())
    runtime = Path(summary["ray_runtime_directory"]).resolve()
    parent = Path("/tmp" if sys.platform.startswith("linux") else tempfile.gettempdir()).resolve()
    assert runtime.parent == parent
    assert re.fullmatch(r"ar-[a-z0-9_]{8}", runtime.name)
    try:
        assert result["type"] == "TimeoutError", result
        assert (tmp_path / f"{stage}.claimed").is_file(), result
        assert summary["status"] == "failed"
        assert summary["stop_reason"] == "TimeoutError"
        assert 0 <= result["returned"] - result["fired"] < 15, result
        yield result, summary["launches"][-1]
    finally:
        shutil.rmtree(runtime, ignore_errors=True)
        assert not runtime.exists()


def test_a_stuck_worker_in_an_iteration_ends_the_launch(tmp_path):
    with _stuck_launch(tmp_path, "iteration") as (result, launch):
        assert result["message"].startswith("sample_timeout_s: iteration 1 did not finish within 5 seconds.")
        assert 4.9 <= result["fired"] - result["armed"] < 10, result
        assert launch["lost_iteration"] == 1


def test_a_stuck_worker_at_the_start_ends_the_launch(tmp_path):
    with _stuck_launch(tmp_path, "start") as (result, launch):
        assert result["message"].startswith(
            "start_timeout_s: Ray and the sampling workers were not ready after 45 seconds."
        )
        assert 44.9 <= result["fired"] - result["armed"] < 50, result
        assert launch["ray_logs"] == "ray/1/ray-logs"
        assert any((tmp_path / "run" / launch["ray_logs"]).iterdir())


_DIE_ONCE = """
import os
import sys

if sys.argv[0].endswith("default_worker.py"):
    try:
        os.close(os.open({claim!r}, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        pass
    else:
        os._exit(1)
"""


def test_a_worker_that_dies_at_its_start_does_not_hold_the_launch(tmp_path):
    claim = tmp_path / "death.claimed"
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(_DIE_ONCE.format(claim=str(claim)), encoding="utf-8")
    path = os.pathsep.join(filter(None, [str(startup), os.environ.get("PYTHONPATH")]))
    result = _child_result(tmp_path, "death", PYTHONPATH=path, RAY_worker_register_timeout_seconds="20")
    assert claim.is_file(), result
    assert result["type"] is None, result
    assert json.loads((tmp_path / "run" / "summary.json").read_bytes())["iterations"] == 1


def _keep_the_lock(directory):
    """Wait past the start limit in a call that keeps the interpreter lock, as a library can."""
    from augurl.rl import run_training

    @contextmanager
    def session(config, directory, *, on_runtime_error):
        if os.name == "nt":
            ctypes.PyDLL("kernel32").Sleep(6_000)
        else:
            ctypes.PyDLL(None).sleep(30)
        print("the call returned", flush=True)
        while True:
            time.sleep(0.01)
        yield

    run_training._CLEANUP_SECONDS = 2.0
    run_training._LAST_RESORT_SECONDS = 0.2
    run_training.training_session = session
    settings = RunSettings(run_folder=directory / "run", iterations=1, hours=1, start_timeout_s=1)
    try:
        train_run(settings, lambda *_: (lambda: None, None), build_config=lambda *args, **options: MagicMock())
    except TimeoutError:
        print("the limit ended the launch", flush=True)


def test_a_library_that_keeps_the_interpreter_lock_does_not_mute_the_last_resort(tmp_path):
    child = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "lock", str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "Timeout (" in child.stderr, child.stderr
    timeout = child.stderr[child.stderr.index("Timeout (") :]
    assert timeout.startswith("Timeout (0:00:03.2"), child.stderr
    assert "in session" in timeout
    if os.name == "nt":
        # Windows prints the stacks and waits on: the limit lands when the call returns.
        assert child.stdout.splitlines() == ["the call returned", "the limit ended the launch"]
        assert child.returncode == 0
    else:
        assert child.stdout == ""
        assert child.returncode == 1


if __name__ == "__main__":
    if sys.argv[1] == "lock":
        _keep_the_lock(Path(sys.argv[2]))
    else:
        _launch(sys.argv[1], Path(sys.argv[2]))
