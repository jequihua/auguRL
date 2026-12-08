"""Time limits on a real launch with two sampling workers."""

import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from augurl.core import Budget, Units
from augurl.families.connectivity import Kernel
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.io import RunSettings
from augurl.problem import Problem
from augurl.rl.run_training import train_run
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
        iterations=2,
        hours=1,
        **({"start_timeout_s": 30} if stage == "start" else {"sample_timeout_s": 5}),
    )
    started = time.monotonic()
    with report_ray_starts():
        try:
            train_run(settings, lambda *_: (build_problem, None))
        except Exception as error:
            result = {"type": type(error).__name__, "message": str(error)}
        else:
            result = {"type": None, "message": ""}
    print(json.dumps({**result, "seconds": time.monotonic() - started}), flush=True)


@contextmanager
def _stuck_launch(tmp_path, stage):
    env = dict(
        os.environ, RAY_USAGE_STATS_ENABLED="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    stdout = run_training_child([sys.executable, str(Path(__file__).resolve()), stage, str(tmp_path)], env=env)
    result = json.loads(stdout.splitlines()[-1])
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
        yield result, summary["launches"][-1]
    finally:
        shutil.rmtree(runtime, ignore_errors=True)
        assert not runtime.exists()


def test_a_stuck_worker_in_an_iteration_ends_the_launch(tmp_path):
    with _stuck_launch(tmp_path, "iteration") as (result, launch):
        assert result["message"].startswith("sample_timeout_s: iteration 1 did not finish within 5 seconds.")
        assert result["seconds"] < 40
        assert launch["lost_iteration"] == 1


def test_a_stuck_worker_at_the_start_ends_the_launch(tmp_path):
    with _stuck_launch(tmp_path, "start") as (result, launch):
        assert result["message"].startswith(
            "start_timeout_s: Ray and the sampling workers were not ready after 30 seconds."
        )
        assert result["seconds"] < 45
        assert launch["ray_logs"] == "ray/1/ray-logs"
        assert any((tmp_path / "run" / launch["ray_logs"]).iterdir())


if __name__ == "__main__":
    _launch(sys.argv[1], Path(sys.argv[2]))
