"""Report the real Ray start and the child process result in the training tests."""

import subprocess
import sys
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

RAY_DIRECTORY = "Ray runtime directory: "
RAY_LOGS = ("gcs_server.out", "gcs_server.err", "raylet.out", "raylet.err")


def report_ray_starts():
    from augurl.rl.train import ray_runtime_directory

    @contextmanager
    def reported_directory(on_error=None):
        with ray_runtime_directory(on_error) as directory:
            # A native exit can bypass exception handlers and Python cleanup.
            print(RAY_DIRECTORY + directory, file=sys.stderr, flush=True)
            yield directory

    return patch("augurl.rl.train.ray_runtime_directory", reported_directory)


def ray_log_tail(directory):
    # Each start gets a fresh directory. Windows may lack the session_latest symlink.
    session = next(directory.glob("session_[0-9]*"), directory / "session_latest")
    logs = session / "logs"
    lines = [f"Ray logs: {logs}"]
    try:
        others = sorted(path.name for path in logs.iterdir() if path.name not in RAY_LOGS and path.is_file())
        lines.append("Other log files: " + (", ".join(others) or "(none)"))
    except OSError as error:
        lines.append(f"Cannot list other log files: {error}")
    for name in RAY_LOGS:
        try:
            with (logs / name).open(encoding="utf-8", errors="replace") as stream:
                tail = "".join(deque(stream, maxlen=40)).rstrip("\n")
            lines.append(f"{name} (end):\n{tail}")
        except FileNotFoundError:
            lines.append(f"{name}: missing")
        except OSError as error:
            lines.append(f"{name}: {error}")
    return "\n".join(lines)


def run_training_child(args, *, cwd=None, env=None, timeout=120):
    with subprocess.Popen(
        args, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace"
    ) as child:
        try:
            stdout, stderr = child.communicate(timeout=timeout)
            if child.returncode == 0:
                return stdout
            status = "Training child"
        except subprocess.TimeoutExpired:
            child.kill()
            stdout, stderr = child.communicate()
            status = f"Training child timed out after {timeout} seconds"

    locations = [line for line in stderr.splitlines() if line.startswith(RAY_DIRECTORY)]
    log_tails = [ray_log_tail(Path(line.removeprefix(RAY_DIRECTORY))) for line in locations]
    raise AssertionError(
        "\n".join(
            [
                *log_tails,
                f"stdout (end):\n{stdout[-700:]}",
                f"stderr (end):\n{stderr[-1800:]}",
                *locations,
                f"{status}, exit code {child.returncode}",
            ]
        )
    )
