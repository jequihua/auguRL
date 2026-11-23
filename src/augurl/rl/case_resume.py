"""Ownership and publication of the files used to continue a case run."""

import json
import os
import tempfile
from contextlib import contextmanager
from itertools import count
from pathlib import Path

from augurl import __version__
from augurl.io.runlog import write_json

from .case_settings import CaseTrainingSettings

_LAUNCH_SETTINGS = {"iterations", "hours", "num_env_runners", "sample_timeout_s", "log_level"}


@contextmanager
def run_writer(folder, continuing):
    """Keep one writer, including after a process dies with an iteration pending."""
    lock = folder / ".training.lock"
    if not continuing:
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise FileExistsError(f"run_folder must be new or empty: {folder}")
    elif not lock.is_file():
        raise ValueError("run_folder has no resumable training state")
    # Exclusive creation claims a new empty directory. Keep the same inode on
    # subsequent launches. The OS releases the byte/file lock on close or death.
    with lock.open("r+b" if continuing else "x+b") as stream:
        if not continuing:
            stream.write(b"1")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"cannot acquire the run_folder training lock: {error}") from error
        yield


def read_resume(settings):
    """Validate the saved settings and look up only the committed iteration."""
    folder = settings.run_folder
    original = CaseTrainingSettings.model_validate(json.loads((folder / "settings.json").read_bytes()))
    for key, value in original.model_dump(exclude=_LAUNCH_SETTINGS).items():
        current = getattr(settings, key)
        if key == "producer_options":
            # JSON distinguishes booleans from numbers and ignores map order.
            current = json.dumps(current, sort_keys=True)
            value = json.dumps(value, sort_keys=True)
        if current != value:
            raise ValueError(f"cannot change {key} when continuing a run")
    summary = json.loads((folder / "summary.json").read_bytes())
    if not (folder / "first_gains.json").is_file():
        raise ValueError("cannot continue before the first gains have been saved")
    iteration = summary["iterations"]
    if iteration == 0:
        return summary, None, None
    record = json.loads((folder / "iterations" / f"{iteration:04d}.json").read_bytes())
    state = f"s/{record['launch']}-{iteration}"
    if record["iteration"] != iteration or summary.get("state_checkpoint") != state:
        raise ValueError("saved iteration and training state do not match the summary")
    state_path = folder / state
    if not state_path.is_dir() or not state_path.resolve().is_relative_to(folder):
        raise ValueError("saved training state is missing or outside the run folder")
    return summary, record, state_path


def start_launch(settings, summary, submitted):
    """Publish the launch settings and preserve the previous launch's outcome."""
    folder = settings.run_folder
    launches = summary["launches"]
    if launches and launches[-1]["status"] == "training":
        launches[-1].update(
            status="interrupted", lost_iteration=summary["in_progress_iteration"], elapsed_hours_complete=False
        )
    if "ray_runtime_directory" in summary:
        # Older failed runs recorded the retained folder only at the top level.
        launches[-1]["ray_runtime_directory"] = summary.pop("ray_runtime_directory")
    number = len(launches) + 1
    launch = {
        "launch": number,
        "augurl_version": __version__,
        "settings": settings.model_dump(include=_LAUNCH_SETTINGS),
        "limit_hours": settings.hours,
        "elapsed_hours": 0.0,
        "elapsed_hours_complete": False,
        "status": "training",
        "lost_iteration": None,
    }
    if submitted is not None:
        if number == 1:
            archive = (folder / "submitted.yaml").open("xb")
        else:
            # A killed writer can leave an unpublished copy for this same number.
            archive = None
            for attempt in count(1):
                try:
                    archive = (folder / f"submitted-{number}-{attempt}.yaml").open("xb")
                    break
                except FileExistsError:
                    continue
            assert archive is not None  # The unbounded counter exits only after opening the file.
        with archive as stream:
            stream.write(submitted)
        launch["submitted_yaml"] = Path(archive.name).name
    launches.append(launch)
    summary.update(status="training", stop_reason=None, in_progress_iteration=None)
    summary.pop("failure_statistics", None)
    write_json(folder / "summary.json", summary)
    return launch


def save_iteration(algo, folder, launch, iteration, row):
    """Finish both Ray saves before publishing the record; the summary commits all three."""
    state = f"s/{launch}-{iteration}"
    state_path = folder / state
    state_path.mkdir(parents=True)
    algo.save_to_path(state_path.as_posix())

    checkpoint = folder / "checkpoints" / f"iteration_{iteration:04d}"
    if checkpoint.exists():
        # An interrupted writer finished the module save but never committed
        # the iteration. Preserve its files and give this attempt a new name.
        checkpoint = checkpoint.with_name(f"{checkpoint.name}_launch_{launch}")
    checkpoint.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as stage:
        module = Path(stage) / "p"
        module.mkdir()
        algo.get_module().save_to_path(module.as_posix())
        module.rename(checkpoint)
    record = f"iterations/{iteration:04d}.json"
    policy_path = checkpoint.relative_to(folder).as_posix()
    row["checkpoint"] = policy_path
    write_json(folder / record, row)
    return {"checkpoint": policy_path, "state_checkpoint": state, "last_record": record}
