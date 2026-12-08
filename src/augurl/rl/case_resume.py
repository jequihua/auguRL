"""Ownership and publication of the files used to continue a case run."""

import json
import os
import tempfile
from contextlib import contextmanager
from itertools import count
from pathlib import Path

from augurl import __version__
from augurl.io import config
from augurl.io.runlog import write_json

_LAUNCH_SETTINGS = {
    "iterations",
    "hours",
    "num_env_runners",
    "sample_timeout_s",
    "start_timeout_s",
    "log_level",
    "best_policy_every",
}
_MACHINE_SETTINGS = {"graphab_jar", "java"}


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
    saved = json.loads((folder / "settings.json").read_bytes())
    original = type(settings).model_validate(saved, strict=False)
    current = settings.model_dump(mode="json")
    for key, value in original.model_dump(mode="json", exclude=_LAUNCH_SETTINGS | _MACHINE_SETTINGS).items():
        if json.dumps(value, sort_keys=True) != json.dumps(current[key], sort_keys=True):
            raise ValueError(f"cannot change {key} when continuing a run")
    summary = json.loads((folder / "summary.json").read_bytes())
    spacing = summary.get("launch_seed_spacing", 17)
    if settings.num_env_runners > spacing - 1:
        raise ValueError(
            f"this run folder has room for {spacing - 1} sampling workers a launch: "
            f"set num_env_runners to at most {spacing - 1}, or start a new run folder for more"
        )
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
        "settings": settings.model_dump(mode="json", include=_LAUNCH_SETTINGS | _MACHINE_SETTINGS, exclude_none=True),
        "processors": config.available_processors(),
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


def save_checkpoints(algo, folder, launch, iteration):
    """Save both Ray checkpoints before publishing the iteration that uses them."""
    from ray.rllib.core import DEFAULT_MODULE_ID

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
        policy = next(iter(algo.learner_group.foreach_learner(lambda learner: learner.module[DEFAULT_MODULE_ID]))).get()
        policy.save_to_path(module.as_posix())
        module.rename(checkpoint)
    return {"checkpoint": checkpoint.relative_to(folder).as_posix(), "state_checkpoint": state}
