"""A refused launch preserves the durable state of the original run."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from augurl import __version__
from augurl.__main__ import main
from augurl.io.synthetic import write_synthetic_case
from augurl.rl import case_training
from augurl.rl.case_judging import _published_checkpoint
from augurl.rl.case_settings import CaseTrainingSettings


@pytest.fixture
def completed(tmp_path, monkeypatch):
    folder = tmp_path / "run"
    settings = CaseTrainingSettings(
        case_folder=tmp_path / "case", run_folder=folder, budget=2, distance=6, iterations=1, hours=1, seed=2**32 - 1
    )
    algorithm = MagicMock()

    def save(path, **kwargs):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "saved").write_text("complete")
        return str(path)

    def prepare(settings, *, reuse_gains):
        gains = settings.run_folder / "first_gains.json"
        if reuse_gains:
            assert gains.read_bytes() == b"{}"
        else:
            gains.write_bytes(b"{}")
        return lambda: None, None

    algorithm.save_to_path.side_effect = save
    algorithm.get_module.return_value.save_to_path.side_effect = save
    session = MagicMock()
    session.return_value.__enter__.return_value = algorithm
    monkeypatch.setattr(case_training, "ppo_session", session)
    monkeypatch.setattr(case_training, "prepare_case", prepare)
    monkeypatch.setattr(case_training, "library_versions", lambda: {})
    monkeypatch.setattr(
        case_training,
        "iteration_record",
        lambda result, iteration, seconds: {
            "iteration": iteration,
            "seconds": seconds,
            "episodes": 4 * iteration,
            "dropped_episodes": 0,
            "rllib_worker_answers_dropped_lifetime": 0,
        },
    )
    summary = case_training.train_case(settings)
    return settings, summary, algorithm


@pytest.mark.parametrize(
    "resume, changes, exception, field",
    [
        (False, {}, FileExistsError, "run_folder"),
        (True, {"lr": 0.001}, ValueError, "lr"),
    ],
)
def test_refused_launch_leaves_original_run_intact(completed, resume, changes, exception, field):
    settings, _, algorithm = completed
    folder = settings.run_folder
    names = {path.name for path in folder.iterdir()}
    originals = {name: (folder / name).read_bytes() for name in ("summary.json", "settings.json")}
    with pytest.raises(exception, match=field):
        case_training.train_case(settings.model_copy(update=changes), continue_run=resume)
    assert {path.name for path in folder.iterdir()} == names
    for name, content in originals.items():
        assert (folder / name).read_bytes() == content
    assert algorithm.train.call_count == 1


def test_partial_iteration_is_ignored_on_continuation(completed):
    settings, summary, algorithm = completed
    folder = settings.run_folder
    summary["status"] = "training"
    summary["launches"][-1]["status"] = "training"
    summary["in_progress_iteration"] = 2
    (folder / "summary.json").write_text(json.dumps(summary))
    (folder / "s/1-2").mkdir()
    orphan = folder / "checkpoints/iteration_0002"
    orphan.mkdir()
    original = (folder / "iterations/0001.json").read_bytes()

    resumed = case_training.train_case(settings.model_copy(update={"iterations": 2}), continue_run=True)
    algorithm.restore_from_path.assert_called_once_with((folder / summary["state_checkpoint"]).as_posix())
    assert resumed["iterations"] == 2
    assert resumed["launches"][0]["lost_iteration"] == 2
    assert resumed["launches"][0]["status"] == "interrupted"
    assert resumed["launches"][1]["status"] == "finished"
    assert resumed["checkpoint"] != orphan.relative_to(folder).as_posix()
    with pytest.raises(ValueError, match="differs from the policy published"):
        _published_checkpoint(folder, orphan)
    assert _published_checkpoint(folder, None) == folder / resumed["checkpoint"]
    assert (folder / resumed["state_checkpoint"] / "saved").is_file()
    assert (folder / "iterations/0001.json").read_bytes() == original
    assert json.loads((folder / "iterations/0002.json").read_bytes())["launch"] == 2


@pytest.mark.parametrize("source", ["model", "yaml"])
def test_continuation_adds_workers_at_maximum_run_seed(completed, source, tmp_path):
    settings, _, algorithm = completed
    updated = CaseTrainingSettings(**dict(settings.model_dump(), iterations=2, num_env_runners=1))
    if source == "yaml":
        path = tmp_path / "continue.yaml"
        path.write_text(yaml.safe_dump(updated.model_dump(mode="json")), encoding="utf-8")
        updated = path
    summary = case_training.train_case(updated, continue_run=True)
    assert summary["iterations"] == 2
    assert summary["launches"][1]["status"] == "finished"
    assert algorithm.train.call_count == 2
    first, second = [call.args[0] for call in case_training.ppo_session.call_args_list]
    assert (first.seed, first.num_env_runners) == (2**32 - 1, 0)
    assert (second.seed, second.num_env_runners) == (32, 1)


@pytest.mark.parametrize("source", ["cli", "model"])
def test_launch_history_preserves_both_requests(source, tmp_path, monkeypatch):
    folder = tmp_path / "run"
    case = write_synthetic_case(tmp_path / "case", size=5, seed=42)
    fixed = dict(case_folder=str(case), run_folder=str(folder), budget=2, distance=6)
    # Both deadlines expire at admission, before Ray starts.
    requests = [
        dict(iterations=3, hours=0.0001, num_env_runners=0, sample_timeout_s=60, log_level="ERROR"),
        dict(iterations=5, hours=0.0002, num_env_runners=2, sample_timeout_s=90, log_level="INFO"),
    ]
    monkeypatch.setattr("augurl.rl.case_judging.judge_case", lambda *args, **kwargs: None)
    submitted = []
    for number, request in enumerate(requests, 1):
        values = dict(fixed, **request)
        if source == "cli":
            path = tmp_path / "train.yaml"
            content = f"# request {number}\n{yaml.safe_dump(values)}".replace("\n", "\r\n").encode()
            submitted.append(content)
            path.write_bytes(content)
            args = ["train", str(path)]
            assert main(args if number == 1 else args + ["--continue"]) == 0
        else:
            case_training.train_case(CaseTrainingSettings(**values), continue_run=number > 1)
        if number == 1:
            original = (folder / "settings.json").read_bytes()

    launches = json.loads((folder / "summary.json").read_bytes())["launches"]
    assert [launch["augurl_version"] for launch in launches] == [__version__, __version__]
    assert [launch["settings"] for launch in launches] == requests
    assert [launch["limit_hours"] for launch in launches] == [0.0001, 0.0002]
    assert (folder / "settings.json").read_bytes() == original
    if source == "cli":
        paths = [folder / launch["submitted_yaml"] for launch in launches]
        assert paths[0] == folder / "submitted.yaml"
        assert paths[1].parent == folder
        assert [path.read_bytes() for path in paths] == submitted
    else:
        assert all("submitted_yaml" not in launch for launch in launches)
        assert list(folder.glob("*.yaml")) == []


def test_failed_launch_keeps_ray_directory_after_retry(completed, monkeypatch, tmp_path):
    settings, _, _ = completed
    retained = str(tmp_path / "ray-logs")

    def failed_session(config, directory, *, on_runtime_error):
        on_runtime_error(retained)
        raise RuntimeError("worker failed")

    monkeypatch.setattr(case_training, "ppo_session", failed_session)
    with pytest.raises(RuntimeError, match="worker failed"):
        case_training.train_case(settings.model_copy(update={"iterations": 2}), continue_run=True)
    path = settings.run_folder / "summary.json"
    failed = json.loads(path.read_bytes())
    assert failed["ray_runtime_directory"] == retained
    assert failed["launches"][1]["ray_runtime_directory"] == retained

    case_training.train_case(settings, continue_run=True)
    resumed = json.loads(path.read_bytes())
    assert [launch["status"] for launch in resumed["launches"]] == ["finished", "failed", "finished"]
    assert resumed["launches"][1] == failed["launches"][1]
    assert "ray_runtime_directory" not in resumed
    assert "ray_runtime_directory" not in resumed["launches"][-1]


def test_pre_correction_failed_summary_can_be_continued(completed, tmp_path):
    settings, summary, _ = completed
    retained = str(tmp_path / "old-ray-logs")
    old_launch = dict(
        launch=1,
        limit_hours=1,
        elapsed_hours=0.1,
        elapsed_hours_complete=True,
        status="failed",
        stop_reason="RuntimeError",
        lost_iteration=2,
    )
    summary.update(launches=[old_launch], status="failed", stop_reason="RuntimeError", ray_runtime_directory=retained)
    folder = settings.run_folder
    (folder / "summary.json").write_text(json.dumps(summary))
    assert _published_checkpoint(folder, None) == folder / summary["checkpoint"]

    resumed = case_training.train_case(settings.model_copy(update={"iterations": 2}), continue_run=True)
    assert resumed["iterations"] == 2
    assert resumed["launches"][0] == dict(old_launch, ray_runtime_directory=retained)
    assert resumed["launches"][1]["augurl_version"] == __version__
    assert resumed["launches"][1]["settings"]["iterations"] == 2
    assert "ray_runtime_directory" not in resumed
