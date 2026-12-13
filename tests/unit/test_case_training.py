import json
import logging
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from learner_algorithm import algorithm_with_learner
from training_child import report_ray_starts, run_training_child

from augurl.io.runlog import write_json
from augurl.io.synthetic import write_synthetic_case
from augurl.rl.case_resume import save_checkpoints
from augurl.rl.case_settings import CaseTrainingSettings
from augurl.rl.case_training import train_case
from augurl.rl.run_training import run_iterations
from augurl.rl.train import ray_runtime_directory, training_session


@pytest.mark.parametrize(
    ("clock", "started", "published", "reason"),
    [
        ([90], 0, 0, "deadline_admission_reserve"),
        ([0, 40, 40], 1, 1, "deadline_admission_reserve"),
        ([0, 10, 10, 101], 2, 1, "iteration_finished_after_deadline"),
    ],
)
def test_time_rule_keeps_only_eligible_iterations(tmp_path, clock, started, published, reason):
    (tmp_path / "iterations").mkdir()
    settings = SimpleNamespace(run_folder=tmp_path, hours=100 / 3600, iterations=3)
    module = Mock()
    algo = algorithm_with_learner(module)
    summary = {
        "iterations": 0,
        "launches": [{"launch": 1, "elapsed_hours": 0, "status": "training", "lost_iteration": None}],
    }
    with (
        patch("augurl.rl.run_training.monotonic", side_effect=clock),
        patch(
            "augurl.rl.run_training.iteration_record",
            return_value={"steps": 8, "undelivered_episodes_iteration": 0},
        ),
    ):
        assert run_iterations(algo, settings, 0, summary) == reason
    assert algo.train.call_count == started
    assert module.save_to_path.call_count == published
    assert algo.save_to_path.call_count == published
    assert summary["iterations"] == published
    assert len(list((tmp_path / "iterations").iterdir())) == published


@pytest.mark.parametrize(
    ("algorithm", "lost", "warnings"),
    [
        ("ppo", 3, ["iteration 1: replies with 3 of 10 finished episodes did not arrive"]),
        ("ppo", 0, []),
        ("impala", 3, []),
    ],
)
def test_undelivered_episodes_warn_with_ppo(tmp_path, caplog, algorithm, lost, warnings):
    (tmp_path / "iterations").mkdir()
    settings = SimpleNamespace(run_folder=tmp_path, hours=1, iterations=1, algorithm=algorithm)
    summary = {"iterations": 0, "launches": [{"launch": 1}]}
    row = {"returned_episodes": 6, "dropped_episodes_iteration": 1, "undelivered_episodes_iteration": lost}
    with (
        patch("augurl.rl.run_training.monotonic", return_value=0),
        patch("augurl.rl.run_training.iteration_record", return_value=row),
        caplog.at_level(logging.WARNING, logger="augurl"),
    ):
        assert run_iterations(algorithm_with_learner(Mock()), settings, 0, summary) == "iteration_limit"
    assert [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING] == warnings
    assert summary["launches"][0]["elapsed_hours"] == 0
    assert json.loads((tmp_path / "iterations" / "0001.json").read_text(encoding="utf-8")) == {
        **row,
        "launch": 1,
        "limit_seconds": None,
        "checkpoint": "checkpoints/iteration_0001",
        "scores_empty_plan": 0,
    }


@pytest.mark.parametrize("limit_seconds", [30, 75])
def test_periodic_policy_scoring_time_counts_towards_admission(tmp_path, monkeypatch, limit_seconds):
    folder = tmp_path
    (folder / "iterations").mkdir()
    settings = SimpleNamespace(run_folder=folder, hours=limit_seconds / 3600, iterations=3, best_policy_every=2)
    summary = {"iterations": 0, "launches": [{"launch": 1}]}
    now = 0

    def write_record(path, data):
        nonlocal now
        if path.name == "summary.json" and data.get("in_progress_iteration") is not None:
            now += 2
        write_json(path, data)

    def train():
        nonlocal now
        now += 4

    def save_policy(path):
        nonlocal now
        (Path(path) / "saved").touch()
        now += 2

    def score_preferred(path):
        nonlocal now
        assert path == folder / "checkpoints/iteration_0002"
        assert (path / "saved").is_file()
        assert not (folder / "iterations/0002.json").exists()
        pending = json.loads((folder / "summary.json").read_bytes())
        assert pending["iterations"] == 1
        assert "best" not in pending
        now += 30
        return {"polygons": [2, 1], "objective": 0.75, "PC": 0.75}, False

    monkeypatch.setattr("augurl.rl.run_training.monotonic", lambda: now)
    monkeypatch.setattr("augurl.rl.run_training.write_json", write_record)
    monkeypatch.setattr(
        "augurl.rl.run_training.iteration_record",
        lambda result, iteration, seconds: {"seconds": seconds, "undelivered_episodes_iteration": 0},
    )
    module = Mock()
    module.save_to_path.side_effect = save_policy
    algo = algorithm_with_learner(module)
    algo.train.side_effect = train

    assert (
        run_iterations(algo, settings, 0, summary, lambda settings: nullcontext(score_preferred))
        == "deadline_admission_reserve"
    )
    assert algo.train.call_count == 2
    assert summary["iterations"] == 2
    first = json.loads((folder / "iterations/0001.json").read_bytes())
    second = json.loads((folder / "iterations/0002.json").read_bytes())
    assert "preferred_plan" not in first
    assert first["seconds"] == 4
    assert second["seconds"] == 34
    assert second["scores_empty_plan"] == 0
    assert second["preferred_plan"] == {"polygons": [2, 1], "objective": 0.75, "PC": 0.75}
    assert summary["longest_iteration_seconds"] == 34
    assert summary["best"] == {"iteration": 2, "objective": 0.75, "checkpoint": second["checkpoint"]}


def test_save_checkpoints_publishes_the_learner_module(tmp_path):
    module = Mock()
    module.save_to_path.side_effect = lambda path: (Path(path) / "policy").write_bytes(b"learner")
    paths = save_checkpoints(algorithm_with_learner(module), tmp_path, launch=1, iteration=1)
    module.save_to_path.assert_called_once()
    assert (tmp_path / paths["checkpoint"] / "policy").read_bytes() == b"learner"


@pytest.mark.parametrize("length", [109, 108])
def test_windows_ray_temporary_folder_length(tmp_path, length):
    parent = "a" * length
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    with (
        patch("augurl.rl.train.sys.platform", "win32"),
        patch("augurl.rl.train.tempfile.gettempdir", return_value=parent),
        patch("augurl.rl.train.tempfile.mkdtemp", return_value=str(runtime)) as allocate,
    ):
        if length == 109:
            with pytest.raises(RuntimeError) as error, ray_runtime_directory():
                pass
            assert (
                str(error.value)
                == f"temporary folder too long for Ray on Windows (109 characters, at most 108): {parent}"
            )
            allocate.assert_not_called()
        else:
            with ray_runtime_directory() as directory:
                assert directory == str(runtime)
            allocate.assert_called_once_with(prefix="ar-", dir=parent)


def test_linux_ray_socket_root_is_independent_of_long_run_folder(tmp_path):
    long_run = tmp_path / ("long-run-path-" * 8)
    with (
        patch("augurl.rl.train.sys.platform", "linux"),
        patch(
            "augurl.rl.train.tempfile.mkdtemp", side_effect=lambda *, prefix, dir: f"{dir}/{prefix}12345678"
        ) as allocate,
        patch("augurl.rl.train.shutil.rmtree") as cleanup,
        patch("augurl.rl.train.ray") as ray,
        patch("augurl.rl.train.check_local_node"),
        patch("augurl.rl.train.training_storage") as storage,
    ):
        ray.is_initialized.return_value = False
        with training_session(SimpleNamespace(num_env_runners=0, algo_class=Mock()), long_run):
            selected = ray.init.call_args.kwargs["_temp_dir"]
            assert selected == "/tmp/ar-12345678"
            assert len(selected.encode()) <= 60
        storage.assert_called_once_with(long_run.resolve())
        cleanup.assert_called_once()
        assert cleanup.call_args.args == (selected,)
    allocate.assert_called_once_with(prefix="ar-", dir="/tmp")


def test_failed_training_names_retained_ray_logs(tmp_path, tmp_path_factory):
    case = tmp_path / "case"
    write_synthetic_case(case, size=5, seed=42)
    settings = CaseTrainingSettings(
        case_folder=case, run_folder=tmp_path / "run", budget=2, distance=6, iterations=2, hours=1
    )
    parent = tmp_path_factory.mktemp("t")
    runtime = parent / "ar-12345678"
    runtime.mkdir()

    def start_ray(**kwargs):
        (Path(kwargs["_temp_dir"]) / "worker.log").write_text("diagnostic")

    def failing_session(config, directory, **kwargs):
        config.algo_class = Mock()
        config.algo_class.return_value.train.side_effect = RuntimeError("worker failed")
        return training_session(config, directory, **kwargs)

    with (
        patch("augurl.rl.train.tempfile.gettempdir", return_value=str(parent)),
        patch("augurl.rl.train.tempfile.mkdtemp", return_value=str(runtime)),
        patch("augurl.rl.train.ray") as ray,
        patch("augurl.rl.train.check_local_node"),
        patch("augurl.rl.train.training_storage"),
        patch("augurl.rl.run_training.training_session", failing_session),
    ):
        ray.is_initialized.return_value = False
        ray.init.side_effect = start_ray
        with pytest.raises(RuntimeError, match="worker failed"):
            train_case(settings)
    summary = json.loads((settings.run_folder / "summary.json").read_text())
    assert summary["status"] == "failed"
    assert summary["stop_reason"] == "RuntimeError"
    assert Path(summary["ray_runtime_directory"]) == runtime
    assert (runtime / "worker.log").read_text() == "diagnostic"


def test_self_test_without_graphab(tmp_path):
    # Windows closes Ray's last native log handle when its driver exits.
    stdout = run_training_child([sys.executable, str(Path(__file__).resolve()), str(tmp_path)])
    assert "Python " in stdout
    assert "Libraries " in stdout
    assert "Java " in stdout
    assert "Graphab JAR " in stdout
    assert stdout.strip().splitlines()[-1] == "Self-test passed."
    assert list(tmp_path.iterdir()) == []


def check_run(root):
    folder = root / "run"
    config = root / "train.yaml"
    assert (folder / "submitted.yaml").read_bytes() == config.read_bytes()
    effective = json.loads((folder / "settings.json").read_text())
    assert effective["reward_scale"] == "initial_objective"
    assert effective["num_env_runners"] == 0
    versions = json.loads((folder / "versions.json").read_text())
    assert versions["python"]
    assert versions["libraries"]["ray"]
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["iterations"] == 2
    assert summary["status"] == "finished"
    assert summary["stop_reason"] == "iteration_limit"
    assert summary["checkpoint"] == "checkpoints/iteration_0002"
    assert summary["last_record"] == "iterations/0002.json"
    assert [launch["launch"] for launch in summary["launches"]] == [1, 2]
    for launch in summary["launches"]:
        assert launch["limit_hours"] == 0.2
        assert launch["elapsed_hours"] > 0
        assert launch["lost_iteration"] is None
    episodes = 0
    for number in (1, 2):
        checkpoint = folder / "checkpoints" / f"iteration_{number:04d}"
        assert (checkpoint / "class_and_ctor_args.pkl").is_file()
        assert (checkpoint / "module_state.pkl").is_file()
        row = json.loads((folder / "iterations" / f"{number:04d}.json").read_text())
        assert row["iteration"] == number
        assert row["launch"] == number
        assert row["seconds"] > 0
        assert row["steps_sampled_iteration"] == row["rllib_steps_sampled"] == 8
        assert row["returned_episodes"] == 4
        # RLlib counts learner visits across minibatches independently of sampling.
        assert row["rllib_steps_trained"] > 0
        assert row["rllib_worker_answers_dropped_lifetime"] == 0
        assert row["dropped_episodes_iteration"] == row["dropped_episodes"] == 0
        assert row["undelivered_episodes_iteration"] == 0
        assert row["episode_return_min"] <= row["episode_return_mean"] <= row["episode_return_max"]
        episodes += row["returned_episodes"]
        assert row["episodes"] == episodes

    judged = json.loads((folder / "results.json").read_text())
    assert judged["graphab"]["status"] == "disabled"
    assert [row["method"] for row in judged["plans"]] == [
        "preferred_policy",
        "sampled_policy",
        "sampled_policy",
        "random",
    ]
    for row in judged["plans"]:
        assert len(set(row["polygons"])) == 2
        assert set(row["scores"]) == {"python_training"}


if __name__ == "__main__":
    import torch
    from ray.rllib.core.rl_module.rl_module import RLModule

    from augurl.problem import Problem
    from augurl.rl.case_features import prepare_case
    from augurl.rl.selftest import run_self_test

    @contextmanager
    def inspected_folder(*, prefix):
        # Inspect the real files at the last instant before normal cleanup.
        with TemporaryDirectory(prefix=prefix, dir=sys.argv[1]) as folder:
            yield folder
            check_run(Path(folder))

    singleton_scores = []
    restored_iterations = []

    def count_gain_scores(*args, **kwargs):
        with patch.object(Problem, "score", autospec=True, side_effect=Problem.score) as score:
            prepared = prepare_case(*args, **kwargs)
        singleton_scores.append(sum(len(call.args[1].choices) == 1 for call in score.call_args_list))
        return prepared

    def inspect_restored_weights(algo, settings, started, summary, policy_scorer, **options):
        if summary["iterations"]:
            checkpoint = settings.run_folder / summary["checkpoint"]
            saved = RLModule.from_checkpoint(checkpoint.as_posix()).state_dict()
            restored = algo.get_module().state_dict()
            assert saved and saved.keys() == restored.keys()
            for key, tensor in saved.items():
                assert torch.equal(tensor, restored[key]), key
            restored_iterations.append(summary["iterations"])
        return run_iterations(algo, settings, started, summary, policy_scorer, **options)

    with (
        report_ray_starts(),
        patch("augurl.rl.selftest.TemporaryDirectory", inspected_folder),
        patch("augurl.rl.case_training.prepare_case", count_gain_scores),
        patch("augurl.rl.run_training.run_iterations", inspect_restored_weights),
    ):
        run_self_test(use_graphab=False)
    assert restored_iterations == [1]
    assert singleton_scores == [4, 0]
