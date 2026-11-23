import json
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from training_child import report_ray_starts, run_training_child

from augurl.io.synthetic import write_synthetic_case
from augurl.rl.case_settings import CaseTrainingSettings
from augurl.rl.case_training import run_iterations, train_case
from augurl.rl.train import ppo_session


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
    algo = Mock()
    summary = {
        "iterations": 0,
        "launches": [{"launch": 1, "elapsed_hours": 0, "status": "training", "lost_iteration": None}],
    }
    with (
        patch("augurl.rl.case_training.monotonic", side_effect=clock),
        patch(
            "augurl.rl.case_training.iteration_record",
            return_value={"steps": 8},
        ),
    ):
        assert run_iterations(algo, settings, 0, summary) == reason
    assert algo.train.call_count == started
    assert algo.get_module.return_value.save_to_path.call_count == published
    assert algo.save_to_path.call_count == published
    assert summary["iterations"] == published
    assert len(list((tmp_path / "iterations").iterdir())) == published


def test_linux_ray_socket_root_is_independent_of_long_run_folder(tmp_path):
    long_run = tmp_path / ("long-run-path-" * 8)
    with (
        patch("augurl.rl.train.sys.platform", "linux"),
        patch(
            "augurl.rl.train.tempfile.mkdtemp", side_effect=lambda *, prefix, dir: f"{dir}/{prefix}12345678"
        ) as allocate,
        patch("augurl.rl.train.shutil.rmtree") as cleanup,
        patch("augurl.rl.train.ray") as ray,
        patch("augurl.rl.train.PPO"),
        patch("augurl.rl.train.ppo_storage") as storage,
    ):
        ray.is_initialized.return_value = False
        with ppo_session(SimpleNamespace(num_env_runners=0), long_run):
            selected = ray.init.call_args.kwargs["_temp_dir"]
            assert selected == "/tmp/ar-12345678"
            assert len(selected.encode()) <= 60
        storage.assert_called_once_with(long_run.resolve())
        cleanup.assert_called_once()
        assert cleanup.call_args.args == (selected,)
    allocate.assert_called_once_with(prefix="ar-", dir="/tmp")


def test_failed_training_names_retained_ray_logs(tmp_path):
    case = tmp_path / "case"
    write_synthetic_case(case, size=5, seed=42)
    settings = CaseTrainingSettings(
        case_folder=case, run_folder=tmp_path / "run", budget=2, distance=6, iterations=2, hours=1
    )
    runtime = tmp_path / "ar-12345678"
    runtime.mkdir()

    def start_ray(**kwargs):
        (Path(kwargs["_temp_dir"]) / "worker.log").write_text("diagnostic")

    with (
        patch("augurl.rl.train.tempfile.mkdtemp", return_value=str(runtime)),
        patch("augurl.rl.train.ray") as ray,
        patch("augurl.rl.train.ppo_storage"),
        patch("augurl.rl.train.PPO") as ppo,
    ):
        ray.is_initialized.return_value = False
        ray.init.side_effect = start_ray
        ppo.return_value.train.side_effect = RuntimeError("worker failed")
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

    def inspect_restored_weights(algo, settings, started, summary):
        if summary["iterations"]:
            checkpoint = settings.run_folder / summary["checkpoint"]
            saved = RLModule.from_checkpoint(checkpoint.as_posix()).state_dict()
            restored = algo.get_module().state_dict()
            assert saved and saved.keys() == restored.keys()
            for key, tensor in saved.items():
                assert torch.equal(tensor, restored[key]), key
            restored_iterations.append(summary["iterations"])
        return run_iterations(algo, settings, started, summary)

    with (
        report_ray_starts(),
        patch("augurl.rl.selftest.TemporaryDirectory", inspected_folder),
        patch("augurl.rl.case_training.prepare_case", count_gain_scores),
        patch("augurl.rl.case_training.run_iterations", inspect_restored_weights),
    ):
        run_self_test(use_graphab=False)
    assert restored_iterations == [1]
    assert singleton_scores == [4, 0]
