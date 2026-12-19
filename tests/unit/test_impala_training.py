"""Compare saved policies with the learner across two IMPALA launches."""

import json
import pickle
import sys
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml
from ray.rllib.algorithms.impala.torch.impala_torch_learner import IMPALATorchLearner
from training_child import report_ray_starts, run_training_child

from augurl.io.synthetic import write_synthetic_case
from augurl.rl import run_training
from augurl.rl.train import _uses_successor_bootstrap, build_training_config

PACKAGE_LEARNER = build_training_config(dict, algorithm="impala").learner_class


class CustomLearner(PACKAGE_LEARNER):
    pass


@pytest.mark.parametrize(
    "algorithm, configured, actual, marked",
    [
        ("impala", PACKAGE_LEARNER, PACKAGE_LEARNER, True),
        ("impala", PACKAGE_LEARNER, CustomLearner, False),
        ("impala", PACKAGE_LEARNER, IMPALATorchLearner, False),
        ("impala", CustomLearner, None, False),
        ("impala", IMPALATorchLearner, None, False),
        ("impala", object, None, False),
        ("impala", None, None, False),
        ("ppo", PACKAGE_LEARNER, None, False),
    ],
)
def test_iteration_identifies_only_the_selected_learner(tmp_path, monkeypatch, algorithm, configured, actual, marked):
    config = SimpleNamespace()
    if configured is not None:
        config.learner_class = configured
    algo = SimpleNamespace(config=config, train=Mock(return_value={}))
    # Omit the group entirely when even a lookup would be wrong.
    if actual is not None:
        learner = object.__new__(actual)
        algo.learner_group = SimpleNamespace(foreach_learner=lambda fn: [SimpleNamespace(get=lambda: fn(learner))])
    monkeypatch.setattr(run_training, "iteration_record", Mock(return_value={"undelivered_episodes_iteration": 0}))
    monkeypatch.setattr(run_training, "save_checkpoints", Mock(return_value={"checkpoint": "policy"}))
    (tmp_path / "iterations").mkdir()
    settings = SimpleNamespace(run_folder=tmp_path, hours=1, iterations=1, algorithm=algorithm)
    summary = {"iterations": 0, "launches": [{"launch": 1}]}
    run_training.run_iterations(algo, settings, monotonic(), summary)
    row = json.loads((tmp_path / "iterations/0001.json").read_bytes())
    if marked:
        assert row["impala_bootstrap"] == "successor"
    else:
        assert "impala_bootstrap" not in row
    assert "impala_bootstrap" not in summary


def test_selected_learner_read_failure_propagates():
    algo = Mock()
    algo.config.learner_class = PACKAGE_LEARNER
    algo.learner_group.foreach_learner.return_value = [SimpleNamespace(get=lambda: RuntimeError("learner failed"))]
    with pytest.raises(RuntimeError, match="learner failed"):
        _uses_successor_bootstrap(algo, "impala")


def test_impala_saves_learner_policy_across_continuation(tmp_path):
    write_synthetic_case(tmp_path / "case", size=5, seed=42)
    settings = dict(
        case_folder="case",
        run_folder="run",
        algorithm="impala",
        budget=2,
        distance=6,
        hours=0.2,
        num_env_runners=0,
        train_batch_size=100,
        minibatch_size=50,
        num_epochs=1,
        hidden=8,
    )
    first = tmp_path / "train.yaml"
    second = tmp_path / "continue.yaml"
    for path, iterations in [(first, 2), (second, 3)]:
        path.write_text(yaml.safe_dump(dict(settings, iterations=iterations)), encoding="utf-8")
    run_training_child([sys.executable, str(Path(__file__).resolve()), str(first), str(second)])

    folder = tmp_path / "run"
    summary = json.loads((folder / "summary.json").read_bytes())
    assert summary["status"] == "finished"
    assert summary["iterations"] == 3
    saved_policies = []
    for iteration in (1, 2, 3):
        record = json.loads((folder / "iterations" / f"{iteration:04d}.json").read_bytes())
        assert record["impala_bootstrap"] == "successor"
        state = folder / "s" / f"{record['launch']}-{iteration}"
        learner = pickle.loads((state / "learner_group/learner/rl_module/default_policy/module_state.pkl").read_bytes())
        policy_bytes = (folder / record["checkpoint"] / "module_state.pkl").read_bytes()
        policy = pickle.loads(policy_bytes)
        assert policy.keys() == learner.keys()
        for name in learner:
            np.testing.assert_array_equal(policy[name], learner[name], err_msg=name, strict=True)
        saved_policies.append(policy_bytes)
    assert saved_policies[0] != saved_policies[1]
    assert saved_policies[1] != saved_policies[2]
    result = json.loads((folder / "results.json").read_bytes())
    assert result["checkpoint"] == "checkpoints/iteration_0003"


if __name__ == "__main__":
    from augurl.rl.case_judging import judge_case
    from augurl.rl.case_training import train_from_yaml

    with report_ray_starts():
        initial, _ = train_from_yaml(Path(sys.argv[1]))
        records = [initial.run_folder / "iterations" / f"{i:04d}.json" for i in (1, 2)]
        before = [path.read_bytes() for path in records]
        settings, _ = train_from_yaml(Path(sys.argv[2]), continue_run=True)
        assert [path.read_bytes() for path in records] == before
        judge_case(settings.run_folder, draws=1, random_plans=1, use_graphab=False)
