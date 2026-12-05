"""Compare saved policies with the learner across two IMPALA launches."""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import yaml
from training_child import report_ray_starts, run_training_child

from augurl.io.synthetic import write_synthetic_case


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
        train_from_yaml(Path(sys.argv[1]))
        settings, _ = train_from_yaml(Path(sys.argv[2]), continue_run=True)
        judge_case(settings.run_folder, draws=1, random_plans=1, use_graphab=False)
