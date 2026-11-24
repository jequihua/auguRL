"""Check the evaluation counts recorded by small case trainings."""

import json
import sys
from contextlib import closing
from pathlib import Path

import pytest
from case_test_producer import counting_producer
from training_child import report_ray_starts, run_training_child

from augurl.core import Plan
from augurl.families.connectivity import training_recipe
from augurl.io import load_problem
from augurl.io.synthetic import write_synthetic_case


def counted_training(root, scoring, iterations):
    run_training_child([sys.executable, str(Path(__file__).resolve()), str(root), scoring])
    folder = root / "run"
    summary = json.loads((folder / "summary.json").read_bytes())
    assert summary["status"] == "finished"
    assert summary["iterations"] == iterations
    records = [json.loads((folder / "iterations" / f"{i:04d}.json").read_bytes()) for i in range(1, iterations + 1)]
    gains = json.loads((folder / "first_gains.json").read_bytes())
    assert gains["scores"] == 4  # All four synthetic candidates are legal singleton plans.
    assert summary["scores_first_gains"] == gains["scores"]
    assert summary["scores_best_policy"] == sum("preferred_plan" in row for row in records)
    assert summary["scores_total"] == (
        gains["scores"]
        + summary["scores_best_policy"]
        + summary["scores_empty_plan"]
        + sum(row["scores"] for row in records)
    )
    # Keep the training requests separate from any subsequent judging of the policy.
    training_log = (root / "requests.log").rename(root / "training-requests.log")
    assert len(training_log.read_bytes().splitlines()) == summary["scores_total"]
    return summary, records


def test_every_step_counts_and_best_policy_after_continuation(tmp_path):
    from augurl.rl.case_judging import judge_case

    summary, records = counted_training(tmp_path, "every_step", 2)
    assert [row["launch"] for row in records] == [1, 2]
    assert summary["scores_best_policy"] == 2
    assert summary["scores_empty_plan"] == 6
    recipe = training_recipe(6, 0.01, min_probability=0.001)
    with closing(load_problem(tmp_path / "case", 2, recipe)) as problem:
        for row in records:
            assert row["scores"] == row["steps_sampled_iteration"] == 4
            preferred = row["preferred_plan"]
            assert len(set(preferred["polygons"])) == 2
            plan = Plan(tuple(("restore", unit) for unit in preferred["polygons"]))
            score = problem.score(plan, use_cache=False)
            assert preferred["objective"] == pytest.approx(score.objective, rel=1e-9, abs=0)
            assert preferred["PC"] == pytest.approx(score.indicators.values["PC"], rel=1e-9, abs=0)

    # max returns the first record on a tie.
    best = max(records, key=lambda row: row["preferred_plan"]["objective"])
    assert summary["best"] == {
        "iteration": best["iteration"],
        "checkpoint": best["checkpoint"],
        "objective": best["preferred_plan"]["objective"],
    }
    result = judge_case(tmp_path / "run", "best", draws=0, random_plans=0, use_graphab=False)
    assert result["checkpoint"] == best["checkpoint"]
    assert result["plans"][0]["polygons"] == best["preferred_plan"]["polygons"]


def test_end_only_counts_without_best_policy(tmp_path):
    summary, (row,) = counted_training(tmp_path, "end_only", 1)
    assert "preferred_plan" not in row
    assert "best" not in summary
    assert summary["scores_best_policy"] == 0
    assert summary["scores_empty_plan"] == 2
    assert row["scores"] == row["returned_episodes"] + row["dropped_episodes_iteration"] == 2


if __name__ == "__main__":
    from augurl.rl.case_settings import CaseTrainingSettings
    from augurl.rl.case_training import train_case

    root = Path(sys.argv[1])
    scoring = sys.argv[2]
    settings = CaseTrainingSettings(
        case_folder=write_synthetic_case(root / "case", size=5, seed=42),
        run_folder=root / "run",
        budget=2,
        distance=6,
        hours=1,
        iterations=1,
        scoring=scoring,
        num_env_runners=0,
        train_batch_size=4,
        minibatch_size=4,
        num_epochs=1,
        hidden=8,
        **counting_producer(root / "requests.log", probability=0.01),
        **({"best_policy_every": 1} if scoring == "every_step" else {}),
    )
    with report_ray_starts():
        train_case(settings)
        if scoring == "every_step":
            first = json.loads((settings.run_folder / "summary.json").read_bytes())
            assert len((root / "requests.log").read_bytes().splitlines()) == first["scores_total"]
            train_case(settings.model_copy(update={"iterations": 2}), continue_run=True)
