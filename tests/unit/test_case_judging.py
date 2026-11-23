"""Judge a known policy with real case features and full reference evaluations."""

import json
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from ray.rllib.core.columns import Columns

from augurl.core import Plan
from augurl.io.synthetic import write_synthetic_case
from augurl.rl.case_features import prepare_case
from augurl.rl.case_judging import _publish, judge_case
from augurl.rl.case_settings import CaseTrainingSettings


@pytest.fixture
def run(tmp_path, monkeypatch):
    folder = tmp_path / "run"
    latest = "checkpoints/iteration_0002"
    (folder / latest).mkdir(parents=True)
    (folder / "checkpoints/iteration_0001").mkdir()
    (folder / "summary.json").write_text(json.dumps({"checkpoint": latest, "iterations": 2}))
    (folder / "iterations").mkdir()
    for number in (1, 2):
        (folder / "iterations" / f"{number:04d}.json").write_text(json.dumps({"iteration": number}))
    settings = CaseTrainingSettings(
        case_folder=write_synthetic_case(tmp_path / "case", 5, 42),
        run_folder=folder,
        budget=2,
        distance=6,
        probability=0.2,
        cutoff=0.001,
        iterations=2,
        hours=1,
    )
    (folder / "settings.json").write_text(settings.model_dump_json())
    factory, _ = prepare_case(settings)
    policy = Mock()
    policy.forward_inference.return_value = {Columns.ACTION_DIST_INPUTS: torch.arange(4)[None] * 0.25}
    load = Mock(return_value=policy)
    monkeypatch.setattr("augurl.rl.case_judging.RLModule.from_checkpoint", load)
    return folder, factory, load


def test_judge_orders_scores_and_publishes_plans(run, capsys):
    folder, factory, load = run
    result = judge_case(folder, draws=2, random_plans=1, graphab_jar=folder / "missing.jar", java=sys.executable)
    assert result["checkpoint"] == "checkpoints/iteration_0002"
    load.assert_called_once_with((folder / result["checkpoint"]).as_posix())
    assert result["graphab"] == {"status": "unavailable", "jar_found": False, "java_found": True}
    assert list(result["recipes"]) == ["python_training"]
    assert result["recipes"]["python_training"]["min_probability"] == 0.001
    rows = result["plans"]
    assert [(row["method"], row["seed"], row["polygons"]) for row in rows] == [
        ("preferred_policy", None, [3, 2]),
        ("sampled_policy", 42, [3, 1]),
        ("sampled_policy", 43, [3, 0]),
        ("random", 42, [0, 3]),
    ]
    with closing(factory()) as problem:
        empty = problem.initial_score.indicators.values["PC"]
        assert result["baseline"]["python_training"]["PC"] == empty
        for row in rows:
            plan = Plan(tuple(("restore", unit) for unit in row["polygons"]))
            expected = problem.score(plan, use_cache=False).indicators.values["PC"]
            score = row["scores"]["python_training"]
            assert score["PC"] == expected
            assert score["gain_percent"] == 100 * (expected / empty - 1)
            assert score["route"] == "reference"
            assert row["seconds"] >= score["seconds"] >= 0
    assert json.loads((folder / "results.json").read_bytes()) == result
    table = (folder / result["table_file"]).read_text()
    assert table == capsys.readouterr().out
    lines = table.splitlines()
    assert lines[0] == "Graphab unavailable (Graphab JAR missing). Python scores follow."
    assert lines[1] == "Plan\tSeed\tEvaluator\tPC\tGain (%)\tSeconds"
    assert len(lines[2:]) == len(rows)
    assert lines[2].startswith("preferred_policy\t-\tpython_training\t")


def test_judge_checkpoint_and_explicit_graphab_requirement(run):
    folder, _, load = run
    earlier = Path("checkpoints/iteration_0001")
    missing = dict(graphab_jar=folder / "missing.jar", java="absent-java-for-test")
    with pytest.raises(ValueError, match="Graphab is required"):
        judge_case(folder, earlier, require_graphab=True, **missing)
    with pytest.raises(ValueError, match="inside this run"):
        judge_case(folder, folder.parent)
    load.assert_not_called()
    result = judge_case(folder, earlier, draws=0, random_plans=0, use_graphab=False, **missing)
    load.assert_called_once_with((folder / earlier).as_posix())
    assert result["checkpoint"] == earlier.as_posix()
    assert result["graphab"] == {"status": "disabled", "jar_found": False, "java_found": False}
    assert [row["method"] for row in result["plans"]] == ["preferred_policy"]


def test_exhausted_candidates_are_judged_at_their_attainable_size(run):
    folder, _, _ = run
    path = folder / "settings.json"
    settings = json.loads(path.read_bytes())
    settings["budget"] = 5
    path.write_text(json.dumps(settings))
    result = judge_case(folder, draws=1, random_plans=1, use_graphab=False)
    assert [row["method"] for row in result["plans"]] == ["preferred_policy", "sampled_policy", "random"]
    for row in result["plans"]:
        assert sorted(row["polygons"]) == [0, 1, 2, 3]
        assert row["scores"]["python_training"]["route"] == "reference"


def test_judge_finds_explicit_local_java_outside_path(run, tmp_path, monkeypatch):
    folder, _, _ = run
    local = tmp_path / "configured-java.exe"
    local.touch()
    local.chmod(0o700)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", "")
    result = judge_case(folder, draws=0, random_plans=0, graphab_jar=tmp_path / "missing.jar", java=local.name)
    assert result["graphab"] == {"status": "unavailable", "jar_found": False, "java_found": True}
    from augurl.families.connectivity.graphab import graphab_paths

    assert Path(graphab_paths(java=local.name)[1]) == local


def test_interleaved_publications_keep_both_tables_consistent(tmp_path, monkeypatch):
    first = {"checkpoint": "one"}
    second = {"checkpoint": "two"}
    index = tmp_path / "results.json"
    replace = Path.replace

    def interleave(source, target):
        if target == index and "table_file" not in second:
            _publish(tmp_path, second, "table two\n")
            assert json.loads(index.read_bytes()) == second
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", interleave)
    _publish(tmp_path, first, "table one\n")
    assert json.loads(index.read_bytes()) == first
    assert (tmp_path / first["table_file"]).read_text() == "table one\n"
    assert (tmp_path / second["table_file"]).read_text() == "table two\n"
