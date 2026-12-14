"""Judge a known policy with real case features and full reference evaluations."""

import json
import sys
from contextlib import closing
from pathlib import Path
from time import monotonic
from unittest.mock import Mock, call

import pytest
import shapefile
import torch
from ray.rllib.core.columns import Columns

from augurl.__main__ import main
from augurl.core import Plan
from augurl.io.synthetic import write_synthetic_case
from augurl.rl import case_judging
from augurl.rl.case_features import prepare_case
from augurl.rl.case_judging import _publish, judge_case, preferred_plan_scorer
from augurl.rl.case_settings import CaseTrainingSettings
from augurl.rl.run_training import run_iterations


def make_judging_run(tmp_path, monkeypatch, **recipe_settings):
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
        **recipe_settings,
    )
    # Old runs lack the patch or link settings introduced after they were saved.
    excluded = {
        "patches",
        "block_size",
        "graphab_link_set",
        "graphab_max_cost",
        "graphab_threshold",
        "best_policy_every",
    } - recipe_settings.keys()
    (folder / "settings.json").write_text(settings.model_dump_json(exclude=excluded))
    factory, _ = prepare_case(settings)
    policy = Mock()
    policy.forward_inference.return_value = {Columns.ACTION_DIST_INPUTS: torch.arange(4)[None] * 0.25}
    load = Mock(return_value=policy)
    monkeypatch.setattr("augurl.rl.case_judging.RLModule.from_checkpoint", load)
    return folder, factory, load


@pytest.fixture
def run(tmp_path, monkeypatch):
    return make_judging_run(tmp_path, monkeypatch)


@pytest.fixture
def preferred_run(tmp_path, monkeypatch):
    from case_test_producer import counting_producer

    log = tmp_path / "requests.log"
    closed = tmp_path / "requests.log.closed"
    folder, _, load = make_judging_run(tmp_path, monkeypatch, **counting_producer(log, probability=0.2))
    settings = CaseTrainingSettings.model_validate(json.loads((folder / "settings.json").read_bytes()))
    settings = settings.model_copy(update={"iterations": 5, "best_policy_every": 1})
    summary = {"iterations": 2, "launches": [{"launch": 2}]}
    monkeypatch.setattr(
        "augurl.rl.run_training.iteration_record",
        lambda result, iteration, seconds: {"undelivered_episodes_iteration": 0},
    )
    # Count only activity after the case and its first gains have been prepared.
    log.write_bytes(b"")
    closed.write_bytes(b"")
    return settings, summary, load, log, closed


def test_preferred_plans_share_one_problem_until_the_last_policy(preferred_run):
    from learner_algorithm import algorithm_with_learner

    settings, summary, load, log, closed = preferred_run

    def load_policy(path):
        assert closed.read_bytes() == b""
        return load.return_value

    load.side_effect = load_policy
    algo = algorithm_with_learner()
    assert run_iterations(algo, settings, monotonic(), summary, preferred_plan_scorer) == "iteration_limit"
    folder = settings.run_folder
    assert load.call_args_list == [
        call((folder / f"checkpoints/iteration_{number:04d}").as_posix()) for number in (3, 4, 5)
    ]
    assert log.read_text().splitlines() == ["evaluate"] * 4
    assert closed.read_text().splitlines() == ["close"]
    records = [json.loads((folder / f"iterations/{number:04d}.json").read_bytes()) for number in (3, 4, 5)]
    assert all("preferred_plan" in row for row in records)
    assert [row["scores_empty_plan"] for row in records] == [1, 0, 0]
    assert summary["scores_best_policy"] == 3


def test_preferred_plan_problem_closes_when_the_next_iteration_fails(preferred_run):
    from learner_algorithm import algorithm_with_learner

    settings, summary, _, _, closed = preferred_run
    algo = algorithm_with_learner()
    algo.train.side_effect = [None, RuntimeError("training failed")]
    with pytest.raises(RuntimeError, match="training failed"):
        run_iterations(algo, settings, monotonic(), summary, preferred_plan_scorer)
    assert closed.read_text().splitlines() == ["close"]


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
    digest = result["table_file"].removeprefix("results-").removesuffix(".txt")
    assert result["plan_file"] == f"plan-{digest}.shp"
    with shapefile.Reader(str(folder / result["plan_file"])) as source:
        assert [list(record) for record in source.records()] == [
            [unit, i] for i, unit in enumerate(rows[0]["polygons"], 1)
        ]
    table = (folder / result["table_file"]).read_text()
    assert table == capsys.readouterr().out
    lines = table.splitlines()
    assert lines[0] == "Graphab unavailable (Graphab JAR missing). Python scores follow."
    assert lines[1] == "Plan\tSeed\tEvaluator\tPC\tGain (%)\tSeconds"
    assert len(lines[2:]) == len(rows)
    assert lines[2].startswith("preferred_policy\t-\tpython_training\t")


@pytest.mark.parametrize("metric", ["starting_cost", "grid"])
def test_preferred_and_sampled_plans_use_saved_neighborhood_metric(tmp_path, monkeypatch, metric):
    folder, _, load = make_judging_run(tmp_path, monkeypatch, neighborhood_metric=metric)
    path = folder / "settings.json"
    saved = json.loads(path.read_bytes())
    settings = CaseTrainingSettings.model_validate(saved)
    observed = []
    plan = case_judging._plan

    def observe(env, module, seed):
        observed.append((seed, env.feature_function._features.neighborhood_metric))
        return plan(env, module, seed)

    monkeypatch.setattr(case_judging, "_plan", observe)
    checkpoint = folder / "checkpoints/iteration_0002"
    with preferred_plan_scorer(settings) as score:
        score(checkpoint)
    assert observed == [(None, metric)]
    judge_case(folder, draws=1, random_plans=0, use_graphab=False)
    assert load.call_args_list == [call(checkpoint.as_posix())] * 2
    assert observed == [(None, metric), (None, metric), (settings.seed, metric)]

    if metric == "grid":
        del saved["neighborhood_metric"]
    else:
        saved["neighborhood_metric"] = "grid"
    path.write_text(json.dumps(saved), encoding="utf-8")
    observed.clear()
    with pytest.raises(ValueError) as error:
        judge_case(folder, draws=1, random_plans=0, use_graphab=False)
    assert "neighborhood_metric" in str(error.value)
    assert "first_gains.json" in str(error.value)
    assert observed == []


def test_preferred_policy_breaks_rating_ties_in_available_order(run):
    folder, _, load = run
    load.return_value.forward_inference.return_value = {Columns.ACTION_DIST_INPUTS: torch.tensor([[0, 3, 3, 3]])}
    result = judge_case(folder, draws=0, random_plans=0, use_graphab=False)
    assert result["plans"][0]["polygons"] == [1, 2]


def test_judge_applies_tool_options_to_training_problem_without_changing_saved_settings(run, tmp_path, monkeypatch):
    folder, _, _ = run
    path = folder / "settings.json"
    original = path.read_bytes()
    monkeypatch.chdir(tmp_path)
    factory = Mock(wraps=case_judging.case_problem_factory)
    monkeypatch.setattr(case_judging, "case_problem_factory", factory)
    judge_case(folder, draws=0, random_plans=0, graphab_jar="other.jar", java="other-java", use_graphab=False)
    factory.assert_called_once()
    settings = factory.call_args.args[0]
    assert settings.graphab_jar == tmp_path / "other.jar"
    assert settings.java == "other-java"
    assert path.read_bytes() == original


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


def test_judge_best_from_cli(run, monkeypatch, capsys):
    folder, _, load = run
    args = ["judge", str(folder), "--checkpoint", "best", "--draws", "0", "--random-plans", "0"]
    assert main(args) == 1
    assert capsys.readouterr().err.splitlines() == ["augurl: the run has no best policy checkpoint"]
    load.assert_not_called()
    path = folder / "summary.json"
    summary = json.loads(path.read_bytes())
    checkpoint = "checkpoints/iteration_0001"
    summary["best"] = {"iteration": 1, "checkpoint": checkpoint, "objective": 0.25}
    path.write_text(json.dumps(summary))
    monkeypatch.setattr("augurl.rl.case_judging.case_graphab_tools", lambda *args: (None, None))
    assert main(args) == 0
    load.assert_called_once_with((folder / checkpoint).as_posix())
    assert json.loads((folder / "results.json").read_bytes())["checkpoint"] == checkpoint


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


def test_publication_keeps_different_plans_with_identical_printed_tables(run, monkeypatch):
    folder, _, _ = run
    index = folder / "results.json"
    table = "same rounded scores and times\n"

    def result_for(polygons):
        return {"plans": [{"method": "preferred_policy", "polygons": polygons}]}

    first = result_for([2, 1])
    _publish(folder, first, table)
    earlier = folder / first["plan_file"]
    second = result_for([1, 2])
    replace = Path.replace

    def check_before_switch(source, target):
        if target == index:
            assert json.loads(index.read_bytes()) == first
            current = folder / json.loads(source.read_bytes())["plan_file"]
            assert current != earlier
            assert current.with_suffix(".prj").read_bytes() == earlier.with_suffix(".prj").read_bytes()
            for path, expected in ((earlier, [2, 1]), (current, [1, 2])):
                assert path.with_suffix(".shx").is_file()
                with shapefile.Reader(str(path)) as reader:
                    assert [record["id"] for record in reader.records()] == expected
        return replace(source, target)

    with monkeypatch.context() as publish_patch:
        publish_patch.setattr(Path, "replace", check_before_switch)
        _publish(folder, second, table)
    assert json.loads(index.read_bytes()) == second
    # Republishing the same plan replaces every component at the same names.
    plan = folder / second["plan_file"]
    for suffix in (".shp", ".shx", ".dbf", ".prj"):
        plan.with_suffix(suffix).write_bytes(b"stale")
    again = result_for([1, 2])
    _publish(folder, again, table)
    assert again == second
    with shapefile.Reader(str(plan)) as reader:
        assert len(reader.shapes()) == 2
        assert [record["id"] for record in reader.records()] == [1, 2]
    assert plan.with_suffix(".prj").read_bytes() == earlier.with_suffix(".prj").read_bytes()
