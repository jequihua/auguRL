"""Typed configuration and rebuildable, portable solver records."""

import csv
import hashlib
import json
import platform
import re
import subprocess
import tracemalloc
from datetime import datetime
from importlib import metadata
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from augurl.core import Budget, Plan, Units
from augurl.families.connectivity import Kernel
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.families.designation.problem import designation_problem
from augurl.io import BaselineMethod, RunConfig, RunLog, TrainingMethod, TrainingSettings, rebuild_table
from augurl.problem import Problem
from augurl.solve import SolveResult, greedy, random_plan


def test_config_from_python_and_yaml_is_typed_and_refuses_unknown_keys(tmp_path):
    config = RunConfig(
        name="small",
        methods=[
            BaselineMethod(name="random"),
            BaselineMethod(name="greedy"),
            TrainingMethod(settings=TrainingSettings(lr=0.001)),
        ],
    )
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config.model_dump()), encoding="utf-8")
    assert RunConfig.from_yaml(path) == config
    assert config.seed == 42
    assert config.methods[2].settings.lr == 0.001
    assert config.methods[2].settings.train_batch_size == 4000
    assert config.methods[2].settings.max_drop_fraction == 0.05
    cases = (
        ({"name": "small", "methods": [{"name": "random"}], "misspelled": 1}, "misspelled"),
        ({"name": "small", "methods": [{"name": "greedy", "settingz": {}}]}, "settingz"),
        ({"name": "small", "methods": [{"name": "random", "settings": {"sead": 1}}]}, "sead"),
        ({"name": "small", "methods": [{"name": "training", "settings": {"lrr": 1}}]}, "lrr"),
        ({"name": "small", "methods": [{"name": "training", "settings": {"hidden": "32"}}]}, "hidden"),
    )
    cases += tuple(
        (
            {"name": "small", "methods": [{"name": "training", "settings": {"max_drop_fraction": limit}}]},
            "max_drop_fraction",
        )
        for limit in (-0.1, 1.0, float("nan"), float("inf"), True, "0.05")
    )
    for value, key in cases:
        with pytest.raises(ValidationError, match=key):
            RunConfig.model_validate(value)
        path.write_text(yaml.safe_dump(value), encoding="utf-8")
        with pytest.raises(ValidationError, match=key):
            RunConfig.from_yaml(path)


def test_run_config_reads_exponent_learning_rate(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("name: small\nmethods:\n  - name: training\n    settings: {lr: 1e-3}\n", encoding="utf-8")
    assert RunConfig.from_yaml(path).methods[0].settings.lr == 0.001


def test_run_log_quotes_name_that_looks_like_a_number(tmp_path):
    config = RunConfig(name="1e3", methods=[BaselineMethod(name="random")])
    with RunLog(tmp_path, config) as run:
        path = run.folder / "config.yaml"
        assert path.read_text(encoding="utf-8").splitlines()[0] == "name: '1e3'"
        assert RunConfig.from_yaml(path) == config


def test_all_configured_methods_rebuild_one_row_per_instance(tmp_path):
    methods = (
        "random",
        "greedy",
        "greedy_gain_per_cost",
        "local_search",
        "enumerate",
        "integer_programme",
        "training",
    )
    config_path = tmp_path / "all_methods.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "name": "two_instances",
                "methods": [
                    {"name": name, "settings": {"max_drop_fraction": 0.1} if name == "training" else {}}
                    for name in methods
                ],
            }
        ),
        encoding="utf-8",
    )
    config = RunConfig.from_yaml(config_path)
    assert tuple(method.name for method in config.methods) == methods
    assert config.methods[-1].settings.max_drop_fraction == 0.1
    expected = []
    with RunLog(tmp_path / "runs", config) as run:
        for instance_id, target in ((17, 2), ("second", 4)):
            instance = designation_problem([[1], [2]], [1, 1], {"a": target}, {"a": 1}, 1)
            try:
                score = instance.score(Plan([("protect", 0)]))
                # Caller-supplied results exercise recording, without starting PPO.
                result = SolveResult(score.plan, score, 1, 0.01)
                for method in methods:
                    run.write_plan(method, result, instance_id=instance_id)
                    expected.append((method, instance_id, score.objective))
                for invalid_id in (True, 1.5, [17]):
                    with pytest.raises(ValueError, match="instance_id"):
                        run.write_plan("random", result, instance_id=invalid_id)
            finally:
                instance.close()
    assert RunConfig.from_yaml(run.folder / "config.yaml") == config
    plans = [json.loads(line) for line in (run.folder / "plans.jsonl").read_text().splitlines()]
    table = rebuild_table(run.folder, tmp_path / "instances.csv")
    assert len(plans) == len(table) == 14
    for records in (plans, table):
        assert [(row["method"], row["instance_id"], row["objective"]) for row in records] == expected
    with (tmp_path / "instances.csv").open(newline="", encoding="utf-8") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert len(csv_rows) == 14
    assert [(row["method"], row["instance_id"]) for row in csv_rows] == [
        (method, str(instance_id)) for method, instance_id, _ in expected
    ]


def test_run_folder_rebuilds_solver_values_inputs_iterations_and_resources(tmp_path):
    config = RunConfig(
        name="small",
        methods=[
            {"name": "random"},
            {"name": "greedy"},
            {"name": "training"},
        ],
    )
    source = tmp_path / "input.bin"
    source.write_bytes(b"fixture\r\n\x00bytes")
    landscape = connectivity_landscape([[1, 0, 0, 1]], [[1, 20, 20, 1]], 2)
    instance = Problem(
        landscape,
        Units(landscape.shape),
        {"restore": Restore({1, 2}, 1)},
        Budget({"selections": 1}),
        ReferenceEvaluator(Kernel(10, 0.5)),
    )
    # A repository of the test's own, so that the test does not depend on where its file lies.
    repo = tmp_path / "repo"
    repo.mkdir()
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", *identity, "commit", "-q", "--allow-empty", "-m", "test"], cwd=repo, check=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    try:
        with RunLog(tmp_path / "runs", config, input_files=[source], repo_dir=repo) as run:
            allocation = bytearray(65536)
            results = {"random": random_plan(instance, seed=config.seed), "greedy": greedy(instance)}
            for method, result in results.items():
                run.write_plan(method, result)
            # Synthetic caller-supplied iteration metrics; no PPO training.
            run.write_iteration("training", 1, {"objective": 0.125, "evaluations": 4})
            run.write_iteration("training", 2, {"objective": 0.25, "evaluations": 8})
        with RunLog(tmp_path / "runs", config) as second:
            second.write_plan("random", results["random"])
    finally:
        instance.close()
    assert run.folder != second.folder
    assert RunConfig.from_yaml(run.folder / "config.yaml") == config
    inputs = [json.loads(line) for line in (run.folder / "inputs.txt").read_text().splitlines()]
    assert len(inputs) == 1
    assert inputs[0]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert (run.folder / inputs[0]["path"]).read_bytes() == source.read_bytes()
    assert inputs[0]["path"] == "inputs/0000_input.bin"
    source.unlink()  # The portable record keeps its own exact input bytes.
    with (run.folder / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        iterations = list(csv.DictReader(stream))
    assert len(iterations) == 2
    for number, row in enumerate(iterations, 1):
        assert row["method"] == "training"
        assert row["seed"] == "42"
        assert row["iteration"] == str(number)
        assert json.loads(row["metrics"]) == {"objective": number * 0.125, "evaluations": number * 4}
    versions = json.loads((run.folder / "versions.txt").read_text())
    assert versions["python"] == platform.python_version()
    assert versions["libraries"]["pydantic"] == metadata.version("pydantic")
    assert versions["libraries"]["numpy"] == metadata.version("numpy")
    assert re.fullmatch(r"[0-9a-f]{40}", commit)
    assert versions["git_commit"] == commit
    resources = json.loads((run.folder / "resources.json").read_text())
    assert resources["seconds"] > 0
    assert resources["peak_memory_bytes"] >= len(allocation)
    assert resources["memory_measurement"].startswith("tracemalloc:")
    assert resources["status"] == "completed"
    assert datetime.fromisoformat(resources["finished_at"]) >= datetime.fromisoformat(resources["started_at"])
    assert not tracemalloc.is_tracing()
    plans = [json.loads(line) for line in (run.folder / "plans.jsonl").read_text().splitlines()]
    table = rebuild_table(run.folder, tmp_path / "table.csv")
    assert len(plans) == len(table) == 2
    for plan, row, (method, result) in zip(plans, table, results.items(), strict=False):
        assert "instance_id" not in plan
        assert row["instance_id"] is None
        assert plan["choices"] == [list(choice) for choice in sorted(result.plan.choices)]
        assert plan["indicator_units"] == dict(result.score.indicators.units)
        assert plan["evaluator_route"] == result.score.indicators.route
        assert plan["recipe"] == dict(result.score.indicators.recipe)
        for record in (plan, row):
            assert record["method"] == method
            assert record["seed"] == 42
            assert record["objective"] == result.score.objective
            assert record["indicators"] == dict(result.score.indicators.values)
            assert record["indicators"]["EC"] == result.score.indicators.values["EC"]
            assert record["domain_area"] == result.score.indicators.domain_area
            assert record["account_balances"] == dict(result.score.state.balances)
            assert record["evaluations"] == result.evaluations
            assert record["seconds"] == result.seconds
    with (tmp_path / "table.csv").open(newline="", encoding="utf-8") as stream:
        csv_rows = list(csv.DictReader(stream))
    for row, saved in zip(table, csv_rows, strict=False):
        assert saved["method"] == row["method"]
        assert saved["instance_id"] == ""
        assert int(saved["seed"]) == row["seed"]
        for field in ("objective", "domain_area", "seconds"):
            assert float(saved[field]) == row[field]
        assert int(saved["evaluations"]) == row["evaluations"]
        assert json.loads(saved["indicators"]) == row["indicators"]
        assert json.loads(saved["account_balances"]) == row["account_balances"]
    assert rebuild_table([run.folder, second.folder]) == table + [table[0]]
    for filename in ("config.yaml", "inputs.txt", "versions.txt", "metrics.csv", "plans.jsonl", "resources.json"):
        text = (run.folder / filename).read_text()
        assert str(tmp_path) not in text
        assert tmp_path.as_posix() not in text
        assert str(Path(__file__).resolve().parents[1]) not in text


def test_run_memory_ownership_and_failed_run_record(tmp_path):
    config = RunConfig(name="failed", methods=[{"name": "random"}])
    tracemalloc.start()
    try:
        with pytest.raises(RuntimeError, match="own tracemalloc session"):
            with RunLog(tmp_path, config):
                pytest.fail("an existing tracing session must not be reset")
        assert tracemalloc.is_tracing()
    finally:
        tracemalloc.stop()
    with pytest.raises(ValueError, match="caller failure"):
        with RunLog(tmp_path, config) as run:
            raise ValueError("caller failure")
    assert not tracemalloc.is_tracing()
    assert json.loads((run.folder / "resources.json").read_text())["status"] == "failed"
