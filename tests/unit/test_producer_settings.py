"""Producer selection in submitted, effective and continued case settings."""

import json
from types import MappingProxyType

import pytest
import yaml

from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.graphab import GraphabEvaluator
from augurl.families.connectivity.recipe import study_recipe, training_recipe
from augurl.rl.case_resume import read_resume
from augurl.rl.case_settings import CaseTrainingSettings, build_case_producer

EXTERNAL = "case_test_producer:TestProducer"

# Settings accepted by the self-test before producer selection was introduced.
LEGACY_YAML = """\
budget: 2
case_folder: case
distance: 6
hidden: 8
hours: 0.2
iterations: 1
minibatch_size: 4
num_env_runners: 0
num_epochs: 1
run_folder: run
train_batch_size: 8
"""


def test_legacy_yaml_and_effective_json_keep_the_python_training_recipe(tmp_path):
    path = tmp_path / "train.yaml"
    path.write_text(LEGACY_YAML, encoding="utf-8")
    case = tmp_path / "case"
    run = tmp_path / "run"
    run.mkdir()
    # Preserve the original effective settings too. Only the paths vary per run.
    (run / "settings.json").write_text(
        f"""\
{{
  "num_env_runners": 0,
  "train_batch_size": 8,
  "lr": 0.0005,
  "num_epochs": 1,
  "minibatch_size": 4,
  "hidden": 8,
  "max_drop_fraction": 0.05,
  "scoring": "every_step",
  "reward_scale": "initial_objective",
  "sample_timeout_s": 1800.0,
  "log_level": "ERROR",
  "case_folder": {json.dumps(str(case))},
  "run_folder": {json.dumps(str(run))},
  "budget": 2,
  "distance": 6.0,
  "probability": 0.01,
  "cutoff": 0.001,
  "iterations": 1,
  "hours": 0.2,
  "seed": 42,
  "feature_groups": [
    "geometry",
    "surroundings",
    "plan_surroundings",
    "first_gain"
  ],
  "graphab_jar": null,
  "java": null,
  "require_graphab": false
}}
""",
        encoding="utf-8",
    )
    (run / "summary.json").write_text('{"iterations": 0}', encoding="utf-8")
    (run / "first_gains.json").write_text("{}", encoding="utf-8")

    submitted = CaseTrainingSettings.from_yaml(path)
    effective = CaseTrainingSettings.model_validate(json.loads((run / "settings.json").read_bytes()))
    assert submitted.model_dump(exclude={"sample_timeout_s"}) == effective.model_dump(exclude={"sample_timeout_s"})
    assert submitted.sample_timeout_s == "auto"
    assert effective.sample_timeout_s == 1800.0
    assert submitted.producer == "reference"
    assert submitted.producer_options == {}
    producer = build_case_producer(submitted)
    assert type(producer) is ReferenceEvaluator
    assert producer.recipe == training_recipe(6, 0.01, min_probability=0.001)
    assert read_resume(submitted) == ({"iterations": 0}, None, None)


def test_graphab_selection_uses_its_study_recipe_and_tool_settings(tmp_path):
    jar = tmp_path / "graphab.jar"
    settings = CaseTrainingSettings(
        case_folder=tmp_path,
        run_folder=tmp_path / "run",
        budget=2,
        iterations=1,
        hours=1,
        producer="graphab",
        graphab_jar=jar,
        java="custom-java",
        distance=7,
        probability=0.3,
        cutoff=0.05,
    )
    producer = build_case_producer(settings)
    assert type(producer) is GraphabEvaluator
    assert producer.recipe == study_recipe(7, 0.3)
    assert producer.jar == jar
    assert producer.java == "custom-java"


def test_external_producers_receive_independent_json_objects(tmp_path):
    options = MappingProxyType({"value": [MappingProxyType({"enabled": True})]})
    settings = CaseTrainingSettings(
        case_folder=tmp_path,
        run_folder=tmp_path / "run",
        budget=2,
        iterations=1,
        hours=1,
        distance=6,
        producer=EXTERNAL,
        producer_options=options,
    )
    first = build_case_producer(settings)
    second = build_case_producer(settings)
    first.value[0]["enabled"] = False
    assert second is not first
    assert second.value[0]["enabled"] is True
    assert settings.producer_options["value"][0]["enabled"] is True


def test_settings_check_the_instances_signals_before_writing_the_run(tmp_path, monkeypatch):
    from case_test_producer import TestProducer

    closed = []
    monkeypatch.delattr(TestProducer, "provides")
    monkeypatch.setattr(TestProducer, "close", lambda self: closed.append(self))
    with pytest.raises(TypeError, match="producer.*provides"):
        CaseTrainingSettings.from_yaml(
            tmp_path / "train.yaml", content=(LEGACY_YAML + f"producer: {EXTERNAL}\n").encode()
        )
    assert len(closed) == 1
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize(
    "name, options, message",
    [
        ("fixed_graph", "{}", "reference, graphab, or package.module:Name"),
        ("augurl.families.connectivity.graphab:GraphabEvaluator", "{}", "reference, graphab, or package.module:Name"),
        ("bad:module:Name", "{}", "reference, graphab, or package.module:Name"),
        ("missing_case_test_module:Producer", "{}", "producer"),
        ("case_test_producer:Missing", "{}", "producer"),
        ("json:loads", "{}", "must name a class"),
        ("reference", "{unexpected: 1}", "producer_options"),
        ("graphab", "{unexpected: 1}", "producer_options"),
        (EXTERNAL, "{unexpected: 1}", "producer_options"),
        (EXTERNAL, "[]", "producer_options"),
        (EXTERNAL, "{value: [2026-01-02]}", "producer_options"),
        (EXTERNAL, "{value: [{2: bad}]}", "producer_options"),
        (EXTERNAL, "\n  value:\n    nested:\n      ? [first, second]\n      : bad", "producer_options"),
        (EXTERNAL, "{value: [.inf]}", "producer_options"),
        (EXTERNAL, "{value: [.nan]}", "producer_options"),
    ],
)
def test_invalid_producer_settings_report_the_key_on_one_line(tmp_path, name, options, message):
    content = f"{LEGACY_YAML}producer: {name}\nproducer_options: {options}\n"
    with pytest.raises(TypeError) as error:
        CaseTrainingSettings.from_yaml(tmp_path / "train.yaml", content=content.encode())
    assert len(str(error.value).splitlines()) == 1
    assert message in str(error.value)
    assert not (tmp_path / "run").exists()


def test_yaml_constructor_error_outside_options_keeps_its_location(tmp_path):
    content = f"{LEGACY_YAML}producer_options: {{}}\nfeature_groups:\n  ? [first, second]\n  : bad\n"
    with pytest.raises(yaml.constructor.ConstructorError) as error:
        CaseTrainingSettings.from_yaml(tmp_path / "train.yaml", content=content.encode())
    assert content.splitlines()[error.value.problem_mark.line] == "  ? [first, second]"


@pytest.mark.parametrize(
    "producer, original, current, refused",
    [
        ("reference", {}, {}, "producer"),
        (EXTERNAL, {"value": True}, {"value": 1}, "producer_options"),
        (EXTERNAL, {"value": {"a": [True]}}, {"value": {"a": [1]}}, "producer_options"),
        (EXTERNAL, {"value": {"a": [None, 1.5], "b": "text"}}, {"value": {"b": "text", "a": [None, 1.5]}}, None),
    ],
)
def test_continuation_compares_producer_and_sorted_json_options(tmp_path, producer, original, current, refused):
    required = dict(case_folder=tmp_path / "case", run_folder=tmp_path, budget=2, distance=6, iterations=1, hours=1)
    first = CaseTrainingSettings(**required, producer=producer, producer_options=original)
    (tmp_path / "settings.json").write_text(first.model_dump_json(), encoding="utf-8")
    (tmp_path / "summary.json").write_text('{"iterations": 0}', encoding="utf-8")
    (tmp_path / "first_gains.json").write_text("{}", encoding="utf-8")
    resumed = CaseTrainingSettings(**required, producer=EXTERNAL, producer_options=current)
    if refused:
        with pytest.raises(ValueError) as error:
            read_resume(resumed)
        assert str(error.value) == f"cannot change {refused} when continuing a run"
    else:
        assert read_resume(resumed) == ({"iterations": 0}, None, None)
