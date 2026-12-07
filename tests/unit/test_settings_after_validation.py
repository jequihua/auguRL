"""Validated settings preserve their values through copying and serialization."""

import copy
import json
import operator
import pickle
from pathlib import Path

import pytest
from case_test_producer import counting_producer

from augurl.io import RunSettings
from augurl.io.synthetic import write_synthetic_case
from augurl.rl.case_settings import CaseTrainingSettings


@pytest.fixture
def required(tmp_path):
    return {
        "case_folder": write_synthetic_case(tmp_path / "case", size=5, seed=42),
        "run_folder": tmp_path / "run",
        "budget": {"money": 1200, "selections": 2},
        "distance": 6,
        "hours": 1,
        "iterations": 1,
    }


@pytest.fixture
def settings(required, tmp_path):
    return CaseTrainingSettings(
        **required,
        algorithm_options={"vf_clip_param": 10.0, "lr_schedule": [[0, 0.001], [100, 0.0005]]},
        **counting_producer(tmp_path / "requests.log", probability=0.01),
    )


def assert_refused(operation, *args):
    with pytest.raises(TypeError) as caught:
        operation(*args)
    assert str(caught.value) == "validated settings cannot be changed; build new settings instead"


def test_case_settings_refuse_mutations(settings, tmp_path):
    budget = settings.budget
    for operation, args in (
        (operator.setitem, (budget, "money", -1)),
        (operator.delitem, (budget, "money")),
        (budget.update, ({"money": -1},)),
        (budget.pop, ("money",)),
        (budget.popitem, ()),
        (budget.clear, ()),
        (budget.setdefault, ("other", 0)),
        (operator.ior, (budget, {"money": -1})),
    ):
        assert_refused(operation, *args)
    for options, key in ((settings.algorithm_options, "vf_clip_param"), (settings.producer_options, "probability")):
        assert_refused(operator.setitem, options, key, -1)
        assert_refused(options.pop, key)
    pair = settings.algorithm_options["lr_schedule"][0]
    assert_refused(pair.append, 2)
    assert_refused(pair.extend, [2])
    assert_refused(pair.sort)
    assert_refused(operator.setitem, pair, 0, -1)

    assert budget == {"money": 1200, "selections": 2}
    assert settings.algorithm_options == {"vf_clip_param": 10.0, "lr_schedule": [[0, 0.001], [100, 0.0005]]}
    assert (
        settings.producer_options == counting_producer(tmp_path / "requests.log", probability=0.01)["producer_options"]
    )


def test_settings_dump_contains_plain_containers(settings):
    dumped = settings.model_dump()
    for field in ("budget", "algorithm_options", "producer_options"):
        assert type(dumped[field]) is dict
        assert dumped[field] == getattr(settings, field)
    schedule = dumped["algorithm_options"]["lr_schedule"]
    assert type(schedule) is list
    assert all(type(pair) is list for pair in schedule)
    assert CaseTrainingSettings.model_validate(dumped) == settings


def test_settings_copies_keep_the_budget_read_only(settings):
    for copied in (pickle.loads(pickle.dumps(settings)), copy.deepcopy(settings)):
        assert copied == settings
        assert_refused(operator.setitem, copied.budget, "money", -1)


def test_run_settings_refuse_nested_algorithm_changes(tmp_path):
    settings = RunSettings(
        run_folder=tmp_path / "run", iterations=1, hours=1, algorithm_options={"lr_schedule": [[0, 0.001]]}
    )
    options = settings.algorithm_options
    assert_refused(operator.setitem, options, "lr_schedule", [])
    assert_refused(options["lr_schedule"].append, [0, 0.1])
    assert_refused(options["lr_schedule"][0].append, 1)


def test_default_settings_refuse_option_changes(required):
    run = RunSettings(run_folder=required["run_folder"], iterations=1, hours=1)
    case = CaseTrainingSettings(**required)
    for options in (run.algorithm_options, case.algorithm_options, case.producer_options):
        assert_refused(operator.setitem, options, "x", 1)


@pytest.mark.parametrize("strict", [False, True, None])
def test_settings_read_their_json(settings, strict, tmp_path):
    run = RunSettings(run_folder=tmp_path / "run", iterations=1, hours=1)
    assert CaseTrainingSettings.model_validate_json(settings.model_dump_json(), strict=strict) == settings
    assert RunSettings.model_validate_json(run.model_dump_json(), strict=strict) == run


def test_relative_json_paths_resolve_from_context(settings, tmp_path):
    values = settings.model_dump(mode="json")
    values.update(case_folder="case", run_folder="run")
    restored = CaseTrainingSettings.model_validate_json(json.dumps(values), context=tmp_path)
    assert isinstance(restored.case_folder, Path)
    assert restored.case_folder == (tmp_path / "case").resolve()
    assert isinstance(restored.run_folder, Path)
    assert restored.run_folder == (tmp_path / "run").resolve()
    assert restored == CaseTrainingSettings.model_validate(values, context=tmp_path)
