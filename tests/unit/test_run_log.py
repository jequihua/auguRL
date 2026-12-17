"""Consistency of standalone comparison records, including after a refused write."""

import csv
import json
import tracemalloc
from contextlib import closing, contextmanager
from dataclasses import replace
from unittest.mock import PropertyMock

import pytest
from pydantic import ValidationError

from augurl.core import Plan
from augurl.families.designation.problem import designation_problem
from augurl.io import BaselineMethod, RunConfig, RunLog, rebuild_table, runlog
from augurl.solve import SolveResult

FIRST_ROW = {
    "method": "random",
    "seed": 42,
    "instance_id": "pair",
    "objective": -0.75,
    "indicators": {"habitat:a": 1.0},
    "domain_area": 2.0,
    "account_balances": {"money": 0.0},
    "evaluations": 3,
    "seconds": 0.25,
}
FIRST_PLAN = {
    **FIRST_ROW,
    "choices": [["protect", 0]],
    "indicator_units": {"habitat:a": "amount"},
    "error_bounds": {},
    "evaluator_route": "habitat:protected_unit_sum",
    "evaluator_settings": {"initially_protected_units": 0},
}


@pytest.fixture
def config(monkeypatch):
    monkeypatch.setattr(runlog, "library_versions", dict)
    return RunConfig(name="pair", seed=42, methods=[BaselineMethod(name="random")])


@pytest.fixture
def results():
    with closing(designation_problem([[1], [4]], [1, 1], {"a": 4}, {"a": 1}, 1)) as problem:
        first = problem.score(Plan([("protect", 0)]))
        second = problem.score(Plan([("protect", 1)]))
    assert first.objective == -0.75
    assert second.objective == 0
    # Equal choices in distinct plans must be accepted.
    return SolveResult(Plan(first.plan.choices), first, 3, 0.25), SolveResult(second.plan, second, 7, 0.5)


def _plans(log):
    return [json.loads(line) for line in (log.folder / "plans.jsonl").read_bytes().splitlines()]


def _metrics(log):
    with (log.folder / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


@contextmanager
def _refused(path, field):
    before = path.read_bytes()
    with pytest.raises(ValueError, match=field):
        yield
    assert path.read_bytes() == before


def _check_writers(log, result, expected):
    assert log.folder.name.split("_")[1] == "pair"
    assert RunConfig.from_yaml(log.folder / "config.yaml") == expected
    log.write_iteration("random", 1, {"gain": 1})
    log.write_plan("random", result, instance_id="pair")
    with _refused(log.folder / "metrics.csv", "method"):
        log.write_iteration("greedy", 2, {"gain": 2})
    with _refused(log.folder / "plans.jsonl", "method"):
        log.write_plan("greedy", result)
    log.write_iteration("random", 2, {"gain": 2})
    log.write_plan("random", result, instance_id="pair")
    assert _metrics(log) == [
        {"method": "random", "seed": "42", "iteration": "1", "metrics": '{"gain": 1}'},
        {"method": "random", "seed": "42", "iteration": "2", "metrics": '{"gain": 2}'},
    ]
    assert _plans(log) == [FIRST_PLAN, FIRST_PLAN]
    assert rebuild_table(log.folder) == [FIRST_ROW, FIRST_ROW]


def test_log_revalidates_methods_edited_before_construction(tmp_path, config):
    config.methods.clear()
    with pytest.raises(ValidationError, match="methods"):
        RunLog(tmp_path, config)


@pytest.mark.parametrize("source", ["caller", "view"])
@pytest.mark.parametrize("when", ["before", "during"])
def test_method_edits_leave_the_snapshot_intact(tmp_path, config, results, source, when):
    expected = config.model_copy(deep=True)
    log = RunLog(tmp_path, config)

    def edit_methods():
        target = config if source == "caller" else log.config
        target.methods[:] = [BaselineMethod(name="greedy")]

    if when == "before":
        edit_methods()
    with log:
        if when == "during":
            edit_methods()
        assert log.config == expected
        _check_writers(log, results[0], expected)
    assert log.config == expected


def test_config_cannot_be_replaced(tmp_path, config, results):
    log = RunLog(tmp_path, config)
    with pytest.raises(AttributeError):
        log.config = RunConfig(name="other", seed=7, methods=[BaselineMethod(name="greedy")])
    assert log.config == config
    with log:
        _check_writers(log, results[0], config)


def test_inherited_writers_ignore_an_overridden_config_view(tmp_path, config, results):
    class OtherView(RunLog):
        @property
        def config(self):
            return RunConfig(name="other", seed=7, methods=[BaselineMethod(name="greedy")])

    with OtherView(tmp_path, config) as log:
        assert log.config.seed == 7
        _check_writers(log, results[0], config)


def test_mismatched_choices_are_refused_and_supplied_scores_are_preserved(tmp_path, config, results):
    first, second = results
    assert first.plan is not first.score.plan
    with RunLog(tmp_path, config) as log:
        log.write_plan("random", first, instance_id="pair")
        with _refused(log.folder / "plans.jsonl", "plan"):
            log.write_plan("random", replace(first, score=second.score))
        # Rescoring these choices would produce -0.75 again.
        supplied = replace(first.score, objective=-0.125)
        log.write_plan("random", replace(first, score=supplied, seconds=2), instance_id="pair")
    assert _plans(log) == [FIRST_PLAN, {**FIRST_PLAN, "objective": -0.125, "seconds": 2}]
    assert rebuild_table(log.folder) == [FIRST_ROW, {**FIRST_ROW, "objective": -0.125, "seconds": 2}]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("evaluations", False),
        ("evaluations", True),
        ("evaluations", -1),
        ("evaluations", 0.5),
        ("evaluations", 2.0),
        ("seconds", False),
        ("seconds", True),
        ("seconds", -1),
        ("seconds", -0.5),
        ("seconds", "1"),
        ("seconds", float("nan")),
        ("seconds", float("inf")),
        ("seconds", float("-inf")),
    ],
)
def test_invalid_work_leaves_the_previous_plan_intact(tmp_path, config, results, field, value):
    first, _ = results
    with RunLog(tmp_path, config) as log:
        log.write_plan("random", first, instance_id="pair")
        with _refused(log.folder / "plans.jsonl", field):
            log.write_plan("random", replace(first, **{field: value}))
        log.write_plan("random", replace(first, evaluations=0, seconds=0), instance_id="pair")
    assert _plans(log) == [FIRST_PLAN, {**FIRST_PLAN, "evaluations": 0, "seconds": 0}]
    assert rebuild_table(log.folder) == [FIRST_ROW, {**FIRST_ROW, "evaluations": 0, "seconds": 0}]


@pytest.mark.parametrize("field", ["plan", "score", "evaluations", "seconds"])
def test_record_uses_the_checked_value_once(tmp_path, config, results, field):
    class ChangingResult(SolveResult):
        pass

    first, second = results
    result = ChangingResult(first.plan, first.score, first.evaluations, first.seconds)
    changing = PropertyMock(side_effect=[getattr(first, field), getattr(second, field)])
    setattr(ChangingResult, field, changing)
    with RunLog(tmp_path, config) as log:
        log.write_plan("random", result, instance_id="pair")
    changing.assert_called_once_with()
    assert _plans(log) == [FIRST_PLAN]
    assert rebuild_table(log.folder) == [FIRST_ROW]


def test_checked_choices_are_written_even_if_the_plan_view_changes(tmp_path, config, results):
    class ChangingPlan(Plan):
        pass

    first, second = results
    plan = ChangingPlan(first.plan.choices)
    choices = PropertyMock(side_effect=[first.plan.choices, second.plan.choices])
    ChangingPlan.choices = choices
    with RunLog(tmp_path, config) as log:
        log.write_plan("random", replace(first, plan=plan), instance_id="pair")
    choices.assert_called_once_with()
    assert _plans(log) == [FIRST_PLAN]
    assert rebuild_table(log.folder) == [FIRST_ROW]


def test_interruption_preserves_complete_records_and_closes_both_writers(tmp_path, config, results):
    first, _ = results
    with pytest.raises(InterruptedError, match="between writes"), RunLog(tmp_path, config) as log:
        log.write_iteration("random", 1, {"gain": 1})
        log.write_plan("random", first, instance_id="pair")
        raise InterruptedError("between writes")
    assert not tracemalloc.is_tracing()
    assert json.loads((log.folder / "resources.json").read_bytes())["status"] == "failed"
    with pytest.raises(RuntimeError, match="context"):
        log.write_iteration("random", 2, {"gain": 2})
    with pytest.raises(RuntimeError, match="context"):
        log.write_plan("random", first)
    assert _metrics(log) == [{"method": "random", "seed": "42", "iteration": "1", "metrics": '{"gain": 1}'}]
    assert _plans(log) == [FIRST_PLAN]
    assert rebuild_table(log.folder) == [FIRST_ROW]


def test_truncated_last_record_still_fails(tmp_path, config, results):
    with RunLog(tmp_path, config) as log:
        log.write_plan("random", results[0])
    with (log.folder / "plans.jsonl").open("ab") as stream:
        stream.write(b'{"method":')
    with pytest.raises(json.JSONDecodeError):
        rebuild_table(log.folder)


def test_legacy_ppo_record_needs_no_config(tmp_path):
    legacy = {**FIRST_PLAN, "method": "ppo"}
    del legacy["instance_id"]
    (tmp_path / "plans.jsonl").write_text(json.dumps(legacy) + "\n", encoding="utf-8")
    assert rebuild_table(tmp_path) == [{**FIRST_ROW, "method": "ppo", "instance_id": None}]
