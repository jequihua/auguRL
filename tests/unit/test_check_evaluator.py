"""A producer's full and optional incremental measurements on small plans."""

import math
from decimal import Decimal
from itertools import cycle
from types import SimpleNamespace

import pytest

from augurl.core import Budget, Plan, Protect, Units
from augurl.evaluate import Indicators, base, check_evaluator
from augurl.evaluate.external import ExternalToolEvaluator
from augurl.families.connectivity import training_recipe
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.fixed_graph import FixedGraphEvaluator
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.families.designation.habitat import HabitatEvaluator
from augurl.objective import Objective, Term
from augurl.problem import Problem

TOLERANCES = dict(full_rel_tol=0, full_abs_tol=0, update_rel_tol=1e-9, update_abs_tol=0)
PROTECT = Protect({11, 14})
ONE = Plan({("protect", 11)})
TWO = ONE.add(("protect", 14))


def tiny_problem(producer, intervention=PROTECT, *, cache_size=0):
    landscape = connectivity_landscape([[1, 0, 0, 1]], [[1, 3, 3, 1]], 1)
    return Problem(
        landscape,
        Units(landscape.shape, ids=(11, 12, 13, 14)),
        {intervention.name: intervention},
        Budget({"selections": 2}),
        producer,
        objective=Objective(terms=(Term("selections", source="account"),)),
        cache_size=cache_size,
    )


def reading(state, value):
    return Indicators({"quality": value}, {"quality": "count"}, state.domain_area, "sample", 0)


def count(state):
    return reading(state, len(state.protected_units))


def sample(evaluate=count, **capabilities):
    return SimpleNamespace(
        name="sample",
        provides=("quality",),
        prepare=lambda problem: None,
        evaluate=evaluate,
        close=lambda: None,
        **capabilities,
    )


def assert_names_plan_and_signal(error, plan, signal):
    message = str(error.value)
    for intervention, unit in plan.choices:
        assert intervention in message
        assert str(unit) in message
    assert signal in message


@pytest.mark.parametrize(
    ("producer", "intervention"),
    [
        (ReferenceEvaluator(training_recipe(1, 0.1, min_probability=0.1)), Restore({12, 13}, 1)),
        (FixedGraphEvaluator(training_recipe(1, 0.1), "protected_habitat"), PROTECT),
        (HabitatEvaluator([[1], [4], [2], [3]], ("forest",)), PROTECT),
    ],
    ids=["python", "fixed-graph", "habitat"],
)
def test_package_producers(producer, intervention):
    first, second = sorted(intervention.eligible)
    one = Plan({(intervention.name, first)})
    two = one.add((intervention.name, second))
    problem = tiny_problem(producer, intervention)
    try:
        check_evaluator(problem, [Plan(), one, two], **TOLERANCES)
    finally:
        problem.close()


def test_full_only_producer_without_settings_accepts_empty_plan():
    check_evaluator(tiny_problem(sample()), [Plan()], **TOLERANCES)


@pytest.mark.parametrize(
    ("values", "units", "signal"),
    [
        ({}, {}, "quality"),
        ({"quality": 1, "surplus": 2}, {"quality": "count", "surplus": "count"}, "surplus"),
        ({"quality": 1, "": 2}, {"quality": "count", "": "count"}, "while validating signal ''"),
        ({"quality": math.nan}, {"quality": "count"}, "quality"),
        ({"quality": Decimal("1e1000")}, {"quality": "count"}, "quality"),
        ({"quality": 1}, {}, "quality"),
    ],
    ids=["missing-name", "extra-name", "empty-name", "nan", "outside-float64", "no-units"],
)
def test_invalid_result_on_a_nonempty_plan(values, units, signal):
    def evaluate(state):
        if state.protected_units:
            return Indicators(values, units, state.domain_area, "sample", 0)
        return count(state)

    with pytest.raises(ValueError) as error:
        check_evaluator(tiny_problem(sample(evaluate)), [Plan(), ONE], **TOLERANCES)
    assert_names_plan_and_signal(error, ONE, signal)


def test_distinct_full_measurements_on_a_nonempty_plan():
    values = cycle((1.0, math.nextafter(1.0, 2.0)))

    def evaluate(state):
        return reading(state, next(values)) if state.protected_units else count(state)

    with pytest.raises(ValueError) as error:
        check_evaluator(tiny_problem(sample(evaluate)), [Plan(), ONE], **TOLERANCES)
    assert_names_plan_and_signal(error, ONE, "quality")


def test_float_overflow_identifies_which_signal_failed():
    def evaluate(state):
        values = {"depth": 1, "quality": 10**400 if state.protected_units else 1}
        return Indicators(values, dict.fromkeys(values, "count"), state.domain_area, "sample", 0)

    producer = sample(evaluate)
    producer.provides = ("depth", "quality")
    with pytest.raises(ValueError) as error:
        check_evaluator(tiny_problem(producer), [Plan(), ONE], **TOLERANCES)
    assert_names_plan_and_signal(error, ONE, "while validating signal 'quality'")
    assert isinstance(error.value.__cause__, OverflowError)


@pytest.mark.parametrize(
    ("invalid", "diagnostic"),
    [
        (math.nan, "indicator 'quality' must be finite"),
        (10**400, "while validating signal 'quality'"),
        (Decimal("sNaN"), "while validating signal 'quality'"),
    ],
    ids=["nan", "overflow", "wrapped-conversion-error"],
)
def test_external_tool_validation_names_plan_and_offending_signal(tmp_path, monkeypatch, invalid, diagnostic):
    class SampleTool(ExternalToolEvaluator):
        name, provides = "sample-tool", ("depth", "quality")
        units = {"depth": "m", "quality": "count"}

        def write_inputs(self, state, folder):
            self.quality = invalid if state.protected_units else 1

        def command(self, folder):
            return ["sample-tool"]

        def read_outputs(self, folder):
            return {"depth": 1, "quality": self.quality}

    # Only the command is a test double. The adapter constructs and validates
    # Indicators, and wraps a ValueError raised by numeric conversion.
    monkeypatch.setattr("augurl.evaluate.external.tool.subprocess.run", lambda *a, **kw: None)
    problem = tiny_problem(SampleTool(work_dir=tmp_path))
    with pytest.raises(ValueError) as error:
        check_evaluator(problem, [Plan(), ONE], **TOLERANCES)
    assert_names_plan_and_signal(error, ONE, diagnostic)


def test_family_checks_the_original_value_before_float_conversion(monkeypatch):
    monkeypatch.setattr(base, "_signal_families", base._signal_families.copy())
    negative = -(10**400)
    violation = ValueError("count must be nonnegative")

    def check_count(name, value):
        assert name == "test_count"
        assert value is negative
        if value < 0:
            raise violation

    base.register_signal_family(("test_count",), lambda result: None, check_value=check_count)
    with pytest.raises(ValueError) as error:
        Indicators({"test_count": negative}, {"test_count": "count"}, 1, "sample", 0)
    assert error.value is violation


@pytest.mark.parametrize("preceding_unit", [11, 14])
def test_update_from_each_one_choice_predecessor(preceding_unit):
    def update(before, previous, after):
        extra = int(before.protected_units == {preceding_unit})
        return reading(after, previous.values["quality"] + 1 + extra)

    producer = sample(settings={}, evaluate_addition=update)
    with pytest.raises(ValueError) as error:
        check_evaluator(tiny_problem(producer), [TWO], **TOLERANCES)
    assert_names_plan_and_signal(error, TWO, "quality")


@pytest.mark.parametrize(
    "settings", [None, [("x", 1)], {42: 1}, {"x": ([],)}], ids=["none", "pairs", "non-string-key", "unhashable-value"]
)
def test_invalid_settings_on_a_nonempty_plan(settings):
    def evaluate(state):
        producer.settings = settings if state.protected_units else {}
        return count(state)

    producer = sample(evaluate, settings={})
    with pytest.raises(ValueError) as error:
        check_evaluator(tiny_problem(producer), [Plan(), ONE], **TOLERANCES)
    assert_names_plan_and_signal(error, ONE, "quality")
    assert "settings" in str(error.value).lower()


def test_invalid_empty_result_fails_at_problem_construction():
    def evaluate(state):
        return count(state) if state.protected_units else reading(state, math.inf)

    with pytest.raises(ValueError, match="quality.*finite"):
        tiny_problem(sample(evaluate))


@pytest.mark.parametrize(
    ("plans", "cache_size", "reason"),
    [
        ([], 0, "plan"),
        ([ONE], 1, "cache"),
        ([Plan()], 0, "choice"),
    ],
    ids=["no-plans", "cache-enabled", "no-choice-for-update"],
)
def test_checker_preconditions(plans, cache_size, reason):
    producer = sample(settings={}, evaluate_addition=lambda before, previous, after: count(after))
    problem = tiny_problem(producer, cache_size=cache_size)
    with pytest.raises(ValueError, match=reason):
        check_evaluator(problem, plans, **TOLERANCES)


@pytest.mark.parametrize("omitted", TOLERANCES)
def test_each_tolerance_is_required(omitted):
    tolerances = TOLERANCES.copy()
    del tolerances[omitted]
    with pytest.raises(TypeError, match=omitted):
        check_evaluator(tiny_problem(sample()), [ONE], **tolerances)


@pytest.mark.parametrize("comparison", ["full", "update"])
@pytest.mark.parametrize(
    ("first", "second", "rel_tol", "abs_tol"),
    [
        (2**53, 2**53 + 1, 0, 0),
        (99, 100, 0.01, 0),
        (0, 0.125, 0, 0.125),
    ],
    ids=["equal-in-float64", "relative-boundary", "absolute-boundary"],
)
def test_tolerances_compare_float64_values(comparison, first, second, rel_tol, abs_tol):
    if comparison == "full":
        values = cycle((first, second))
        producer = sample(lambda state: reading(state, next(values)) if state.protected_units else count(state))
    else:
        producer = sample(
            lambda state: reading(state, first),
            settings={},
            evaluate_addition=lambda before, previous, after: reading(after, second),
        )
    tolerances = dict.fromkeys(TOLERANCES, 0)
    tolerances[f"{comparison}_rel_tol"] = rel_tol
    tolerances[f"{comparison}_abs_tol"] = abs_tol
    check_evaluator(tiny_problem(producer), [ONE], **tolerances)
