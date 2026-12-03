"""Ordered plan outcomes and fixed scales on small protection problems."""

from contextlib import closing
from dataclasses import FrozenInstanceError, fields
from math import inf, nan
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from outcome_cases import PARCEL_CRITERIA, STRIP_CRITERIA, protected_strip, three_parcels

from augurl.core import Plan
from augurl.families.designation.habitat import HabitatEvaluator
from augurl.objective import Anchors, Criteria, Objective, Term, anchors_for, best_alone
from augurl.solve import enumerate_plans

FIRST = Objective(terms=(Term("z"), Term("y"), Term("money", source="account")))
SECOND = Objective(terms=(Term("y"), Term("x"), Term("money", source="account"), Term("area", source="account")))


@pytest.fixture(params=[dict, list], ids=["mapping", "pairs"])
def criteria(request):
    return Criteria(request.param([("second", FIRST), ("first", SECOND)]))


def test_criteria_fields(criteria):
    assert tuple(field.name for field in fields(criteria)) == ("names", "objectives")


def test_criteria_length(criteria):
    assert len(criteria) == 2


@pytest.mark.parametrize(("field", "expected"), [("names", ("second", "first")), ("objectives", (FIRST, SECOND))])
def test_criteria_keep_input_order(criteria, field, expected):
    assert getattr(criteria, field) == expected


@pytest.mark.parametrize(
    ("field", "expected"), [("required_indicators", ("z", "y", "x")), ("required_accounts", ("money", "area"))]
)
def test_criteria_collect_requirements_in_first_seen_order(criteria, field, expected):
    assert getattr(criteria, field) == expected


def test_criteria_are_frozen(criteria):
    with pytest.raises(FrozenInstanceError):
        criteria.names = ()


@pytest.mark.parametrize("names", [(), ("a",), ("a", ""), (1, "a"), ("a", "a")])
def test_criteria_reject_invalid_names_or_count(names):
    with pytest.raises(ValueError):
        Criteria([(name, Objective()) for name in names])


@pytest.mark.parametrize("value", [nan, inf, -inf])
def test_criteria_reject_nonfinite_objective_results(value):
    class NonfiniteObjective(Objective):
        def evaluate(self, indicators, balances):
            return value

    with closing(three_parcels(PARCEL_CRITERIA.objectives[0])) as problem:
        criteria = Criteria({"A": PARCEL_CRITERIA.objectives[0], "invalid": NonfiniteObjective()})
        with pytest.raises(ValueError):
            criteria.of(problem.initial_score)


@pytest.fixture
def anchors():
    low = [-2, 3]
    anchors = Anchors(low, [2, 5])
    low[0] = 100
    return anchors


@pytest.mark.parametrize(("field", "expected"), [("low", (-2, 3)), ("high", (2, 5))])
def test_anchors_keep_a_copy_of_the_bounds(anchors, field, expected):
    assert getattr(anchors, field) == expected


def test_anchors_store_floats(anchors):
    assert all(type(value) is float for value in (*anchors.low, *anchors.high))


@pytest.mark.parametrize(
    ("convert", "coordinates", "expected"),
    [(Anchors.gains, (-4, 6), (-0.5, 1.5)), (Anchors.values, (-0.5, 1.5), (-4, 6))],
)
def test_anchor_conversions_extrapolate(anchors, convert, coordinates, expected):
    assert convert(anchors, coordinates) == expected


def test_anchors_are_frozen(anchors):
    with pytest.raises(FrozenInstanceError):
        anchors.high = ()


@pytest.mark.parametrize(
    ("low", "high"),
    [
        ((0,), (1,)),
        ((0, 0), (1,)),
        ((0, 0), (1, 1, 1)),
        ((False, 0), (1, 1)),
        ((0, 0), (True, 1)),
        (("0", 0), (1, 1)),
        ((0, 0), (1, "1")),
        ((-inf, 0), (1, 1)),
        ((0, 0), (1, inf)),
        ((0, nan), (1, 1)),
        ((0, 0), (1, nan)),
        ((0, 0), (1, 0)),
        ((0, 2), (1, 1)),
    ],
)
def test_anchors_reject_invalid_bounds(low, high):
    with pytest.raises(ValueError):
        Anchors(low, high)


@pytest.mark.parametrize("convert", [Anchors.gains, Anchors.values])
@pytest.mark.parametrize("coordinates", [(0,), (0, 0, 0)])
def test_anchor_conversions_require_one_value_per_criterion(convert, coordinates):
    with pytest.raises(ValueError):
        convert(Anchors((0, 0), (1, 1)), coordinates)


def test_parcel_outcomes():
    with closing(three_parcels(PARCEL_CRITERIA.objectives[0])) as problem:
        assert PARCEL_CRITERIA.of(problem.initial_score) == (0, 0)
        for cell, expected in enumerate(((10, 0), (4, 4), (0, 10))):
            assert PARCEL_CRITERIA.of(problem.score(Plan({("protect", cell)}))) == expected


@pytest.fixture
def strip_criteria_with_balance():
    remaining = Objective(terms=(Term("selections", source="account"),))
    return Criteria([*zip(STRIP_CRITERIA.names, STRIP_CRITERIA.objectives, strict=True), ("remaining", remaining)])


def test_empty_strip_outcome_includes_the_initial_balance(strip_criteria_with_balance):
    with closing(protected_strip(strip_criteria_with_balance.objectives[0])) as problem:
        assert strip_criteria_with_balance.of(problem.initial_score) == (0, 0, 2)


@pytest.mark.parametrize("index", [0, 1, 2], ids=["rare", "PC", "remaining"])
@pytest.mark.parametrize(
    ("cells", "expected"),
    [
        ((0, 7), (10, pytest.approx(0.03263106793200497, rel=1e-12, abs=0), 0)),
        ((0, 1), (5, pytest.approx(0.05334708691207961, rel=1e-12, abs=0), 0)),
    ],
    ids=["0-7", "0-1"],
)
def test_protected_strip_criterion_outcome(strip_criteria_with_balance, cells, expected, index):
    with closing(protected_strip(strip_criteria_with_balance.objectives[0])) as problem:
        score = problem.score(Plan(("protect", cell) for cell in cells))
        rare, pc, remaining = strip_criteria_with_balance.of(score)
        assert (rare, pc, remaining)[index] == expected[index]


@pytest.mark.parametrize(("field", "expected"), [("low", (0, 0)), ("high", (10, 10))])
def test_parcel_anchor_bounds(field, expected):
    with closing(three_parcels(PARCEL_CRITERIA.objectives[0])) as problem:
        anchors = anchors_for(problem, PARCEL_CRITERIA, (10, 10))
        assert getattr(anchors, field) == expected


def test_middle_parcel_gains():
    with closing(three_parcels(PARCEL_CRITERIA.objectives[0])) as problem:
        anchors = anchors_for(problem, PARCEL_CRITERIA, (10, 10))
        middle = PARCEL_CRITERIA.of(problem.score(Plan({("protect", 1)})))
        assert anchors.gains(middle) == (0.4, 0.4)


def test_parcel_anchors_name_the_invalid_high():
    with closing(three_parcels(PARCEL_CRITERIA.objectives[0])) as problem:
        with pytest.raises(ValueError, match="B"):
            anchors_for(problem, PARCEL_CRITERIA, (10, 0))


def test_best_alone_on_the_strip():
    rare, pc = best_alone(protected_strip, STRIP_CRITERIA, enumerate_plans)
    assert rare == 10
    assert pc == pytest.approx(0.05334708691207961, rel=1e-12, abs=0)


PARCEL_SUCCESS = pytest.param((False, False), id="success")
PARCEL_FAILURES = [
    pytest.param((True, False), id="solve-error"),
    pytest.param((False, True), id="cleanup-error"),
    pytest.param((True, True), id="both-errors"),
]


@pytest.fixture(params=[PARCEL_SUCCESS, *PARCEL_FAILURES])
def parcel_run(monkeypatch, request):
    fail, cleanup_fails = request.param
    built, solved, closed = [], [], []
    error = RuntimeError("enumeration stopped") if fail else None
    cleanup_error = OSError("cleanup failed") if cleanup_fails else None

    def close(evaluator):
        closed.append(evaluator)
        if cleanup_error is not None:
            raise cleanup_error

    monkeypatch.setattr(HabitatEvaluator, "close", close)

    def build(objective):
        problem = three_parcels(objective)
        built.append(problem)
        return problem

    def solve(problem):
        solved.append(problem)
        if error is not None:
            raise error
        return enumerate_plans(problem)

    result = raised = None
    try:
        result = best_alone(build, PARCEL_CRITERIA, solve)
    except (RuntimeError, OSError) as exc:
        raised = exc
    return SimpleNamespace(
        result=result, raised=raised, expected_error=error or cleanup_error, built=built, solved=solved, closed=closed
    )


@pytest.mark.parametrize("parcel_run", [PARCEL_SUCCESS], indirect=True)
def test_best_alone_on_the_parcels(parcel_run):
    assert parcel_run.result == (10, 10)


@pytest.mark.parametrize("parcel_run", PARCEL_FAILURES, indirect=True)
def test_best_alone_propagates_the_original_error(parcel_run):
    assert parcel_run.raised is parcel_run.expected_error


def test_best_alone_builds_objectives_in_order_until_an_error(parcel_run):
    expected = PARCEL_CRITERIA.objectives if parcel_run.expected_error is None else PARCEL_CRITERIA.objectives[:1]
    assert tuple(problem.objective for problem in parcel_run.built) == expected


def test_best_alone_solves_each_built_problem_once(parcel_run):
    assert parcel_run.solved == parcel_run.built


def test_best_alone_closes_each_built_problem_once(parcel_run):
    assert parcel_run.closed == [problem.evaluator for problem in parcel_run.built]


@pytest.fixture(params=[False, True], ids=["plain", "chained"])
def failed_evaluation(request):
    error = RuntimeError("enumeration stopped")
    cause = KeyError("root") if request.param else None
    context = LookupError("outer handler") if request.param else None

    def solve(problem):
        if context is None:
            raise error
        try:
            raise context
        except LookupError:
            raise error from cause

    problem = Mock()
    problem.close.side_effect = OSError("cleanup failed")
    with pytest.raises(RuntimeError) as raised:
        best_alone(lambda objective: problem, PARCEL_CRITERIA, solve)
    return raised.value, error, {"__cause__": cause, "__context__": context, "__suppress_context__": request.param}


def test_cleanup_failure_preserves_evaluation_error(failed_evaluation):
    raised, error, _ = failed_evaluation
    assert raised is error


@pytest.mark.parametrize("field", ["__cause__", "__context__", "__suppress_context__"])
def test_cleanup_failure_preserves_exception_chain(failed_evaluation, field):
    raised, _, expected = failed_evaluation
    assert getattr(raised, field) is expected[field]


def test_cleanup_failure_appends_the_close_error_to_notes(failed_evaluation):
    raised, _, _ = failed_evaluation
    assert raised.__notes__ == ["closing the problem also failed: OSError('cleanup failed')"]
