"""Retained gains agree with the unchanged greedy, including increasing gains."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from augurl.core import Budget, Plan, Units
from augurl.families.connectivity import Kernel
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.graphab import GraphabEvaluator
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.objective import Objective, Term
from augurl.problem import EndRule, Problem
from augurl.solve import SingletonScores, greedy, greedy_local, score_singletons


def _problem(kind="far", *, cutoff=0.5, objective=None, evaluator=None):
    if kind == "stone":
        habitat, candidates, budget = [[1, 0, 0, 1]], {1, 2}, 2
    elif kind == "tie":
        habitat, candidates, budget = [[0, 0, 0]], {0, 2}, 2
    else:
        habitat = np.zeros((1, 25))
        habitat[0, [0, 1, 20]] = 1
        candidates, budget = {2, 8, 13, 19}, 2
    landscape = connectivity_landscape(habitat, np.where(habitat, 1, 20), 1)
    return Problem(
        landscape,
        Units(landscape.shape),
        {"restore": Restore(candidates, 1)},
        Budget({"selections": budget}),
        evaluator or ReferenceEvaluator(Kernel(2, 0.5), min_probability=cutoff),
        objective=objective or Objective(),
    )


def _reference(problem):
    visited = []
    available = Problem.available_actions

    def record(instance, plan):
        if instance is problem:
            visited.append(plan)
        return available(instance, plan)

    with patch.object(Problem, "available_actions", record):
        result = greedy(problem)
    order = tuple(
        next(iter(after.choices - before.choices)) for before, after in zip(visited, visited[1:], strict=False)
    )
    return result, order


@pytest.mark.parametrize(
    "kind, expected",
    (
        ("stone", (("restore", 1), ("restore", 2))),
        ("tie", (("restore", 0), ("restore", 2))),
        ("far", (("restore", 2), ("restore", 19))),
    ),
)
def test_choices_order_score_and_checked_gains_match_reference(kind, expected):
    problem = _problem(kind)
    reference, order = _reference(problem)
    local = greedy_local(problem, check_gains=True)
    assert order == expected
    assert local.selection_order == order
    assert local.plan == reference.plan
    assert local.score.objective == pytest.approx(reference.score.objective, rel=1e-12, abs=0)
    assert local.max_gain_relative_error <= 1e-9
    assert local.evaluations <= reference.evaluations
    assert 0 <= local.checking_seconds <= local.seconds
    if kind == "far":
        assert local.evaluations == 6
        assert reference.evaluations == 8
        assert local.check_evaluations == 3
    if kind == "stone":
        first = problem.score(Plan({("restore", 1)}))
        other = problem.score(Plan({("restore", 2)}))
        assert local.score.objective - first.objective > other.objective - problem.initial_score.objective
        # Original and chosen-only distances are > 2 * reach; future
        # restoration of the other cell makes the interaction possible.
        assert problem.evaluator.affected_actions(problem, ("restore", 1), (("restore", 2),)) == (("restore", 2),)


class _WithoutInfluence:
    """An evaluator with normal scoring but no optional dependency method."""

    def __init__(self):
        self.reference = ReferenceEvaluator(Kernel(2, 0.5), min_probability=0.5)

    def __getattr__(self, name):
        if name == "affected_actions":
            raise AttributeError(name)
        return getattr(self.reference, name)


@pytest.mark.parametrize(
    "kwargs",
    (
        {"cutoff": 0},
        {"objective": Objective("EC")},
        {"evaluator": _WithoutInfluence()},
    ),
)
def test_absent_hook_uncut_kernel_and_nonlinear_objective_refresh_every_gain(kwargs):
    problem = _problem(**kwargs)
    reference, order = _reference(problem)
    local = greedy_local(problem, check_gains=True)
    assert local.selection_order == order
    assert local.plan == reference.plan
    assert local.score.objective == reference.score.objective
    assert local.evaluations == reference.evaluations
    assert local.check_evaluations == 0
    assert local.max_gain_relative_error == 0
    assert not hasattr(GraphabEvaluator, "affected_actions")


def test_supplied_singletons_are_streamed_validated_and_not_scored_again():
    problem = _problem()
    calls = []
    score = Problem.score

    def record(instance, plan, **kwargs):
        if instance is problem:
            calls.append(plan)
        return score(instance, plan, **kwargs)

    with patch.object(Problem, "score", record):
        singletons = score_singletons(problem)
        assert len(calls) == 4
        assert singletons.actions == tuple(sorted(problem.available_actions(Plan())))
        assert len(singletons.objectives) == 4
        assert all(isinstance(value, float) for value in singletons.objectives)
        calls.clear()
        local = greedy_local(problem, singleton_scores=singletons)
    assert local.selection_order == (("restore", 2), ("restore", 19))
    assert local.evaluations == 2
    assert len(calls) == 2
    assert all(len(plan.choices) != 1 for plan in calls)
    assert sum(isinstance(value, type(local.score)) for value in vars(singletons).values()) == 1
    foreign = _problem()
    with pytest.raises(ValueError, match="this problem"):
        greedy_local(foreign, singleton_scores=singletons)
    scores = [problem.score(Plan({action})) for action in singletons.actions]
    for invalid, message in (
        (scores[:-1], "count"),
        (scores + [scores[0]], "exactly once"),
        ([foreign.score(Plan({singletons.actions[0]})), *scores[1:]], "this problem"),
        ([replace(scores[0]), *scores[1:]], "this problem"),
        ([problem.initial_score, *scores[1:]], "one candidate"),
    ):
        with pytest.raises(ValueError, match=message):
            SingletonScores.from_scores(problem, invalid)


def test_singletons_refuse_changed_settings_before_solver_scores():
    evaluator = _WithoutInfluence()
    problem = _problem(evaluator=evaluator)
    singletons = score_singletons(problem)
    evaluator.reference = ReferenceEvaluator(Kernel(3, 0.5), min_probability=0.5)
    with pytest.raises(ValueError, match="settings"):
        greedy_local(problem, singleton_scores=singletons)
    with pytest.raises(ValueError, match="current settings"):
        SingletonScores.from_scores(problem, (singletons._best,))


def test_checking_reports_a_missed_increasing_gain_without_repairing_it():
    problem = _problem("stone")
    with patch.object(ReferenceEvaluator, "affected_actions", return_value=()):
        result = greedy_local(problem, check_gains=True)
    assert result.check_evaluations == 1
    assert result.max_gain_relative_error > 1e-9


def test_influence_includes_cutoff_boundary_and_restoration_can_raise_resistance():
    landscape = connectivity_landscape([[0] * 7], [[1] * 7], 1)
    problem = Problem(
        landscape,
        Units(landscape.shape),
        {"restore": Restore({0, 3, 6}, 100)},
        Budget({"selections": 2}),
        ReferenceEvaluator(Kernel(3, 0.5), min_probability=0.5),
    )
    assert problem.evaluator.affected_actions(problem, ("restore", 0), (("restore", 6),)) == (("restore", 6),)


def test_distant_exact_tie_survives_retained_gain_roundoff():
    landscape = connectivity_landscape([[0] * 21], [[20] * 21], 1)
    problem = Problem(
        landscape,
        Units(landscape.shape),
        {"restore": Restore({0, 5, 10, 15}, 1)},
        Budget({"selections": 3}),
        ReferenceEvaluator(Kernel(2, 0.5), min_probability=0.5),
    )
    reference, order = _reference(problem)
    assert order == (("restore", 0), ("restore", 5), ("restore", 10))
    assert problem.affected_actions(("restore", 0), (("restore", 5), ("restore", 10))) == ()
    # A conservative hook may over-report one distant candidate. At step
    # three its freshly scored value is smaller by one ulp than the retained
    # arithmetic of an equal but lexicographically later candidate.
    assert 2 / 441 + 1 / 441 > 3 / 441
    with patch.object(
        ReferenceEvaluator, "affected_actions", side_effect=lambda problem, chosen, remaining: remaining[:1]
    ):
        local = greedy_local(problem, check_gains=True)
    assert local.selection_order == order
    assert local.plan == reference.plan
    assert local.score.objective == reference.score.objective
    assert local.check_evaluations == 3
    assert local.max_gain_relative_error <= 1e-9


def test_account_cancellation_refreshes_distant_gains():
    # A, B and C are spatially independent, but rounding the
    # rendered account balances changes their marginal objective gains.
    landscape = connectivity_landscape([[0] * 21], [[20] * 21], 1)
    units = Units(
        landscape.shape,
        ids=(0, 1, 2),
        cells=[0, 10, 20],
        fractions=[1, 1, 1],
        starts=[0, 1, 2, 3],
        attributes={"X": [0.2, 0.9, 0.2], "Y": [1.1, 0, 1.1], "Z": [0, 0, 1]},
    )
    problem = Problem(
        landscape,
        units,
        {"restore": Restore({0, 1, 2}, 1, costs={"X": "X", "Y": "Y", "Z": "Z"})},
        Budget({"X": 10**16, "Y": 10**16, "Z": 1}),
        ReferenceEvaluator(Kernel(2, 0.5), min_probability=0.5),
        objective=Objective(
            terms=(
                Term("X", source="account"),
                Term("Y", source="account", direction="minimise"),
                Term("Z", source="account"),
            )
        ),
        end_rule=EndRule(2),
    )
    a, b, c = (("restore", unit_id) for unit_id in units.ids)
    assert problem.initial_score.objective == 1
    for choices, expected in (((a,), 3), ((b,), 1), ((c,), 2), ((a, b), 1), ((a, c), 2)):
        assert problem.score(Plan(choices)).objective == expected
    reference, order = _reference(problem)
    local = greedy_local(problem, check_gains=True)
    assert order == (a, c)
    assert local.selection_order == order
    assert local.plan == reference.plan
    assert reference.score.objective == 2
    assert local.score.objective == 2
    assert reference.evaluations == 6
    assert local.evaluations == 6
    assert local.check_evaluations == 0
    assert local.max_gain_relative_error == 0
    assert problem.affected_actions(a, (b, c)) == (b, c)


def test_indicator_cancellation_refreshes_distant_gains():
    # N is just the number of isolated habitat cells, but the
    # multi-term objective cancels to different rounded marginal gains.
    habitat = np.zeros((1, 141))
    habitat[0, 0] = 1
    landscape = connectivity_landscape(habitat, np.where(habitat, 1, 20), 1)
    units = Units(
        landscape.shape,
        ids=(0, 1, 2),
        cells=[20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130],
        fractions=[1] * 12,
        starts=[0, 7, 10, 12],
    )
    problem = Problem(
        landscape,
        units,
        {"restore": Restore({0, 1, 2}, 1)},
        Budget({"selections": 2}),
        ReferenceEvaluator(Kernel(2, 0.5), min_probability=0.5),
        objective=Objective(
            terms=(Term("N", weight=1e16), Term("N", weight=1.1), Term("N", weight=1e16, direction="minimise"))
        ),
    )
    a, c, b = (("restore", unit_id) for unit_id in units.ids)
    assert problem.initial_score.indicators.values["N"] == 1
    assert problem.initial_score.objective == 2
    for choices, numerator, expected in (((a,), 8, 16), ((c,), 4, 8), ((b,), 3, 4), ((a, c), 11, 16), ((a, b), 10, 16)):
        score = problem.score(Plan(choices))
        assert score.indicators.values["N"] == numerator
        assert score.objective == expected
    reference, order = _reference(problem)
    local = greedy_local(problem, check_gains=True)
    assert order == (a, c)
    assert local.selection_order == order
    assert local.plan == reference.plan
    assert reference.score.objective == 16
    assert local.score.objective == 16
    assert reference.evaluations == 6
    assert local.evaluations == 6
    assert local.check_evaluations == 0
    assert local.max_gain_relative_error == 0
    assert problem.affected_actions(a, (c, b)) == (c, b)


@pytest.mark.parametrize("weight", (0, 1))
def test_ties_nonpositive_gains_empty_horizons_and_allowances(weight):
    problem = _problem("tie", objective=Objective(terms=(Term("selections", source="account", weight=weight),)))
    reference, order = _reference(problem)
    local = greedy_local(problem)
    assert local.selection_order == order
    assert local.plan == reference.plan
    assert local.score.objective == reference.score.objective
    for limit in (1, 2, 3):
        local = greedy_local(problem, max_evaluations=limit)
        assert local.evaluations <= limit
        assert Plan(local.selection_order) == local.plan
        assert local.score.objective == problem.score(local.plan).objective
    empty = replace(problem, end_rule=EndRule(0))
    local = greedy_local(empty, singleton_scores=score_singletons(empty))
    assert local.plan == Plan()
    assert local.selection_order == ()
    assert local.evaluations == 1
    for limit in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            greedy_local(problem, max_evaluations=limit)
