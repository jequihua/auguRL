"""Objectives, fixed reward scaling, and the shared problem scoring path."""

from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest

from augurl.core import Budget, Plan, Units, render
from augurl.evaluate import Indicators
from augurl.families.connectivity import Kernel
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import Restore, cell_capacity, connectivity_landscape
from augurl.objective import Objective, Term, reward
from augurl.problem import EndRule, Problem


class RecordingEvaluator:
    name = "recording"
    provides = ("PC", "EC", "N")

    def __init__(self):
        self.reference = ReferenceEvaluator(Kernel(5, 0.5))
        self.prepared = []
        self.calls = 0
        self.closed = False
        self.override = None

    def prepare(self, problem):
        self.prepared.append(problem)

    def evaluate(self, state):
        self.calls += 1
        return self.override if self.override is not None else self.reference.evaluate(state)

    def close(self):
        self.closed = True


def problem(limit=3, objective=None, end_rule=None, evaluator=None):
    landscape = connectivity_landscape([[1, 0, 0], [0, 0, 1]], [[1, 20, 20], [20, 20, 1]], 2)
    return Problem(
        landscape,
        Units(landscape.shape),
        {"restore": Restore({0, 1, 2, 4}, 1)},
        Budget({"selections": limit}),
        evaluator or RecordingEvaluator(),
        objective=objective or Objective(),
        end_rule=end_rule or EndRule(),
    )


def test_objective_uses_named_values_directions_weights_and_fixed_term_scales():
    indicators = Indicators({"PC": 0.25, "EC": 2.0, "N": 4.0}, {"PC": "1", "EC": "area", "N": "area^2"}, 4, "test", 0)
    balances = {"selections": 6}
    assert Objective().evaluate(indicators, balances) == 0.25
    assert Objective("EC").evaluate(indicators, balances) == 2.0
    objective = Objective(
        terms=(
            Term("PC", weight=2, scale=0.5),
            Term("EC", weight=3, direction="minimise", scale=2),
            Term("selections", weight=0.5, scale=3, source="account"),
        )
    )
    assert objective.evaluate(indicators, balances) == -1.0
    other = Indicators({"habitat": 8.0}, {"habitat": "area"}, 24, "test", 0)
    assert Objective(terms=(Term("habitat", scale=2),)).evaluate(other, {}) == 4.0
    for term in (Term("missing"), Term("missing", source="account")):
        with pytest.raises((KeyError, ValueError)):
            Objective(terms=(term,)).evaluate(indicators, balances)
    for arguments in (
        {"scale": 0},
        {"scale": -1},
        {"scale": np.nan},
        {"weight": np.inf},
        {"direction": "sideways"},
        {"source": "unknown"},
    ):
        with pytest.raises(ValueError):
            Term("PC", **arguments)


def test_static_reward_scale_counts_the_union_and_ignores_budget_and_term_scales():
    # Two existing cells plus three new eligible cells: capacity 20, domain 24.
    for limit in (0, 1, 3):
        pc = problem(limit=limit)
        assert pc.reward_scale == pytest.approx((20 / 24) ** 2)
        assert pc.initial_score.plan == Plan()
        assert pc.reward_scale > pc.initial_score.objective
        with pytest.raises(AttributeError):
            pc.reward_scale = 1.0
    ec = problem(objective=Objective("EC"))
    assert ec.reward_scale == 20.0
    scaled_term = problem(objective=Objective(terms=(Term("PC", scale=0.5),)))
    assert scaled_term.reward_scale == pytest.approx((20 / 24) ** 2)
    assert scaled_term.initial_score.objective == 2 * pc.initial_score.objective


def test_rewards_telescope_for_every_order_with_a_constant_landscape_scale():
    choices = (("restore", 1), ("restore", 2), ("restore", 4))
    for connectivity in ("PC", "EC"):
        instance = problem(objective=Objective(connectivity))
        scale = instance.reward_scale
        terminal = instance.score(Plan(choices))
        expected = (terminal.objective - instance.initial_score.objective) / scale
        for order in permutations(choices):
            plan = Plan()
            previous = instance.initial_score.objective
            rewards = []
            for action in order:
                plan = instance.apply(plan, action)
                scored = instance.score(plan)
                rewards.append(reward(scored.objective, previous, scale))
                previous = scored.objective
                assert instance.reward_scale == scale
            assert plan == terminal.plan
            assert previous == terminal.objective
            # Summing differently ordered floating-point differences is allowed
            # 1e-12 relative or absolute error, with discount exactly one.
            assert sum(rewards) == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_problem_renders_and_checks_each_evaluator_result_before_using_it():
    evaluator = RecordingEvaluator()
    instance = problem(evaluator=evaluator)
    assert evaluator.prepared == [instance]
    assert evaluator.calls == 1
    assert instance.available_actions(Plan()) == (("restore", 1), ("restore", 2), ("restore", 4))
    plan = instance.apply(Plan(), ("restore", 1))
    scored = instance.score(plan)
    assert evaluator.calls == 2
    assert scored.plan == plan
    assert scored.objective == scored.indicators.values["PC"]
    direct = render(instance.landscape, instance.units, instance.interventions, instance.budget, plan)
    np.testing.assert_array_equal(scored.state.layers["habitat"], direct.layers["habitat"])
    np.testing.assert_array_equal(scored.state.layers["resistance"], direct.layers["resistance"])
    np.testing.assert_array_equal(cell_capacity(scored.state), cell_capacity(direct))
    assert scored.state.balances == {"selections": 2}
    valid = scored.indicators
    for values in (
        {"PC": np.nan, "EC": 2.0, "N": 4.0},
        {"PC": -1.0, "EC": 2.0, "N": 4.0},
        {"PC": 1.0, "EC": 2.0, "N": 4.0},
        {"PC": valid.values["PC"], "EC": valid.values["EC"]},
        {},
    ):
        evaluator.override = SimpleNamespace(
            values=values, units=valid.units, domain_area=valid.domain_area, route="broken", seconds=0
        )
        with pytest.raises(ValueError):
            instance.score(plan)
    evaluator.override = SimpleNamespace(
        values={"PC": valid.values["PC"] / 4, "EC": valid.values["EC"], "N": valid.values["N"]},
        units=valid.units,
        domain_area=2 * valid.domain_area,
        route="wrong-area",
        seconds=0,
    )
    with pytest.raises(ValueError, match="area"):
        instance.score(plan)
    evaluator.override = None
    evaluator.provides = ("PC", "EC", "N", "missing")
    with pytest.raises(ValueError, match="missing"):
        instance.score(plan)
    assert evaluator.prepared == [instance]
    instance.close()
    assert evaluator.closed


def test_end_rule_and_budget_stop_additions_without_changing_the_plan():
    for instance in (problem(end_rule=EndRule(max_actions=1)), problem(limit=1)):
        empty = Plan()
        assert not instance.is_complete(empty)
        plan = instance.apply(empty, ("restore", 1))
        assert instance.is_complete(plan)
        assert instance.available_actions(plan) == ()
        with pytest.raises(ValueError):
            instance.apply(plan, ("restore", 2))
        assert plan.choices == frozenset({("restore", 1)})
        assert empty.choices == frozenset()
    for limit in (-1, 1.5, np.inf):
        with pytest.raises(ValueError):
            EndRule(max_actions=limit)


def test_no_available_action_reports_the_scored_empty_plan_and_zero_scale_is_explicit():
    for habitat, eligible, limit in (
        ([[1, 1]], {0, 1}, 2),
        ([[1, 0]], set(), 2),
        ([[1, 0]], {1}, 0),
        ([[0, 0]], set(), 2),
    ):
        landscape = connectivity_landscape(habitat, [[1, 20]], 1)
        evaluator = RecordingEvaluator()
        instance = Problem(
            landscape,
            Units(landscape.shape),
            {"restore": Restore(eligible, 1)},
            Budget({"selections": limit}),
            evaluator,
        )
        assert instance.available_actions(Plan()) == ()
        assert instance.is_complete(Plan())
        assert instance.initial_score.plan == Plan()
        assert instance.initial_score.state.balances == {"selections": limit}
        np.testing.assert_array_equal(instance.initial_score.state.layers["habitat"], habitat)
        assert instance.initial_score.objective == instance.initial_score.indicators.values["PC"]
        assert evaluator.calls == 1
        assert evaluator.prepared == [instance]
    assert instance.reward_scale == 0.0
    assert instance.initial_score.objective == 0.0
    assert reward(0, 0, 0) == 0.0
    with pytest.raises(ValueError):
        reward(1, 0, 0)
    for arguments in ((1, 0, -1), (np.nan, 0, 1), (1, 0, np.inf)):
        with pytest.raises(ValueError):
            reward(*arguments)
