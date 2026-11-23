"""Designation search, bounded evaluations, caching and common re-scoring."""

import math
from dataclasses import replace
from functools import partial

import pytest

from augurl.core import Budget, Plan, Protect
from augurl.families.connectivity import Kernel
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import connectivity_landscape
from augurl.families.designation.problem import designation_problem
from augurl.objective import Objective, Term
from augurl.problem import EndRule
from augurl.solve import (
    enumerate_plans,
    greedy,
    greedy_gain_per_cost,
    iter_complete_scores,
    local_search,
    random_plan,
    rescore_plans,
)


class RecordingEvaluator:
    def __init__(self, wrapped):
        self.wrapped = wrapped
        self.results = []

    @property
    def provides(self):
        return self.wrapped.provides

    @property
    def settings(self):
        return self.wrapped.settings

    def prepare(self, problem):
        self.wrapped.prepare(problem)

    def evaluate(self, state):
        result = self.wrapped.evaluate(state)
        self.results.append(result)
        return result

    def close(self):
        self.wrapped.close()


def designation():
    return designation_problem([[8], [6], [4]], [4, 3, 1], {"a": 12}, {"a": 1}, 4)


def test_designation_greedy_rules_differ_against_enumeration_and_local_search_repeats():
    problem = designation()
    exact = enumerate_plans(problem)
    by_gain = greedy(problem)
    by_cost = greedy_gain_per_cost(problem, "money")
    assert exact.plan == Plan({("protect", 1), ("protect", 2)})
    assert exact.score.objective == pytest.approx(-1 / 6)
    assert by_gain.plan == Plan({("protect", 0)})
    assert by_gain.score.objective == pytest.approx(-1 / 3)
    assert by_cost.plan == exact.plan
    assert by_cost.score.objective == exact.score.objective
    first = local_search(problem, by_gain.plan, seed=42)
    repeated = local_search(problem, by_gain.plan, seed=42)
    assert first.score.objective >= by_gain.score.objective
    assert first.score.objective <= exact.score.objective
    assert repeated.plan == first.plan
    assert repeated.score.objective == first.score.objective
    assert repeated.evaluations == first.evaluations


def test_gain_per_cost_handles_free_actions_fixed_ties_and_named_accounts():
    # A one-action horizon exposes the selected step, including free-gain ties.
    cases = (
        ([10, 1], [1, 0], 1),
        ([10, 1, 9], [1, 0, 0], 1),
        ([4, 2], [2, 1], 0),
        ([0, 2], [0, 1], 1),
        ([0, 0], [0, 1], 0),
    )
    for amounts, costs, chosen in cases:
        problem = designation_problem([[value] for value in amounts], costs, {"a": 100}, {"a": 1}, 10)
        problem = replace(problem, end_rule=EndRule(1))
        result = greedy_gain_per_cost(problem, "money")
        assert result.plan == Plan({("protect", chosen)})
        assert result.score.state.balances["money"] == 10 - costs[chosen]

    problem = designation_problem([[5], [9]], [1, 3], {"a": 10}, {"a": 1}, 3)
    problem = replace(
        problem,
        budget=Budget({"money": 3, "selections": 1}),
        interventions={"protect": Protect({0, 1}, costs={"money": "cost", "selections": 1})},
    )
    assert greedy_gain_per_cost(problem, "money").plan == Plan({("protect", 0)})
    assert greedy_gain_per_cost(problem, "selections").plan == Plan({("protect", 1)})
    with pytest.raises(ValueError, match="unknown cost account"):
        greedy_gain_per_cost(problem, "missing")


def test_local_search_adds_swaps_and_never_accepts_an_equal_or_worse_score():
    cases = (
        ([[1], [2], [3]], Plan(), 1, Plan({("protect", 2)}), -1 / 2),
        ([[1], [2], [3]], Plan({("protect", 0)}), 1, Plan({("protect", 2)}), -1 / 2),
        ([[2], [2], [2]], Plan({("protect", 1)}), 1, Plan({("protect", 1)}), -2 / 3),
        ([[3], [2], [1]], Plan({("protect", 0)}), 1, Plan({("protect", 0)}), -1 / 2),
    )
    for amounts, start, limit, expected, objective in cases:
        problem = designation_problem(amounts, [1, 1, 1], {"a": 6}, {"a": 1}, limit)
        result = local_search(problem, start, seed=42)
        repeated = local_search(problem, start, seed=42)
        assert result.plan == expected
        assert result.score.objective == pytest.approx(objective)
        assert result.score.state.balances == {"money": 0}
        assert repeated.plan == result.plan
        assert repeated.score.objective == result.score.objective
        assert repeated.evaluations == result.evaluations
    # Availability after removing one choice must still enforce the horizon,
    # exclusions, and every account, including the money charge of a free slot.
    problem = designation_problem([[100], [1], [2]], [1, 1, 2], {"a": 10}, {"a": 1}, 1, excluded=[0])
    problem = replace(problem, end_rule=EndRule(1))
    assert local_search(problem, Plan({("protect", 1)})).plan == Plan({("protect", 1)})


def test_all_solver_allowances_count_actual_requests_and_return_best_measured_plan():
    solvers = (
        random_plan,
        greedy,
        partial(greedy_gain_per_cost, account="money"),
        partial(local_search, plan=Plan({("protect", 1)})),
        enumerate_plans,
    )
    for solver in solvers:
        for maximum in (1, 2, 3):
            problem = designation()
            evaluator = RecordingEvaluator(problem.evaluator)
            problem = replace(problem, evaluator=evaluator)
            before = len(evaluator.results)
            result = solver(problem, max_evaluations=maximum)
            measured = evaluator.results[before:]
            assert 1 <= result.evaluations <= maximum
            assert result.evaluations == len(measured)
            objectives = [problem.objective.evaluate(values, {}) for values in measured]
            assert result.score.objective == max(objectives)
            assert result.plan == result.score.plan
            assert result.score.state.balances["money"] >= 0
            assert math.isfinite(result.seconds)
            assert result.seconds >= 0
        for invalid in (0, -1, True, 1.5):
            with pytest.raises(ValueError, match="max_evaluations"):
                solver(problem, max_evaluations=invalid)
    evaluator.results.clear()
    assert len(list(iter_complete_scores(problem, max_evaluations=1))) == 1
    assert len(evaluator.results) == 1
    delivered = []
    result = enumerate_plans(problem, max_evaluations=1, on_plan=delivered.append)
    assert len(delivered) == 1
    assert result.score is delivered[0]
    # Exhaustion must retain an earlier best even when later moves lose value.
    decreasing = replace(problem, objective=Objective(terms=(Term("money", source="account"),)))
    for solver in (greedy, partial(greedy_gain_per_cost, account="money")):
        result = solver(decreasing, max_evaluations=3)
        assert result.plan == Plan()
        assert result.score.objective == 4
        assert result.evaluations == 3


def test_problem_cache_matches_uncached_scores_is_bounded_and_counts_solver_requests():
    problem = designation()
    evaluator = RecordingEvaluator(problem.evaluator)
    problem = replace(problem, evaluator=evaluator, cache_size=2)
    first = Plan({("protect", 1), ("protect", 2)})
    uncached = problem.score(first, use_cache=False)
    cached = problem.score(first)
    before = len(evaluator.results)
    repeated = problem.score(Plan(tuple(reversed(tuple(first.choices)))))
    assert len(evaluator.results) == before
    assert repeated.indicators is cached.indicators
    assert repeated.objective == uncached.objective
    assert repeated.indicators.values == uncached.indicators.values
    assert repeated.indicators.settings == uncached.indicators.settings
    assert repeated.state.balances == uncached.state.balances
    # Insertion of two more distinct plans evicts the first from a two-entry cache.
    problem.score(Plan({("protect", 1)}))
    problem.score(Plan({("protect", 2)}))
    before = len(evaluator.results)
    assert problem.score(first).objective == uncached.objective
    assert len(evaluator.results) == before + 1
    assert len(problem._indicator_cache) == 2
    before = len(evaluator.results)
    result = local_search(problem, first, max_evaluations=1)
    assert result.plan == first
    assert result.evaluations == 1
    assert len(evaluator.results) == before
    with pytest.raises(ValueError, match="unavailable"):
        problem.score(Plan({("protect", 0), ("protect", 1)}))
    assert len(evaluator.results) == before
    for invalid in (-1, True, 1.5):
        with pytest.raises(ValueError, match="cache_size"):
            replace(problem, cache_size=invalid)


def test_cache_keys_include_evaluator_settings_and_never_cross_problem_instances():
    problem = designation()
    evaluator = RecordingEvaluator(ReferenceEvaluator(Kernel(1, 0.5)))
    problem = replace(
        problem,
        landscape=connectivity_landscape([[1, 1, 1]], [[1, 1, 1]], 1),
        evaluator=evaluator,
        objective=Objective(),
        cache_size=2,
    )
    first = problem.score(Plan())
    assert len(evaluator.results) == 1
    evaluator.wrapped = ReferenceEvaluator(Kernel(2, 0.5))
    changed = problem.score(Plan())
    assert len(evaluator.results) == 2
    assert changed.objective != first.objective
    assert changed.indicators.settings["kernel_distance"] == 2
    assert changed.objective == problem.score(Plan(), use_cache=False).objective
    evaluator.wrapped = ReferenceEvaluator(Kernel(1, 0.5))
    before = len(evaluator.results)
    assert problem.score(Plan()).indicators is first.indicators
    assert len(evaluator.results) == before
    separate = replace(problem)
    assert len(evaluator.results) == before + 1
    assert separate._indicator_cache is not problem._indicator_cache


def test_common_rescoring_ignores_method_scores_and_bypasses_the_cache():
    problem = designation()
    evaluator = RecordingEvaluator(problem.evaluator)
    problem = replace(problem, evaluator=evaluator, cache_size=10)
    result = greedy_gain_per_cost(problem, "money")
    invented = replace(result, score=replace(result.score, objective=999))
    before = len(evaluator.results)
    rows = rescore_plans(problem, {"invented": invented, "external": result.plan, "empty": Plan()})
    assert len(evaluator.results) == before + 3
    assert [row["method"] for row in rows] == ["invented", "external", "empty"]
    for row in rows[:2]:
        assert row["plan"] == result.plan
        assert row["objective"] == pytest.approx(-1 / 6)
        assert row["indicators"] == {"habitat:a": 10}
        assert row["account_balances"] == {"money": 0}
        assert row["units"] == {"habitat:a": "amount"}
        assert row["domain_area"] == 3
        assert row["evaluator_settings"] == {"initially_protected_units": 0}
    assert rows[2]["objective"] == -1
    assert rows[2]["account_balances"] == {"money": 4}
