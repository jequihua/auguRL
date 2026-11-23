"""All solvers use the problem, with an independently scored small corridor."""

import math
from itertools import combinations

import numpy as np

from augurl.core import Budget, Plan, Units
from augurl.families.connectivity import Kernel, connectivity
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.objective import Objective, Term
from augurl.problem import EndRule, Problem
from augurl.solve import enumerate_plans, greedy, iter_complete_scores, random_plan


class CountingEvaluator:
    name = "counting-reference"
    provides = ("PC", "EC", "N")

    def __init__(self):
        self.reference = ReferenceEvaluator(Kernel(10, 0.5))
        self.results = []

    def prepare(self, problem):
        self.reference.prepare(problem)

    def evaluate(self, state):
        result = self.reference.evaluate(state)
        self.results.append(result)
        return result

    def close(self):
        self.reference.close()


def corridor(end_rule=None):
    # Four bridge choices and two decoys give just C(6, 4) = 15 final plans.
    habitat = np.zeros((9, 16), dtype=bool)
    habitat[2:7, 1:6] = True
    habitat[2:7, 10:15] = True
    habitat[0, 2] = habitat[0, 11] = True
    bridge = [(4, column) for column in range(6, 10)]
    decoys = [(1, 2), (1, 11)]
    candidates = bridge + decoys
    landscape = connectivity_landscape(habitat, np.where(habitat, 1.0, 20.0), 1)
    units = Units(landscape.shape)
    instance = Problem(
        landscape,
        units,
        {"restore": Restore({units.unit_id(*cell) for cell in candidates}, 1)},
        Budget({"selections": 4}),
        CountingEvaluator(),
        end_rule=end_rule or EndRule(),
    )
    return instance, candidates, bridge, decoys


def test_corridor_enumeration_matches_independent_brute_force_and_greedy_takes_a_decoy():
    instance, candidates, bridge, decoys = corridor()
    # This oracle never renders a plan or calls Problem.score: it restores the
    # original arrays directly and invokes the established connectivity function.
    brute_scores = {}
    for cells in combinations(candidates, 4):
        habitat = instance.landscape.layers["habitat"].copy()
        for cell in cells:
            habitat[cell] = True
        direct = connectivity(habitat.astype(float), np.where(habitat, 1.0, 20.0), 1.0, Kernel(10, 0.5))
        plan = Plan({("restore", instance.units.unit_id(*cell)) for cell in cells})
        brute_scores[plan] = direct.pc
    best_plan = max(brute_scores, key=brute_scores.get)
    assert best_plan == Plan({("restore", instance.units.unit_id(*cell)) for cell in bridge})
    exact = enumerate_plans(instance)
    assert exact.plan == best_plan
    assert exact.score.objective == brute_scores[best_plan]
    assert exact.evaluations == 15

    one_step, _, _, _ = corridor(EndRule(max_actions=1))
    first = greedy(one_step)
    decoy_actions = {("restore", instance.units.unit_id(*cell)) for cell in decoys}
    assert len(first.plan.choices) == 1
    assert first.plan.choices <= decoy_actions
    greedy_result = greedy(instance)
    assert greedy_result.score.objective < exact.score.objective
    assert greedy_result.score.objective == brute_scores[greedy_result.plan]

    first_random = random_plan(instance, seed=42)
    repeated_random = random_plan(instance, seed=42)
    assert first_random.plan == repeated_random.plan
    assert first_random.score.objective == repeated_random.score.objective
    assert len(first_random.plan.choices) == 4
    assert first_random.score.state.balances == {"selections": 0}
    assert instance.is_complete(first_random.plan)


def test_solver_evaluation_counts_and_returned_scores_come_from_the_problem():
    for solver, expected_calls in ((random_plan, 1), (greedy, 19), (enumerate_plans, 15)):
        instance, _, _, _ = corridor()
        evaluator = instance.evaluator
        initial_calls = len(evaluator.results)
        result = solver(instance)
        assert result.evaluations == expected_calls
        assert len(evaluator.results) - initial_calls == expected_calls
        assert any(result.score.indicators is measured for measured in evaluator.results[initial_calls:])
        assert result.plan == result.score.plan
        assert result.score.objective == result.score.indicators.values["PC"]
        assert math.isfinite(result.seconds)
        assert result.seconds >= 0
        assert instance.is_complete(result.plan)


def test_enumeration_is_lazy_and_delivers_each_complete_set_once():
    instance, _, _, _ = corridor()
    evaluator = instance.evaluator
    initial_calls = len(evaluator.results)
    stream = iter_complete_scores(instance)
    assert len(evaluator.results) == initial_calls
    first = next(stream)
    assert len(evaluator.results) == initial_calls + 1
    assert instance.is_complete(first.plan)
    stream.close()

    delivered = []

    def receive(score):
        # Delivery occurs immediately after each evaluation, rather than after
        # buffering all plans in the solver. Retention here is the caller's choice.
        assert len(evaluator.results) == initial_calls + 2 + len(delivered)
        assert instance.is_complete(score.plan)
        delivered.append(score)

    result = enumerate_plans(instance, on_plan=receive)
    actions = sorted(instance.available_actions(Plan()))
    expected = [Plan(frozenset(choices)) for choices in combinations(actions, 4)]
    assert [score.plan for score in delivered] == expected
    assert len({score.plan for score in delivered}) == 15
    assert result.evaluations == 15
    assert result.score.objective == max(score.objective for score in delivered)
    assert any(result.score is score for score in delivered)


def test_ties_use_lowest_action_ids_and_zero_or_negative_gain_does_not_stop_greedy():
    landscape = connectivity_landscape([[0, 0, 0, 0]], [[20, 20, 20, 20]], 1)
    expected = Plan({("restore", 0), ("restore", 1)})
    for weight in (0.0, 1.0):
        instance = Problem(
            landscape,
            Units(landscape.shape),
            {"restore": Restore({0, 1, 2, 3}, 1)},
            Budget({"selections": 2}),
            CountingEvaluator(),
            objective=Objective(terms=(Term("selections", source="account", weight=weight),)),
        )
        greedy_result = greedy(instance)
        exact = enumerate_plans(instance)
        assert greedy_result.plan == expected
        assert exact.plan == expected
        assert greedy_result.evaluations == 8
        assert exact.evaluations == 6
        assert greedy_result.score.state.balances == {"selections": 0}
        assert greedy_result.score.objective == 0.0
        assert instance.initial_score.objective == 2.0 * weight


def test_all_solvers_respect_exhaustion_horizons_and_empty_problems():
    landscape = connectivity_landscape([[0, 0, 0]], [[20, 20, 20]], 1)
    cases = (
        (set(), 2, None, 0, 2, (1, 1, 1)),
        ({0, 1, 2}, 0, None, 0, 0, (1, 1, 1)),
        ({0, 1, 2}, 2, 0, 0, 2, (1, 1, 1)),
        ({0, 1}, 5, None, 2, 3, (1, 4, 1)),
        ({0, 1, 2}, 3, 1, 1, 2, (1, 4, 3)),
    )
    for eligible, budget, horizon, selected, remaining, counts in cases:
        instance = Problem(
            landscape,
            Units(landscape.shape),
            {"restore": Restore(eligible, 1)},
            Budget({"selections": budget}),
            CountingEvaluator(),
            end_rule=EndRule(horizon),
        )
        for solver, expected_calls in zip((random_plan, greedy, enumerate_plans), counts, strict=False):
            result = solver(instance)
            assert len(result.plan.choices) == selected
            assert result.score.state.balances == {"selections": remaining}
            assert result.evaluations == expected_calls
            assert instance.is_complete(result.plan)
            if not selected:
                assert result.plan == Plan()
                assert result.score.objective == instance.initial_score.objective
