"""One-choice updates use the common API and retain full-score semantics."""

import math
import random
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from augurl.core import Budget, Plan, Units
from augurl.families.connectivity import (
    adapter,
    reference,
    training_recipe,
)
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import Restore, cell_capacity, connectivity_landscape
from augurl.problem import Problem
from augurl.solve import greedy, greedy_gain_per_cost, local_search


class _FullEvaluator:
    name, provides = "recording", ("PC", "EC", "N")

    def __init__(self):
        self.reference = ReferenceEvaluator(training_recipe(5, 0.5, min_probability=0.001))
        self.full_calls = 0
        self.update_calls = 0
        self.override = None

    @property
    def settings(self):
        return self.reference.settings

    def prepare(self, problem):
        self.reference.prepare(problem)

    def evaluate(self, state):
        self.full_calls += 1
        return self.reference.evaluate(state)

    def close(self):
        self.reference.close()


class _UpdatingEvaluator(_FullEvaluator):
    def evaluate_addition(self, before, previous, after):
        self.update_calls += 1
        return self.override if self.override is not None else self.reference.evaluate_addition(before, previous, after)


def _problem(evaluator=None, cache_size=0):
    landscape = connectivity_landscape([[1, 0, 0], [0, 0, 1]], [[1, 20, 20], [20, 20, 1]], 2)
    return Problem(
        landscape,
        Units(landscape.shape),
        {"restore": Restore({1, 2, 3, 4}, 1)},
        Budget({"selections": 3}),
        evaluator or _UpdatingEvaluator(),
        cache_size=cache_size,
    )


def _assert_same_score(actual, expected):
    for name in ("PC", "EC", "N"):
        assert actual.indicators.values[name] == pytest.approx(expected.indicators.values[name], rel=1e-9, abs=0)
        assert actual.indicators.error_bounds[name] == pytest.approx(
            expected.indicators.error_bounds[name], rel=1e-9, abs=0
        )
    assert actual.objective == pytest.approx(expected.objective, rel=1e-9, abs=0)
    assert actual.indicators.recipe == expected.indicators.recipe
    assert actual.indicators.domain_area == expected.indicators.domain_area
    assert actual.state.balances == expected.state.balances


def test_reach_selects_full_or_local_before_any_pair_sums(monkeypatch):
    calls = []
    native_full, native_local = adapter.connectivity, adapter.connectivity_change_in_window

    def full(*args, **kwargs):
        calls.append("full")
        return native_full(*args, **kwargs)

    def local(*args, **kwargs):
        calls.append("local")
        return native_local(*args, **kwargs)

    monkeypatch.setattr(adapter, "connectivity", full)
    monkeypatch.setattr(adapter, "connectivity_change_in_window", local)
    habitat = np.zeros((2, 21))
    habitat[0, [0, 10, 20]] = 1
    for distance, matrix, route, calculation in (
        (2, 20, "reference-local", "local"),
        (10, 20, "reference-local", "local"),
        (2, 1, "reference", "full"),
    ):
        landscape = connectivity_landscape(habitat, np.where(habitat, 1, matrix), 1)
        problem = Problem(
            landscape,
            Units(landscape.shape),
            {"restore": Restore({5}, 1)},
            Budget({"selections": 1}),
            ReferenceEvaluator(training_recipe(distance, 0.1, min_probability=0.001)),
        )
        try:
            calls.clear()
            plan = Plan({("restore", 5)})
            updated = problem.score(plan, previous=problem.initial_score)
            assert calls == [calculation]
            assert updated.indicators.route == route
            _assert_same_score(updated, problem.score(plan, use_cache=False))
        finally:
            problem.close()


def test_problem_predecessor_provenance_fallback_cache_and_fresh_scoring():
    problem = _problem()
    first_plan = Plan({("restore", 1)})
    first = problem.score(first_plan, previous=problem.initial_score)
    branch_plan = Plan({("restore", 2)})
    branch = problem.score(branch_plan, previous=problem.initial_score)
    assert problem.evaluator.update_calls == 2
    assert problem.evaluator.full_calls == 1
    _assert_same_score(first, problem.score(first_plan, use_cache=False))
    _assert_same_score(branch, problem.score(branch_plan, use_cache=False))
    foreign = _problem().initial_score
    for plan, previous, fresh in (
        (first_plan, foreign, False),
        (first_plan, replace(problem.initial_score), False),
        (first_plan, first, False),
        (branch_plan, first, False),
        (Plan({("restore", 1), ("restore", 2)}), problem.initial_score, False),
        (first_plan, problem.initial_score, True),
    ):
        before = problem.evaluator.full_calls
        scored = problem.score(plan, previous=previous, use_cache=not fresh)
        assert scored.indicators.route == "reference"
        assert problem.evaluator.full_calls == before + 1
        assert problem.evaluator.update_calls == 2

    # A mutable evaluator may change its settings; old results then need a full score.
    problem.evaluator.reference = ReferenceEvaluator(training_recipe(10, 0.5))
    stale = problem.score(first_plan, previous=problem.initial_score)
    assert stale.indicators.recipe["kernel_distance"] == 10
    assert stale.indicators.route == "reference"
    assert problem.evaluator.update_calls == 2

    cached = _problem(cache_size=2)
    updated = cached.score(first_plan, previous=cached.initial_score)
    hit = cached.score(first_plan, previous=cached.initial_score)
    assert hit.indicators is updated.indicators
    assert cached.evaluator.update_calls == 1
    assert cached.evaluator.full_calls == 1
    fresh = cached.score(first_plan, previous=cached.initial_score, use_cache=False)
    assert fresh.indicators is not hit.indicators
    assert cached.evaluator.update_calls == 1
    assert cached.evaluator.full_calls == 2
    _assert_same_score(fresh, updated)

    full_only = _problem(_FullEvaluator())
    result = full_only.score(first_plan, previous=full_only.initial_score)
    assert result.indicators.route == "reference"
    assert full_only.evaluator.full_calls == 2


def test_update_results_and_direct_recipe_grid_preconditions_are_checked():
    problem = _problem()
    plan = Plan({("restore", 1)})
    state = problem.render(plan)
    previous = problem.initial_score
    reference = problem.evaluator.reference
    for before, result, after, message in (
        (previous.state, replace(previous.indicators, recipe={}), state, "same recipe"),
        (previous.state, previous.indicators, replace(state, cell_size=4), "one grid"),
        (replace(previous.state, cell_size=4), previous.indicators, state, "one grid"),
    ):
        with pytest.raises(ValueError, match=message):
            reference.evaluate_addition(before, result, after)
    valid = reference.evaluate(state)
    problem.evaluator.override = SimpleNamespace(
        values={"PC": valid.values["PC"]}, units=valid.units, domain_area=valid.domain_area, route="broken", seconds=0
    )
    with pytest.raises(ValueError, match="missing indicators"):
        problem.score(plan, previous=previous)
    assert problem.evaluator.update_calls == 1
    assert problem.evaluator.full_calls == 1


def test_fractional_cell_area_rounding_allows_same_grid_updates():
    landscape = connectivity_landscape([[1, 0, 0, 0, 1]], [[1, 20, 20, 20, 1]], 0.1)
    for cutoff in (0, 0.001):
        problem = Problem(
            landscape,
            Units(landscape.shape),
            {"restore": Restore({1, 2, 3}, 1)},
            Budget({"selections": 2}),
            ReferenceEvaluator(training_recipe(5, 0.5, min_probability=cutoff)),
        )
        try:
            previous = problem.initial_score
            # The native full and rendered area formulas round differently.
            assert previous.indicators.domain_area != previous.state.domain_area
            for unit_id in (1, 2):
                plan = problem.apply(previous.plan, ("restore", unit_id))
                updated = problem.score(plan, previous=previous)
                full = problem.score(plan, use_cache=False)
                assert updated.indicators.route == "reference"
                for name in ("PC", "EC", "N"):
                    assert updated.indicators.values[name] == pytest.approx(
                        full.indicators.values[name], rel=1e-9, abs=0
                    )
                assert updated.indicators.domain_area == pytest.approx(full.indicators.domain_area, rel=1e-12, abs=0)
                previous = updated
            incompatible = replace(
                full.indicators,
                domain_area=2 * full.indicators.domain_area,
                values={**full.indicators.values, "PC": full.indicators.values["PC"] / 4},
            )
            with pytest.raises(ValueError, match="one grid and domain area"):
                problem.evaluator.evaluate_addition(full.state, incompatible, full.state)
        finally:
            problem.close()


def test_greedy_local_search_and_environment_receive_updates_through_problem():
    from augurl.rl.env import AugurlEnv

    for solve in (
        greedy,
        lambda p: greedy_gain_per_cost(p, "selections"),
        lambda p: local_search(p, Plan({("restore", 1)})),
    ):
        problem = _problem()
        result = solve(problem)
        assert problem.evaluator.update_calls > 0
        _assert_same_score(result.score, problem.score(result.plan, use_cache=False))
    problem = _problem()
    env = AugurlEnv(problem)
    try:
        env.reset(seed=42)
        env.step(env.actions.index(("restore", 1)))
        env.step(env.actions.index(("restore", 2)))
        assert problem.evaluator.full_calls == 1
        assert problem.evaluator.update_calls == 2
        _assert_same_score(env.score, problem.score(env.plan, use_cache=False))
    finally:
        env.close()


@pytest.fixture
def route_problem():
    habitat = np.zeros((2, 21))
    habitat[0, [0, 10, 20]] = 1
    grid = connectivity_landscape(habitat, np.where(habitat, 1, 20), 1)
    return Problem(
        grid,
        Units(grid.shape),
        {"restore": Restore({5}, 1)},
        Budget({"selections": 1}),
        ReferenceEvaluator(training_recipe(2, 0.1, min_probability=0.001)),
    )


def test_local_route_reuses_window_and_checks_each_state_once(route_problem, monkeypatch):
    _check_local_route(route_problem, monkeypatch)


def _check_local_route(problem, monkeypatch):
    try:
        evaluator = problem.evaluator
        previous = problem.initial_score
        before = previous.state
        action = random.Random(42).choice(sorted(problem.available_actions(previous.plan)))
        restored = problem.render(problem.apply(previous.plan, action))
        native_check = reference.check_capacity_resistance
        native_window = reference.change_window
        native_sum = reference.connectivity_change_in_window
        native_reach = reference.Kernel.reach

        def check_update(after, expected_searches):
            # The original standalone API still checks and finds its own window.
            change = reference.connectivity_change(
                cell_capacity(before),
                before.layers["resistance"],
                cell_capacity(after),
                after.layers["resistance"],
                evaluator.kernel,
                min_probability=0.001,
            )
            numerator = previous.indicators.values["N"] + change
            bound = 0.001 * float(cell_capacity(after).sum()) ** 2
            checked, windows, sums, cutoffs = [], [], [], []

            def check(capacity, resistance):
                checked.append((capacity, resistance))
                return native_check(capacity, resistance)

            def window(*args, **kwargs):
                found = native_window(*args, **kwargs)
                windows.append(found)
                return found

            def local_sum(*args, **kwargs):
                assert kwargs["window"] is windows[0]
                sums.append(kwargs["window"])
                return native_sum(*args, **kwargs)

            def reach(kernel, min_probability):
                cutoffs.append(min_probability)
                return native_reach(kernel, min_probability)

            with monkeypatch.context() as patch:
                patch.setattr(reference.Kernel, "reach", reach)
                for module in (adapter, reference):
                    patch.setattr(module, "check_capacity_resistance", check)
                    patch.setattr(module, "change_window", window)
                    patch.setattr(module, "connectivity_change_in_window", local_sum)
                actual = evaluator.evaluate_addition(before, previous.indicators, after)
            assert len(checked) == 2
            assert checked[0][0] is cell_capacity(before)
            assert checked[0][1] is before.layers["resistance"]
            assert checked[1][0] is cell_capacity(after)
            assert checked[1][1] is after.layers["resistance"]
            assert len(windows) == expected_searches
            assert len(sums) == expected_searches
            assert cutoffs == [0.001]
            assert actual.values["N"] == numerator
            assert actual.values["PC"] == numerator / after.domain_area**2
            assert actual.values["EC"] == math.sqrt(numerator)
            assert actual.error_bounds["N"] == bound
            assert actual.error_bounds["PC"] == bound / after.domain_area**2
            assert actual.error_bounds["EC"] == bound / (math.sqrt(numerator + bound) + math.sqrt(numerator))
            assert actual.domain_area == after.domain_area
            assert actual.units == {"PC": "1", "EC": "cell_size_unit^2", "N": "cell_size_unit^4"}
            assert actual.settings == {
                "kernel_distance": evaluator.kernel.d,
                "kernel_probability": evaluator.kernel.p,
                "min_probability": 0.001,
            }
            assert actual.recipe == evaluator.recipe.to_mapping()
            assert actual.route == "reference-local"
            assert actual.seconds >= 0

        for after, expected_searches in ((restored, 1), (before, 0)):
            check_update(after, expected_searches)
    finally:
        problem.close()
