import math
from contextlib import closing
from itertools import combinations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from problems import connectivity_problem

from augurl.core import Plan
from augurl.evaluate import Indicators
from augurl.families.designation.exact import solve_designation
from augurl.families.designation.problem import designation_problem
from augurl.objective import Objective, Term
from augurl.rl.env import AugurlEnv
from augurl.solve import enumerate_plans


@given(data=st.data(), scale_name=st.sampled_from(("initial_objective", "static")))
def test_episode_rewards_sum_to_scaled_plan_gain(data, scale_name):
    problem = connectivity_problem(data.draw, min_choices=1)
    initial = problem.score(Plan()).objective
    scale = initial if scale_name == "initial_objective" else problem.signal_references["PC"]
    assert scale > 0
    plan = Plan()
    rewards = []
    with closing(AugurlEnv(problem, reward_scale=scale_name)) as env:
        observation, _ = env.reset(seed=42)
        for _ in range(problem.budget.limits["selections"]):
            allowed = tuple(int(i) for i in np.flatnonzero(observation["action_mask"]))
            index = data.draw(st.sampled_from(allowed))
            plan = problem.apply(plan, env.actions[index])
            observation, earned, terminated, truncated, _ = env.step(index)
            rewards.append(earned)
            assert not truncated
            assert terminated == problem.is_complete(plan)
            if terminated:
                break
        assert terminated
        assert env.plan == plan
        gain = problem.score(plan, use_cache=False).objective - initial
        assert math.fsum(rewards) == pytest.approx(gain / scale, rel=1e-9, abs=0)


@given(st.data())
def test_weighted_signal_and_account_sum(data):
    value = data.draw(st.integers(-100, 100))
    balance = data.draw(st.integers(0, 100))
    weights = data.draw(st.tuples(st.integers(0, 8), st.integers(0, 8)))
    scales = data.draw(st.tuples(st.sampled_from((0.5, 1, 2, 4)), st.sampled_from((0.5, 1, 2, 4))))
    signs = data.draw(st.tuples(st.sampled_from((-1, 1)), st.sampled_from((-1, 1))))
    directions = {-1: "minimise", 1: "maximise"}
    objective = Objective(
        terms=(
            Term("quality", weight=weights[0], direction=directions[signs[0]], scale=scales[0]),
            Term("money", weight=weights[1], direction=directions[signs[1]], scale=scales[1], source="account"),
        )
    )
    reading = Indicators({"quality": value}, {"quality": "1"}, 1, "test", 0)
    expected = signs[0] * weights[0] * value / scales[0] + signs[1] * weights[1] * balance / scales[1]
    assert objective.evaluate(reading, {"money": balance}) == pytest.approx(expected, rel=1e-12, abs=0)


@given(st.data())
def test_designation_shortfall_and_integer_optimum(data):
    units = data.draw(st.integers(1, 8))
    features = data.draw(st.integers(1, 3))
    amounts = data.draw(
        st.lists(st.lists(st.integers(0, 6), min_size=features, max_size=features), min_size=units, max_size=units)
    )
    names = [f"f{i}" for i in range(features)]
    targets = {name: data.draw(st.integers(1, 12)) for name in names}
    weights = {name: data.draw(st.integers(1, 5)) for name in names}
    costs = data.draw(st.lists(st.integers(1, 4), min_size=units, max_size=units))
    budget = data.draw(st.integers(min(costs), min(sum(costs), 5)))
    problem = designation_problem(amounts, costs, targets, weights, budget)

    scores = {}
    for count in range(units + 1):
        for selected in combinations(range(units), count):
            if sum(costs[i] for i in selected) > budget:
                continue
            plan = Plan(("protect", i) for i in selected)
            value = problem.score(plan).objective
            shortfall = sum(
                weights[name] * max(0, targets[name] - sum(amounts[i][j] for i in selected)) / targets[name]
                for j, name in enumerate(names)
            ) / sum(weights.values())
            assert value == pytest.approx(-shortfall, rel=0, abs=1e-12)
            assert -1 <= value <= 0
            group = frozenset(selected)
            for unit in selected:
                assert value >= scores[group - {unit}]
            scores[group] = value

    best = max(scores.values())
    assert enumerate_plans(problem).score.objective == pytest.approx(best, abs=1e-9, rel=0)
    integer = solve_designation(problem)
    assert integer.status == 0
    assert -integer.objective == pytest.approx(best, abs=1e-9, rel=0)
    assert problem.score(integer.plan).objective == pytest.approx(best, abs=1e-9, rel=0)
