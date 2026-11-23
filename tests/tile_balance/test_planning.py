"""Solve and score the same three tiles through the package's public APIs."""

from dataclasses import replace

import numpy as np
import pytest

from augurl.core import Plan
from augurl.evaluate import check_evaluator
from augurl.families.designation.habitat import HabitatEvaluator
from augurl.rl.env import AugurlEnv
from augurl.solve import enumerate_plans, greedy

from .family import SIGNAL, build_problem


def test_evaluator_repeats_and_updates_a_signed_balance():
    problem = build_problem()
    one_choice = Plan({("set_layers", 0)})
    check_evaluator(
        problem, (Plan(), one_choice), full_rel_tol=0, full_abs_tol=0, update_rel_tol=1e-9, update_abs_tol=0
    )
    assert problem.initial_score.indicators.values[SIGNAL] == 4
    assert problem.signal_references[SIGNAL] == 7
    reading = problem.score(one_choice).indicators
    assert reading.values[SIGNAL] == -1
    with pytest.raises(ValueError, match="whole number of points"):
        replace(reading, values={SIGNAL: -1.5})
    with pytest.raises(ValueError, match="whole number of points"):
        replace(reading, units={SIGNAL: "tiles"})


def test_enumeration_and_greedy_choose_the_best_pair_to_clear():
    problem = build_problem()
    best = enumerate_plans(problem)
    heuristic = greedy(problem)
    assert best.evaluations == 3
    assert best.plan == Plan({("set_layers", 1), ("set_layers", 2)})
    assert best.score.objective == 5
    assert best.score.objective >= heuristic.score.objective
    assert heuristic.score.objective == 5


@pytest.mark.parametrize(("mode", "scale"), [("static", 7), ("initial_objective", 4)])
def test_raster_episode_rewards_equal_the_scored_plan_gain(mode, scale):
    problem = build_problem()
    plan = Plan({("set_layers", 0), ("set_layers", 1)})
    gain = problem.score(plan).objective - problem.initial_score.objective
    assert gain == -2
    assert problem.initial_score.objective == 4
    assert problem.reward_scale == 7
    with AugurlEnv(problem, reward_scale=mode) as env:
        observation, _ = env.reset(seed=42)
        np.testing.assert_array_equal(observation["raster"], [[[2, 0, 2]], [[5, 3, 2]], [[1, 1, 1]]])
        rewards = []
        for tile in (0, 1):
            observation, reward, terminated, truncated, _ = env.step(env.actions.index(("set_layers", tile)))
            assert env.observation_space.contains(observation)
            assert terminated == (tile == 1)
            assert not truncated
            rewards.append(reward)
        assert env.plan == plan
        assert sum(rewards) == pytest.approx(gain / scale, rel=1e-9, abs=0)


def test_combined_producers_score_the_same_one_choice_plan():
    amounts = HabitatEvaluator([[2], [9], [5]], ("sample",), initially_protected={1})
    problem = build_problem(amounts)
    score = problem.score(Plan({("set_layers", 0)}))
    assert score.indicators.values == {SIGNAL: -1, "habitat:sample": 9}
    assert score.objective == -1
