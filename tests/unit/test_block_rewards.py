"""Connectivity and episode returns on cell restorations with block patches."""

from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from augurl.core import Budget, Plan, Units
from augurl.families.connectivity import ConnectivityRecipe
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.families.connectivity.reference import block_patches
from augurl.problem import Problem
from augurl.rl import train
from augurl.rl.env import AugurlEnv


def block_problem(habitat, *, budget, block_size, cutoff=0):
    landscape = connectivity_landscape(habitat, np.where(habitat, 1, 29), cell_size=10)
    recipe = ConnectivityRecipe(15, 0.5, patches="block", block_size=block_size, min_probability=cutoff)
    return Problem(
        landscape,
        Units(habitat.shape),
        {"restore": Restore(range(habitat.size), 1)},
        Budget({"selections": budget}),
        ReferenceEvaluator(recipe),
    )


def test_extending_one_of_two_block_patches():
    habitat = np.array([[1, 1, 0, 1, 1], [1, 1, 0, 1, 1], [0, 0, 0, 0, 0]], dtype=bool)
    problem = block_problem(habitat, budget=1, block_size=5)
    with closing(AugurlEnv(problem, reward_scale="initial_objective")) as env:
        env.reset()
        labels = block_patches(habitat, 5)
        assert np.unique(labels[labels > 0]).size == 2
        assert problem.initial_score.indicators.values["N"] == pytest.approx(400_000, rel=1e-12, abs=0)

        action = np.ravel_multi_index((2, 0), habitat.shape)
        _, earned, terminated, _, _ = env.step(action)
        assert terminated
        assert env.score.indicators.values["N"] == pytest.approx(510_000, rel=1e-12, abs=0)
        assert earned == pytest.approx(0.275, rel=1e-12, abs=0)


def test_episode_score_routes_and_scoring_seconds(monkeypatch):
    habitat = np.array([[1, 0, 0, 1]], dtype=bool)
    problem = block_problem(habitat, budget=2, block_size=2)
    clock = Mock(side_effect=[0, 0.5, 2, 2.25, 4, 4.125, 8, 8.5])
    monkeypatch.setattr(train, "time", SimpleNamespace(perf_counter=clock))
    with closing(train.ProblemEnv({"problem_factory": lambda: problem, "scoring": "every_step"})) as env:
        for scoring, failed, scores, seconds in (
            ("every_step", False, 2, 0.75),
            ("end_only", False, 1, 0.125),
            ("end_only", True, 1, 0.5),
        ):
            env.reset(options={"scoring": scoring})
            if failed:
                monkeypatch.setattr(ReferenceEvaluator, "evaluate", Mock(side_effect=RuntimeError("scoring failed")))
            _, _, terminated, truncated, _ = env.step(1)
            assert not terminated and not truncated
            _, _, terminated, truncated, info = env.step(2)
            assert terminated == (not failed)
            assert truncated == failed
            assert info["scores"] == scores
            assert info["score_routes"] == ({} if failed else {"reference": scores})
            assert info["scoring_seconds"] == seconds


@pytest.mark.parametrize("scoring", ["every_step", "end_only"])
@pytest.mark.parametrize("reward_scale", ["static", "initial_objective"])
def test_block_episode_return_matches_full_plan_gain(scoring, reward_scale):
    habitat = np.array([[1, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0]], dtype=bool)
    problem = block_problem(habitat, budget=3, block_size=3, cutoff=0.001)
    with closing(AugurlEnv(problem, scoring=scoring, reward_scale=reward_scale)) as env:
        observation, _ = env.reset()
        assert observation["action_mask"].sum() == 10
        initial = problem.initial_score.objective
        scale = problem.reward_scale if reward_scale == "static" else initial
        choices = (1, 2, 3)
        rewards = []
        for step, choice in enumerate(choices, start=1):
            _, earned, terminated, truncated, _ = env.step(choice)
            assert terminated == (step == len(choices))
            assert not truncated
            rewards.append(earned)

        plan = Plan({("restore", unit) for unit in choices})
        assert env.plan == plan
        final = problem.score(plan, use_cache=False).objective
        assert env.score.objective == pytest.approx(final, rel=1e-9, abs=0)
        assert sum(rewards) == pytest.approx((final - initial) / scale, rel=1e-9, abs=0)
