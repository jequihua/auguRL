"""The Gymnasium adapter preserves the core's plans, scores and rewards."""

from itertools import permutations

import gymnasium as gym
import numpy as np
import pytest

from augurl.core import Budget, Plan, Units
from augurl.families.connectivity import Kernel
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.objective import Objective, reward
from augurl.problem import EndRule, Problem, Score
from augurl.rl.env import AugurlEnv


def make_problem(limit=3, horizon=None, eligible=(0, 1, 2, 4), connectivity="PC", cache_size=0):
    landscape = connectivity_landscape([[1, 0, 0], [0, 0, 1]], [[1, 20, 20], [20, 20, 1]], 2)
    return Problem(
        landscape,
        Units(landscape.shape),
        {"restore": Restore(eligible, 1)},
        Budget({"selections": limit}),
        ReferenceEvaluator(Kernel(5, 0.5)),
        objective=Objective(connectivity),
        end_rule=EndRule(horizon),
        cache_size=cache_size,
    )


@pytest.mark.parametrize("connectivity", ["PC", "EC"])
def test_episode_matches_core_and_rewards_telescope(connectivity):
    problem = make_problem(connectivity=connectivity)
    env = AugurlEnv(problem)
    assert isinstance(env, gym.Env)
    assert isinstance(env.action_space, gym.spaces.Discrete)
    assert isinstance(env.observation_space, gym.spaces.Dict)
    assert env.actions == tuple(("restore", i) for i in range(6))
    assert env.account_names == ("selections",)
    for order in permutations((1, 2, 4)):
        obs, info = env.reset(seed=42)
        assert env.observation_space.contains(obs)
        assert info == {"problem_id": 0}
        np.testing.assert_array_equal(obs["action_mask"], [0, 1, 1, 0, 1, 0])
        np.testing.assert_array_equal(obs["unit_valid_mask"], np.ones(6))
        np.testing.assert_array_equal(obs["global"], [3, 3, problem.initial_score.objective])
        core_plan, previous, returns = Plan(), problem.initial_score.objective, []
        for count, action in enumerate(order, 1):
            core_plan = problem.apply(core_plan, ("restore", action))
            scored = problem.score(core_plan)
            obs, earned, terminated, truncated, info = env.step(np.int64(action))
            assert env.observation_space.contains(obs)
            assert info == {"problem_id": 0}
            assert env.plan == core_plan
            assert env.score.state.balances == scored.state.balances
            assert env.score.objective == scored.objective
            assert earned == reward(scored.objective, previous, problem.reward_scale)
            assert terminated == (count == 3)
            assert truncated is False
            np.testing.assert_array_equal(obs["raster"][0], scored.state.layers["habitat"])
            np.testing.assert_array_equal(obs["raster"][1], scored.state.layers["resistance"])
            np.testing.assert_array_equal(obs["raster"][2].ravel(), obs["action_mask"])
            np.testing.assert_array_equal(obs["global"], [3 - count, 3 - count, scored.objective])
            np.testing.assert_array_equal(obs["unit_valid_mask"], np.ones(6))
            previous = scored.objective
            returns.append(earned)
        expected = (previous - problem.initial_score.objective) / problem.reward_scale
        assert sum(returns) == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert env.scenario_episodes == {0: 6}
    assert not env.dropped_episodes


def test_invalid_actions_leave_the_plan_score_and_observation_unchanged():
    env = AugurlEnv(make_problem())
    with pytest.raises(RuntimeError, match="reset"):
        env.step(1)
    env.reset(seed=42)
    observation, *_ = env.step(np.asarray(1, dtype=np.int64))
    before = env.score
    for action in (0, 1, 3, 5, -1, 6, 1.0, True, np.bool_(False), np.asarray([2])):
        with pytest.raises(ValueError):
            env.step(action)
        assert env.score is before
        assert env.plan == before.plan
        unchanged = env._observation(env.problem, env.score)
        for key in observation:
            np.testing.assert_array_equal(unchanged[key], observation[key])
    # Returned arrays are copies, not mutable views into the core.
    observation["raster"].fill(999)
    assert env.score.state.layers["resistance"][0, 0] == 1


@pytest.mark.parametrize(
    "kwargs,steps_left,choices,ends",
    [
        ({"limit": 1, "eligible": (1, 2)}, (1, 0), (2, 0), True),
        ({"horizon": 1, "eligible": (1, 2)}, (1, 0), (2, 0), True),
        ({"eligible": (1,)}, (1, 0), (1, 0), True),
        ({"limit": 2}, (2, 1), (3, 2), False),
    ],
    ids=["budget", "horizon", "exhaustion", "choices_exceed_budget"],
)
@pytest.mark.parametrize("scoring", ["every_step", "end_only"])
def test_budget_horizon_and_exhaustion_control_steps_and_termination(
    kwargs,
    steps_left,
    choices,
    ends,
    scoring,
):
    env = AugurlEnv(make_problem(**kwargs), scoring=scoring)
    obs, _ = env.reset(seed=42)
    assert env.observation_space.contains(obs)
    assert obs["global"][-2] == steps_left[0]
    assert obs["action_mask"].sum() == choices[0]
    obs, _, terminated, truncated, _ = env.step(1)
    assert env.observation_space.contains(obs)
    assert terminated is ends
    assert truncated is False
    assert obs["global"][-2] == steps_left[1]
    assert obs["action_mask"].sum() == choices[1]
    if ends:
        before = env.score
        with pytest.raises(ValueError):
            env.step(2)
        assert env.score is before


def test_problem_selection_is_seeded_and_explicit_ids_take_precedence():
    family = {"first": make_problem(), "second": make_problem(limit=1)}
    left, right = AugurlEnv(family), AugurlEnv(family)
    for seed in (42, None, None, None, 42):
        left_obs, left_info = left.reset(seed=seed)
        right_obs, right_info = right.reset(seed=seed)
        assert left_info == right_info
        assert left.observation_space.contains(left_obs)
        for key in left_obs:
            np.testing.assert_array_equal(left_obs[key], right_obs[key])
    for problem_id in family:
        obs, info = left.reset(seed=42, options={"problem_id": problem_id})
        assert info == {"problem_id": problem_id}
        assert left.problem is family[problem_id]
        _, _, _, _, step_info = left.step(1)
        assert step_info == info
    for seed in (1, 12, 42, 81):
        _, first = left.reset(seed=seed)
        _, repeated = left.reset(seed=seed)
        assert first == repeated
    sequence = AugurlEnv(list(family.values()))
    _, info = sequence.reset(options={"problem_id": 1})
    assert info == {"problem_id": 1}
    with pytest.raises(ValueError, match="unknown problem ID"):
        left.reset(options={"problem_id": "missing"})


@pytest.mark.parametrize("kwargs", [{"limit": 0}, {"eligible": ()}, {"horizon": 0}])
def test_empty_problem_refuses_to_start_without_a_step(kwargs):
    problem = make_problem(**kwargs)
    env = AugurlEnv(problem)
    assert problem.initial_score.plan == Plan()
    with pytest.raises(ValueError, match="no available action"):
        env.reset(seed=42)
    assert env.score is None
    with pytest.raises(RuntimeError, match="reset"):
        env.step(1)


def test_input_family_shape_and_barrier_observations():
    landscape = connectivity_landscape([[1, 0, 0]], [[1, 1e40, np.nan]], 1)
    problem = Problem(
        landscape,
        Units(landscape.shape),
        {"restore": Restore({1}, 1)},
        Budget({"selections": 1}),
        ReferenceEvaluator(Kernel(5, 0.5)),
    )
    env = AugurlEnv(problem)
    for obs in (env.reset(seed=42)[0], env.step(1)[0]):
        assert env.observation_space.contains(obs)
        assert np.isfinite(obs["raster"]).all()
        assert obs["raster"][1, 0, 2] == 0
    with pytest.raises(ValueError, match="same grid shape"):
        AugurlEnv([make_problem(), problem])
    for bad in ({}, [], [object()]):
        with pytest.raises(ValueError, match="core Problem"):
            AugurlEnv(bad)


def test_failed_evaluation_leaves_the_episode_unchanged_and_close_delegates():
    class FailingEvaluator:
        provides = ("PC", "EC", "N")
        name = "failing"
        fail = False
        closed = 0

        def prepare(self, problem):
            pass

        def evaluate(self, state):
            if self.fail:
                raise RuntimeError("evaluation failed")
            return ReferenceEvaluator(Kernel(5, 0.5)).evaluate(state)

        def close(self):
            self.closed += 1

    template = make_problem()
    evaluator = FailingEvaluator()
    problem = Problem(template.landscape, template.units, template.interventions, template.budget, evaluator)
    env = AugurlEnv({"a": problem, "b": problem})
    env.reset(seed=42)
    before = env.score
    evaluator.fail = True
    with pytest.raises(RuntimeError, match="evaluation failed"):
        env.step(1)
    assert env.episode_score_requests == 1
    assert env.score is before
    assert env.plan == Plan()
    evaluator.fail = False
    env.step(1)
    assert env.episode_score_requests == 2
    assert env.plan == Plan({("restore", 1)})
    env.close()
    assert evaluator.closed == 1


@pytest.mark.parametrize("unit_features", [False, True])
def test_end_only_counts_evaluations_and_keeps_current_observations(monkeypatch, unit_features):
    problem = make_problem(cache_size=8)
    every_step = AugurlEnv(problem)
    every_step.reset()
    expected_return = sum(every_step.step(action)[1] for action in (1, 2, 4))
    final_score = every_step.score  # Also cache the final plan: end-only must still evaluate it.
    calls = []
    original_evaluate = ReferenceEvaluator.evaluate

    def counted_evaluate(evaluator, state):
        calls.append("full")
        return original_evaluate(evaluator, state)

    def unexpected_update(*args):
        calls.append("addition")
        raise AssertionError("end-only scoring must use one full evaluation")

    monkeypatch.setattr(ReferenceEvaluator, "evaluate", counted_evaluate)
    monkeypatch.setattr(ReferenceEvaluator, "evaluate_addition", unexpected_update)
    seen = []

    def features(problem, score):
        seen.append(score)
        return score.state.layers["habitat"].reshape(-1, 1), np.asarray(
            [score.state.balances["selections"], score.objective]
        )

    env = AugurlEnv(problem, scoring="end_only", feature_function=features if unit_features else None)
    env.reset()
    assert calls == []
    earned_rewards = []
    for count, action in enumerate((1, 2, 4), 1):
        obs, earned, done, truncated, _ = env.step(action)
        earned_rewards.append(earned)
        assert env.plan == Plan({("restore", item) for item in (1, 2, 4)[:count]})
        expected_state = problem.render(env.plan)
        np.testing.assert_array_equal(env.score.state.layers["habitat"], expected_state.layers["habitat"])
        np.testing.assert_array_equal(env.score.state.layers["resistance"], expected_state.layers["resistance"])
        assert env.score.state.balances == expected_state.balances
        assert obs["global"][0] == 3 - count
        assert obs["action_mask"].sum() == 3 - count
        assert done is (count == 3)
        assert truncated is False
        assert env.observation_space.contains(obs)
        if unit_features:
            assert seen[-1] is env.score
            np.testing.assert_array_equal(obs["units"][:, 0], expected_state.layers["habitat"].ravel())
        else:
            np.testing.assert_array_equal(obs["raster"][0], expected_state.layers["habitat"])
            np.testing.assert_array_equal(obs["raster"][1], expected_state.layers["resistance"])
        if count < 3:
            assert calls == []
            assert earned == 0.0
            assert env.score.indicators is problem.initial_score.indicators
            assert env.score.objective == problem.initial_score.objective
            assert obs["global"][-1] == problem.initial_score.objective
        else:
            assert calls == ["full"]
            assert env.score.objective == pytest.approx(final_score.objective, rel=1e-9)
            assert obs["global"][-1] == env.score.objective
    assert sum(earned_rewards) == pytest.approx(expected_return, rel=1e-9)


@pytest.mark.parametrize("unit_features", [False, True])
def test_observation_follows_a_plan_without_a_score_and_leaves_the_episode(monkeypatch, unit_features):
    problem = make_problem()

    def features(problem, score):
        return score.state.layers["habitat"].reshape(-1, 1), np.asarray(
            [score.state.balances["selections"], score.objective]
        )

    def same(left, right):
        assert left.keys() == right.keys()
        for key in left:
            np.testing.assert_array_equal(left[key], right[key])

    feature_function = features if unit_features else None
    stepped = AugurlEnv(problem, scoring="end_only", feature_function=feature_function)
    walked = AugurlEnv([make_problem(limit=1), problem], feature_function=feature_function)
    with pytest.raises(RuntimeError, match="before observation"):
        walked.observation()
    stepped.reset()
    first, _ = walked.reset(options={"problem_id": 1})
    same(walked.observation(), first)
    calls = []
    monkeypatch.setattr(ReferenceEvaluator, "evaluate", lambda *args: calls.append("full"))
    monkeypatch.setattr(ReferenceEvaluator, "evaluate_addition", lambda *args: calls.append("addition"))
    score = walked.score
    for action in (1, 2):
        # An end-only step before the last one moves the plan and the state and keeps the last objective.
        expected = stepped.step(action)[0]
        same(stepped.observation(), expected)
        plan = problem.apply(score.plan, walked.actions[action])
        score = Score(plan, problem.render(plan), score.indicators, score.objective)
        seen = walked.observation(score)
        same(seen, expected)
        assert walked.observation_space.contains(seen)
        seen["global"].fill(-1)
        seen["action_mask"].fill(1)
        same(walked.observation(score), expected)
    marked = Score(score.plan, score.state, score.indicators, score.objective + 1)
    assert walked.observation(marked)["global"][-1] == score.objective + 1
    assert calls == []
    assert walked.plan == Plan()
    assert walked.score is problem.initial_score
    assert walked.episode_score_requests == 0
    same(walked.observation(), first)


def test_raster_observations_lie_in_the_space_when_units_cover_part_of_the_grid():
    landscape = connectivity_landscape([[1, 0, 0], [0, 0, 1]], [[1, 20, 20], [20, 20, 1]], 2)
    units = Units(
        landscape.shape, ids=(7, 9), cells=np.asarray([1, 4]), fractions=np.ones(2), starts=np.asarray([0, 1, 2])
    )
    problem = Problem(
        landscape,
        units,
        {"restore": Restore((7, 9), 1)},
        Budget({"selections": 2}),
        ReferenceEvaluator(Kernel(5, 0.5)),
        objective=Objective("PC"),
        end_rule=EndRule(None),
    )
    env = AugurlEnv(problem)
    assert env.observation_space["action_mask"].shape == (2,)
    assert env.observation_space["unit_valid_mask"].shape == (2,)
    observation, _ = env.reset()
    assert env.observation_space.contains(observation)
    observation, *_ = env.step(0)
    assert env.observation_space.contains(observation)
    assert env.observation_space.contains(env.observation())
    np.testing.assert_array_equal(observation["unit_valid_mask"], np.ones(2))
    np.testing.assert_array_equal(observation["raster"][2], [[0, 0, 0], [0, 1, 0]])


def test_reset_scoring_override_is_only_for_one_episode():
    for default, override in (("every_step", "end_only"), ("end_only", "every_step")):
        env = AugurlEnv(make_problem(), scoring=default)
        env.reset(options={"scoring": override})
        assert (env.step(1)[1] == 0.0) is (override == "end_only")
        env.reset()
        assert (env.step(1)[1] == 0.0) is (default == "end_only")
        before = env.score
        with pytest.raises(ValueError, match="scoring"):
            env.reset(options={"scoring": "every_other_step"})
        assert env.score is before


@pytest.mark.parametrize("scoring", ["every_step", "end_only"])
def test_initial_objective_reward_scale_is_fixed_for_each_landscape(scoring):
    problems = {name: make_problem(connectivity=name) for name in ("PC", "EC")}
    env = AugurlEnv(problems, scoring=scoring, reward_scale="initial_objective")
    for name, problem in problems.items():
        env.reset(options={"problem_id": name})
        previous = problem.initial_score.objective
        earned_rewards = []
        for action in (1, 2, 4):
            earned = env.step(action)[1]
            assert earned == pytest.approx((env.score.objective - previous) / problem.initial_score.objective, rel=1e-9)
            earned_rewards.append(earned)
            previous = env.score.objective
        expected = (env.score.objective - problem.initial_score.objective) / problem.initial_score.objective
        assert sum(earned_rewards) == pytest.approx(expected, rel=1e-9)


def test_initial_objective_reward_scale_refuses_zero_before_an_episode():
    landscape = connectivity_landscape([[0, 0]], [[20, 20]], 1)
    problem = Problem(
        landscape,
        Units(landscape.shape),
        {"restore": Restore({1}, 1)},
        Budget({"selections": 1}),
        ReferenceEvaluator(Kernel(5, 0.5)),
    )
    assert problem.initial_score.objective == 0.0
    with pytest.raises(ValueError, match="positive empty-plan objective"):
        AugurlEnv(problem, reward_scale="initial_objective")
    env = AugurlEnv(problem)
    env.reset()
    assert env.step(1)[1] > 0.0
