"""Availability belongs to one successful application of a choice."""

from dataclasses import replace

import numpy as np
import pytest

import augurl.problem as core
from augurl.core import Budget, Plan, Units
from augurl.families.connectivity import Kernel
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.features import RestorationFeatures
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.families.designation.features import designation_features, designation_plan_features
from augurl.families.designation.problem import designation_problem
from augurl.problem import EndRule, Problem
from augurl.rl.case_features import _CaseFeatures
from augurl.rl.case_table import PreparedTable
from augurl.rl.env import AugurlEnv
from augurl.rl.named import UnitFeatures
from augurl.rl.train import ProblemEnv


def _restoration(*, ids=(0, 1, 2, 3), eligible=None, problem_type=Problem, scorer=ReferenceEvaluator, **kwargs):
    landscape = connectivity_landscape([[1, 0, 0, 1]], [[1, 3, 5, 1]], 1)
    return problem_type(
        landscape,
        Units(landscape.shape, ids=ids),
        {"restore": Restore(ids[1:3] if eligible is None else eligible, 1)},
        Budget({"selections": 2}),
        scorer(Kernel(5, 0.5)),
        **kwargs,
    )


def _case(problem, table):
    initial = problem.initial_score
    gains = np.zeros(4)
    for action in problem.available_actions(initial.plan):
        singleton = problem.score(initial.plan.add(action))
        gains[action[1]] = (singleton.objective - initial.objective) / initial.objective
    return _CaseFeatures(
        problem.units.ids,
        initial.objective,
        tuple(gains),
        ("first_gain",),
        table=PreparedTable(np.arange(4)[:, None], "a" * 64, 2, 0, 0.0) if table else None,
    )


def _scans(monkeypatch):
    plans = []
    original = core.action_mask

    def counted(landscape, units, interventions, budget, plan, **kwargs):
        plans.append(plan)
        return original(landscape, units, interventions, budget, plan, **kwargs)

    monkeypatch.setattr(core, "action_mask", counted)
    return plans


@pytest.mark.parametrize("scoring", ["every_step", "end_only"])
@pytest.mark.parametrize(
    "route",
    ["designation", "plan", "named-designation", "named-plan", "restore", "named-restore", "case", "table", "raster"],
)
def test_one_scan_of_each_new_plan(monkeypatch, scoring, route):
    preset = route.removeprefix("named-")
    if preset in ("designation", "plan"):
        problem = designation_problem([[1], [2], [3], [4]], [1] * 4, {"a": 8}, {"a": 1}, 2)
        features = designation_features if preset == "designation" else designation_plan_features
    else:
        problem = _restoration()
        features = None
        if preset == "restore":
            features = RestorationFeatures()
        elif preset in ("case", "table"):
            features = _case(problem, preset == "table")
    if route.startswith("named-"):
        features = UnitFeatures(problem, features)
    env = AugurlEnv(problem, feature_function=features, scoring=scoring)
    env.reset()
    scans = _scans(monkeypatch)
    for step, index in enumerate((1, 2), 1):
        scans.clear()
        obs, earned, done, truncated, _ = env.step(index)
        assert len(scans) == 1
        assert scans[0] is env.plan
        assert done is (step == 2)
        assert not truncated
        assert env.episode_score_requests == (step if scoring == "every_step" else int(done))
        if scoring == "end_only" and not done:
            assert earned == 0
            assert env.score.indicators is problem.initial_score.indicators
        if features is not None:
            np.testing.assert_array_equal(obs["units"][:, 1], obs["action_mask"])
        if route in ("case", "table"):
            np.testing.assert_array_equal(obs["units"][:, 2], features.gains)
        if route == "table":
            np.testing.assert_array_equal(obs["units"][:, -1], np.arange(4))


def test_custom_completion_can_request_scoring_with_choices_left(monkeypatch):
    calls = []

    class Early(Problem):
        def is_complete(self, plan):
            calls.append(plan)
            return True

    problem = _restoration(problem_type=Early)
    env = AugurlEnv(problem, feature_function=RestorationFeatures(), scoring="end_only")
    env.reset()
    scans = _scans(monkeypatch)
    obs, _, done, _, _ = env.step(1)
    assert calls == [env.plan]
    assert scans == [env.plan] * 2
    assert env.episode_score_requests == 1
    assert not done
    assert obs["action_mask"][2] == 1


@pytest.mark.parametrize("switch", ["apply", "is_complete"])
def test_custom_step_follows_replacement_after_each_call(switch):
    completions = []

    class SwitchingProblem(Problem):
        def apply(self, plan, action):
            result = super().apply(plan, action)
            if switch == "apply":
                env.reset(options={"problem_id": 1})
            return result

        def is_complete(self, plan):
            completions.append(self)
            if switch == "is_complete":
                env.reset(options={"problem_id": 1})
            return False

    first = _restoration(problem_type=SwitchingProblem)
    second = replace(_restoration(), budget=Budget({"selections": 3}))
    env = AugurlEnv([first, second], scoring="end_only")
    env.reset(options={"problem_id": 0})
    obs, earned, done, _, info = env.step(1)
    assert completions == ([first] if switch == "is_complete" else [])
    assert env.problem is second
    assert info["problem_id"] == 1
    assert env.score.state.balances == {"selections": 2}
    assert obs["global"][0] == 2
    np.testing.assert_array_equal(obs["action_mask"], [0, 0, 1, 0])
    assert not done
    assert earned == 0
    assert env.episode_score_requests == 0


@pytest.mark.parametrize("custom", ["rule", "scorer"])
def test_nonstandard_components_retain_all_calls(monkeypatch, custom):
    calls = []

    class Counting(EndRule):
        def reached(self, plan):
            calls.append(plan)
            return super().reached(plan)

    class Derived(ReferenceEvaluator):
        pass

    problem = _restoration(end_rule=Counting()) if custom == "rule" else _restoration(scorer=Derived)
    env = AugurlEnv(problem, feature_function=UnitFeatures(problem, RestorationFeatures()), scoring="end_only")
    env.reset()
    scans = _scans(monkeypatch)
    calls.clear()
    env.step(1)
    assert scans == [env.plan] * 3
    if custom == "rule":
        # apply on the old plan, then completion, rendering, mask and preset.
        assert calls == [Plan()] + [env.plan] * 4


@pytest.mark.parametrize("derived", [False, True])
def test_custom_rows_cannot_supply_the_mask(monkeypatch, derived):
    seen = []

    class Misleading(RestorationFeatures if derived else object):
        __name__ = "designation_features"

        def __len__(self):
            return 0

        def __call__(self, problem, score):
            seen.append((problem, score))
            return np.zeros((4, 2)), np.zeros(1)

    problem = _restoration()
    env = AugurlEnv(problem, feature_function=Misleading(), scoring="end_only")
    env.reset()
    seen.clear()
    scans = _scans(monkeypatch)
    obs, _, done, _, _ = env.step(1)
    assert len(seen) == 1
    assert seen[0][0] is problem
    assert seen[0][1] is env.score
    assert scans == [env.plan] * 2
    assert not done
    np.testing.assert_array_equal(obs["units"][:, 1], 0)
    np.testing.assert_array_equal(obs["action_mask"], [0, 0, 1, 0])


def test_named_additions_observe_snapshots_and_failure_does_not_publish(monkeypatch):
    problem = _restoration()
    views = []
    buffer = np.empty(4)
    fail = False

    def column(view):
        views.append(view)
        assert not view.available.flags.writeable
        buffer[:] = view.available
        return view.ids, buffer

    def total(view):
        assert views[-1] is view
        buffer.fill(-1)
        if fail:
            raise RuntimeError("addition failed")
        return view.available.sum()

    features = UnitFeatures(
        problem, RestorationFeatures(), per_step=[("legal", column)], global_values=[("count", total)], definition="v1"
    )
    env = AugurlEnv(problem, feature_function=features, max_units=5)
    env.reset()
    scans = _scans(monkeypatch)
    obs = env.step(1)[0]
    before = env.score
    np.testing.assert_array_equal(obs["units"][:4, -1], [0, 0, 1, 0])
    np.testing.assert_array_equal(obs["unit_valid_mask"], [1, 1, 1, 1, 0])
    assert obs["global"][-1] == 1
    scans.clear()
    for action, error in [(4, "padded"), (1, "unavailable")]:
        with pytest.raises(ValueError, match=error):
            env.step(action)
        assert env.score is before
        assert env.episode_score_requests == 1
    assert scans == []
    fail = True
    with pytest.raises(RuntimeError, match="addition failed"):
        env.step(2)
    assert env.score is before
    assert not env._episode_done
    assert not env.scenario_episodes
    assert env.episode_score_requests == 2
    fail = False
    assert env.step(2)[2]
    assert env.episode_score_requests == 3
    assert scans == [env.plan, env.plan]
    assert scans[0] is not scans[1]
    np.testing.assert_array_equal(views[-3].available, [0, 0, 1, 0])
    assert not views[-1].available.any()


def test_addition_scans_independently_and_checks_recipe_when_warm(monkeypatch):
    problem = _restoration()
    plans = [Plan()]

    def count(view):
        return len(problem.available_actions(plans[-1]))

    features = UnitFeatures(problem, RestorationFeatures(), global_values=[("count", count)], definition="v1")
    env = AugurlEnv(problem, feature_function=features, scoring="end_only")
    env.reset()
    plans = _scans(monkeypatch)
    assert env.step(1)[0]["global"][-1] == 1
    assert len(plans) == 2
    assert plans[0] is plans[1] is env.plan
    features.columns = replace(features.columns, recipe=())
    with pytest.raises(ValueError, match="recipe differ"):
        env.step(2)


def test_warm_case_still_checks_width():
    problem = _restoration()
    features = _case(problem, True)
    env = AugurlEnv(problem, feature_function=features)
    env.reset()
    env.step(1)
    features.table = None
    with pytest.raises(ValueError, match="feature widths"):
        env.step(2)


def test_raster_termination_does_not_force_completion(monkeypatch):
    second = _restoration(ids=(0, 1, 9, 3))
    env = AugurlEnv([_restoration(), second], scoring="end_only")
    env.reset(options={"problem_id": 1})
    scans = _scans(monkeypatch)
    obs, earned, done, truncated, _ = env.step(1)
    assert scans == [env.plan]
    assert done and not truncated
    assert not obs["action_mask"].any()
    assert obs["raster"][-1, 0, 2] == 1
    assert second.available_actions(env.plan) == (("restore", 9),)
    assert earned == 0
    assert env.episode_score_requests == 0
    assert env.score.indicators is second.initial_score.indicators


@pytest.mark.parametrize("horizon", [None, 1])
def test_real_completion_bypasses_cached_score(monkeypatch, horizon):
    problem = _restoration(end_rule=EndRule(horizon), cache_size=2)
    if horizon is None:
        problem = replace(problem, budget=Budget({"selections": 1}))
    expected = problem.score(Plan([("restore", 1)]))
    env = AugurlEnv(problem, scoring="end_only")
    env.reset()
    scans = _scans(monkeypatch)
    obs, _, done, _, _ = env.step(1)
    assert scans == [env.plan]
    assert done and not obs["action_mask"].any()
    assert env.episode_score_requests == 1
    assert env.score.indicators is not expected.indicators
    assert env.score.objective == expected.objective


def test_replacement_and_standalone_observation_use_their_own_choices():
    first = _restoration()
    second = _restoration(eligible=(1,))
    env = AugurlEnv([first, second], feature_function=RestorationFeatures(), scoring="end_only")
    env.reset(options={"problem_id": 0})
    assert env.step(1)[0]["action_mask"][2] == 1
    other = first.score(Plan([("restore", 2)]))
    np.testing.assert_array_equal(env.observation(other)["action_mask"], [0, 1, 0, 0])
    initial, _ = env.reset(options={"problem_id": 1})
    np.testing.assert_array_equal(initial["action_mask"], [0, 1, 0, 0])
    assert env.step(1)[2]
    assert env.episode_score_requests == 1


def test_training_env_drops_later_failure_with_last_good_observation(monkeypatch):
    env = ProblemEnv(
        {"problem_factory": _restoration, "feature_function": RestorationFeatures(), "scoring": "end_only"}
    )
    env.reset()
    scans = _scans(monkeypatch)
    good = env.step(1)[0]
    before = env.score
    assert scans == [before.plan]

    def fail(self, state):
        raise ArithmeticError("scoring failed")

    monkeypatch.setattr(ReferenceEvaluator, "evaluate", fail)
    obs, earned, done, truncated, info = env.step(2)
    assert env.score is before
    assert np.isnan(earned)
    assert not done and truncated
    assert env.dropped_episodes[0] == 1
    assert info["scores"] == 1
    assert info["evaluation_error_type"] == "ArithmeticError"
    for key, values in good.items():
        np.testing.assert_array_equal(obs[key], values)
