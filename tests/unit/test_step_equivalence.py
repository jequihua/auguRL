"""Compare built-in steps to public calls that independently ask the core for choices."""

import json
from struct import pack
from unittest.mock import patch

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
from augurl.problem import Problem
from augurl.rl.case_features import load_case_features
from augurl.rl.case_settings import CaseTrainingSettings
from augurl.rl.case_table import FeatureTable, add_table
from augurl.rl.env import AugurlEnv
from augurl.rl.named import UnitFeatures


class _RasterControl(Problem):
    """Use ordinary completion and masking with the inherited public methods."""


def _control(preset):
    def features(problem, score):
        return preset(problem, score)

    return features


def _saved_case(problem, folder):
    settings = CaseTrainingSettings(
        case_folder=folder / "case",
        run_folder=folder,
        budget=3,
        distance=5,
        probability=0.5,
        cutoff=0,
        iterations=1,
        hours=1,
        feature_groups=("first_gain",),
        feature_table=FeatureTable(file="measure.csv", columns=("height",), definition="v1"),
    )
    initial = problem.initial_score
    ids = problem.units.ids
    actions = problem.available_actions(initial.plan)
    gains = [0.0] * len(ids)
    for action in actions:
        value = problem.score(initial.plan.add(action)).objective
        gains[problem.units.index(action[1])] = (value - initial.objective) / initial.objective
    record = dict(
        case_sha256="a" * 64,
        unit_ids=ids,
        empty_objective=initial.objective,
        gain_scale="relative_to_empty",
        gains=gains,
        scores=len(actions),
        processes=0,
        seconds=0.0,
    )
    add_table(settings, record, [[float(i + 10)] for i in ids])
    (folder / "first_gains.json").write_text(json.dumps(record), encoding="utf-8")
    return load_case_features(folder, settings.feature_groups, settings=settings)


def _environment(route, scoring, control, folder):
    if route in ("designation", "plan"):
        problem = designation_problem(
            [[1, 2], [4, 1], [1, 3], [2, 1], [1, 1], [3, 5]],
            [1] * 6,
            {"grass": 8, "wood": 9},
            {"grass": 1, "wood": 2},
            3,
            initially_protected=(0,),
        )
        preset = designation_features if route == "designation" else designation_plan_features
    else:
        landscape = connectivity_landscape([[1, 0, 0], [0, 0, 1]], [[1, 5, 6], [3, 2, 1]], 1)
        problem_type = _RasterControl if control and route == "raster" else Problem
        problem = problem_type(
            landscape,
            Units(landscape.shape),
            {"restore": Restore((1, 2, 3, 4), 1)},
            Budget({"selections": 3}),
            ReferenceEvaluator(Kernel(5, 0.5)),
        )
        if route == "raster":
            return AugurlEnv(problem, scoring=scoring)
        preset = RestorationFeatures() if route == "restore" else _saved_case(problem, folder)
    if route in ("plan", "restore"):
        preset = UnitFeatures(
            problem,
            preset,
            per_step=[("legal", lambda v: (v.ids, v.available.astype(float)))],
            global_values=[("choices", lambda v: v.available.sum())],
            definition="v1",
        )
    return AugurlEnv(problem, scoring=scoring, feature_function=_control(preset) if control else preset, max_units=8)


def _binary(values):
    return {key: pack("!d", value) for key, value in values.items()}


def _snapshot(env, obs):
    problem = env.problem
    legal = problem.available_actions(env.plan)
    n = len(env.actions)
    np.testing.assert_array_equal(obs["action_mask"][:n], [a in legal for a in env.actions])
    np.testing.assert_array_equal(obs["action_mask"][n:], 0)
    np.testing.assert_array_equal(obs["unit_valid_mask"][:n], 1)
    np.testing.assert_array_equal(obs["unit_valid_mask"][n:], 0)
    indicators = env.score.indicators
    return {
        "actions": env.actions,
        "legal": legal,
        "plan": env.plan.choices,
        "complete": problem.is_complete(env.plan),
        "requests": env.episode_score_requests,
        "observation": {k: (v.shape, v.dtype.str, v.tobytes()) for k, v in obs.items()},
        "objective": pack("!d", env.score.objective),
        "route": indicators.route,
        "values": _binary(indicators.values),
        "bounds": _binary(indicators.error_bounds),
        "area": pack("!d", indicators.domain_area),
    }


def _trajectory(env, indices, scoring, control):
    obs, _ = env.reset(seed=42)
    frames = [_snapshot(env, obs)]
    expected = Plan()
    scans = 1
    if control:
        scans += int(env.feature_function is not None) + int(scoring == "end_only")
    for step, index in enumerate(indices, 1):
        choice = env.actions[index]
        assert choice in frames[-1]["legal"]
        expected = env.problem.apply(expected, choice)
        previous = env.score.indicators
        with patch.object(core, "action_mask", wraps=core.action_mask) as spy:
            obs, reward, done, truncated, _ = env.step(index)
        assert spy.call_count == scans
        assert all(call.args[4] is env.plan for call in spy.call_args_list)
        assert env.plan == expected
        frame = _snapshot(env, obs)
        assert done == frame["complete"] == (step == len(indices))
        assert not truncated
        evaluated = env.score.indicators is not previous
        assert evaluated == (scoring == "every_step" or done)
        assert frame["requests"] == (step if scoring == "every_step" else int(done))
        if not evaluated:
            assert frame["values"] == frames[-1]["values"]
            assert frame["objective"] == frames[-1]["objective"]
            assert pack("!d", reward) == pack("!d", 0.0)
        frame.update(choice=choice, evaluated=evaluated, reward=pack("!d", reward), done=done, truncated=truncated)
        frames.append(frame)
    return frames


@pytest.mark.parametrize("route", ["designation", "plan", "restore", "case", "raster"])
@pytest.mark.parametrize("scoring", ["every_step", "end_only"])
def test_steps_match_independent_scans(tmp_path, route, scoring):
    indices = (4, 1, 2)
    reference = _trajectory(_environment(route, scoring, True, tmp_path), indices, scoring, True)
    actual = _trajectory(_environment(route, scoring, False, tmp_path), indices, scoring, False)
    names = {"habitat:grass", "habitat:wood"} if route in ("designation", "plan") else {"PC", "EC", "N"}
    assert reference[0]["values"].keys() == names
    for name in names:
        assert reference[0]["values"][name] != reference[-1]["values"][name]
    for observed, expected in zip(actual, reference, strict=True):
        assert observed == expected
