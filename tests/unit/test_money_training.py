import json
from contextlib import closing

import numpy as np
import pytest
from pydantic import ValidationError

from augurl.core import Budget, Units
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.features import RestorationFeatures
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.families.connectivity.recipe import training_recipe
from augurl.io.load import load_problem
from augurl.io.synthetic import write_synthetic_case
from augurl.problem import Problem
from augurl.rl.case_features import _CaseFeatures
from augurl.rl.case_settings import CaseTrainingSettings
from augurl.rl.env import AugurlEnv

RECIPE = training_recipe(6, 0.01, min_probability=0.001)
MONEY_COLUMN = [0.75, 100 / 1200, 250 / 1200, 250 / 1200]


@pytest.fixture
def settings_fields(tmp_path):
    return dict(case_folder=tmp_path / "case", run_folder=tmp_path / "run", distance=6, iterations=1, hours=1)


@pytest.mark.parametrize("budget", [2, {"money": 1200}, {"selections": 2}, {"selections": 2, "money": 1200.5}])
def test_settings_keep_budget_through_json(settings_fields, budget):
    settings = CaseTrainingSettings(**settings_fields, budget=budget)
    assert settings.budget == budget
    saved = json.loads(settings.model_dump_json())
    assert CaseTrainingSettings.model_validate(saved, strict=False) == settings


def test_settings_read_money_from_yaml(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text(
        "case_folder: case\nrun_folder: run\nbudget: {money: 1200}\ndistance: 6\niterations: 1\nhours: 1\n",
        encoding="utf-8",
    )
    assert CaseTrainingSettings.from_yaml(path).budget == {"money": 1200}


@pytest.mark.parametrize(
    "budget",
    [
        0,
        -1,
        True,
        1.5,
        "2",
        {},
        {"cost": 1},
        {"selections": 0},
        {"selections": 1.5},
        {"selections": True},
        {"money": 0},
        {"money": -1},
        {"money": float("inf")},
        {"money": float("nan")},
        {"money": True},
        {"money": "1200"},
        {"money": 1200, "other": 1},
    ],
)
def test_settings_refuse_invalid_budget(settings_fields, budget):
    with pytest.raises(ValidationError) as error:
        CaseTrainingSettings(**settings_fields, budget=budget)
    (detail,) = error.value.errors()
    assert detail["loc"] == ("budget",)
    assert detail["msg"].removeprefix("Value error, ") == (
        "budget must be a positive integer, or a mapping with a positive integer selections, "
        "a positive finite money, or both"
    )


@pytest.fixture
def case(tmp_path):
    return write_synthetic_case(tmp_path / "case", size=12, seed=2)


@pytest.mark.parametrize(
    ("budget", "initial_global", "next_global"),
    [
        ({"money": 1200}, [1.0, 0.0], [1100 / 1200, 0.25]),
        ({"selections": 2, "money": 1200}, [1.0, 1.0, 0.0], [1100 / 1200, 0.5, 0.25]),
    ],
)
def test_plan_features_scale_money_and_order_balances(case, budget, initial_global, next_global):
    with closing(load_problem(case, budget, RECIPE)) as problem:
        features = RestorationFeatures(groups=("plan",))
        initial = problem.initial_score
        rows, glob = features(problem, initial)
        assert rows.shape == (4, 3)
        np.testing.assert_array_equal(rows[:, -1], MONEY_COLUMN)
        np.testing.assert_array_equal(glob, initial_global)

        chosen = problem.apply(initial.plan, ("restore", 1))
        rows, glob = features(problem, problem.score(chosen))
        np.testing.assert_array_equal(rows[:, 1], [1, 0, 1, 1])
        np.testing.assert_array_equal(rows[:, -1], MONEY_COLUMN)
        np.testing.assert_array_equal(glob, next_global)


def test_selection_only_plan_features_keep_two_columns(case):
    with closing(load_problem(case, 2, RECIPE)) as problem:
        rows, glob = RestorationFeatures(groups=("plan",))(problem, problem.initial_score)
        assert rows.shape == (4, 2)
        np.testing.assert_array_equal(glob, [1.0, 0.0])


def _raster_problem(limits, costs, attributes=None):
    landscape = connectivity_landscape([[1, 0, 0]], [[1, 1, 1]], 1)
    units = Units(landscape.shape, attributes=attributes or {})
    return Problem(
        landscape, units, {"restore": Restore(units.ids, 1, costs=costs)}, Budget(limits), ReferenceEvaluator(RECIPE)
    )


@pytest.mark.parametrize(
    ("limits", "costs"),
    [({"money": 1200}, {"selections": 1}), ({"selections": 2}, {"selections": 2})],
)
def test_restore_features_refuse_incompatible_charges(limits, costs):
    with closing(_raster_problem(limits, costs)) as problem:
        with pytest.raises(ValueError) as error:
            RestorationFeatures(groups=("plan",)).prepare(problem)
        assert str(error.value) == (
            "restoration features need one restore that charges the budget's accounts: "
            "one selection a choice, money, or both"
        )


@pytest.mark.parametrize(
    ("costs", "attributes", "ids"),
    [
        ({"money": 900}, None, [0, 1, 2]),
        ({"money": "price"}, {"price": np.array([0.0, 1.0, 900.0])}, [2]),
    ],
)
def test_money_features_name_units_with_nonfinite_shares(costs, attributes, ids):
    with closing(_raster_problem({"money": 1e-306}, costs, attributes)) as problem:
        with pytest.raises(ValueError) as error:
            RestorationFeatures(groups=("plan",)).prepare(problem)
        assert str(error.value) == (
            f"budget in money 1e-306 is too small: the cost of IDs {ids} divided by it is not a finite number"
        )


def test_money_features_refuse_before_scoring_a_free_candidate(monkeypatch):
    attributes = {"price": np.array([0.0, 0.0, 900.0])}
    with closing(_raster_problem({"money": 1e-306}, {"money": "price"}, attributes)) as problem:
        assert problem.initial_score.objective > 0
        monkeypatch.setattr(Problem, "score", lambda *args, **kwargs: pytest.fail("a candidate was scored"))
        with pytest.raises(ValueError) as error:
            RestorationFeatures(groups=("plan", "first_gain")).prepare(problem)
        assert str(error.value) == (
            "budget in money 1e-306 is too small: the cost of IDs [2] divided by it is not a finite number"
        )


def test_case_features_show_candidate_id_and_scaled_cost(case):
    with closing(load_problem(case, {"money": 1200}, RECIPE)) as problem:
        initial = problem.initial_score
        features = _CaseFeatures(problem.units.ids, initial.objective, None, ("attributes",))
        rows, _ = features(problem, initial)
        assert rows.shape == (4, 4)
        np.testing.assert_array_equal(rows[:, 2], problem.units.attributes["id"])
        np.testing.assert_array_equal(rows[:, 3], MONEY_COLUMN)


def test_money_episode_ends_when_remaining_choices_cost_too_much(case):
    problem = load_problem(case, {"money": 1200}, RECIPE)
    with closing(AugurlEnv(problem, feature_function=RestorationFeatures(groups=("plan",)))) as env:
        obs, _ = env.reset()
        np.testing.assert_array_equal(obs["action_mask"], [1, 1, 1, 1])
        obs, _, terminated, _, _ = env.step(1)
        assert not terminated
        np.testing.assert_array_equal(obs["action_mask"], [1, 0, 1, 1])
        obs, _, terminated, truncated, _ = env.step(0)
        assert terminated
        assert not truncated
        assert env.score.state.balances == {"money": 200}
        np.testing.assert_array_equal(obs["action_mask"], [0, 0, 0, 0])


def test_money_only_raster_steps_count_available_choices():
    problem = _raster_problem({"money": 1200}, {"money": 250})
    with closing(AugurlEnv(problem)) as env:
        obs, _ = env.reset()
        assert obs["action_mask"].sum() == 2
        assert obs["global"][-2] == 2
