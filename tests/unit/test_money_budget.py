from contextlib import closing

import numpy as np
import pytest
import rasterio
import shapefile
from rasterio import Affine

from augurl.core import Plan
from augurl.families.connectivity.recipe import training_recipe
from augurl.io.load import CaseIdentity, load_problem
from augurl.io.synthetic import write_synthetic_case
from augurl.solve import enumerate_plans, greedy, greedy_gain_per_cost

RECIPE = training_recipe(6, 0.01, min_probability=0.001)


@pytest.fixture
def case(tmp_path):
    return write_synthetic_case(tmp_path / "case", size=12, seed=2)


@pytest.fixture
def money_problem(case):
    with closing(load_problem(case, {"money": 1200}, RECIPE)) as problem:
        yield problem


def test_synthetic_cost_raster_matches_the_grid_and_seed(case, tmp_path):
    repeat = write_synthetic_case(tmp_path / "repeat", size=12, seed=2)
    with (
        rasterio.open(case / "case_habitat.tif") as habitat,
        rasterio.open(case / "case_cost.tif") as cost,
        rasterio.open(repeat / "repeat_cost.tif") as repeated_cost,
    ):
        assert cost.shape == habitat.shape
        assert cost.transform == habitat.transform
        assert cost.crs == habitat.crs
        assert cost.count == 1
        assert cost.dtypes == ("uint16",)
        assert cost.nodata is None
        costs = cost.read(1)
        values, counts = np.unique(costs, return_counts=True)
        np.testing.assert_array_equal(values, [100, 250, 900])
        np.testing.assert_array_equal(counts, [44, 56, 44])
        np.testing.assert_array_equal(costs, repeated_cost.read(1))


def test_money_budget_charges_each_unit_and_updates_the_balance(money_problem):
    problem = money_problem
    costs = problem.units.attributes["restoration_cost"]
    assert costs.dtype == np.float64
    np.testing.assert_array_equal(costs, [900.0, 100.0, 250.0, 250.0])
    assert tuple(problem.landscape.layers) == ("habitat", "resistance")
    assert problem.interventions["restore"].costs == {"money": "restoration_cost"}
    assert problem.budget.limits == {"money": 1200}
    plan = problem.apply(Plan(), ("restore", 1))
    assert sorted(problem.available_actions(plan)) == [("restore", 0), ("restore", 2), ("restore", 3)]
    assert problem.render(plan).balances == {"money": 1100}


@pytest.mark.parametrize(
    ("budget", "ids"),
    [({"money": 1e-306}, [0, 2, 3]), ({"money": 3e-306}, [0]), ({"money": 1e-306, "selections": 2}, [0, 2, 3])],
)
def test_money_budget_too_small_for_costs_names_the_candidates(case, budget, ids):
    with pytest.raises(ValueError) as error:
        load_problem(case, budget, RECIPE)
    assert str(error.value) == (
        f"budget in money {budget['money']!r} is too small: the cost of IDs {ids} divided by it is not a finite number"
    )


def test_small_money_budget_with_finite_shares_loads(case):
    with closing(load_problem(case, {"money": 1e-305}, RECIPE)) as problem:
        np.testing.assert_array_equal(problem.units.attributes["restoration_cost"], [900, 100, 250, 250])


def _write_candidate_and_cost(case, corners, cost):
    path = case / "case_candidates.shp"
    ring = [*corners, corners[0]]
    with shapefile.Writer(str(path), shapeType=shapefile.POLYGON) as writer:
        writer.field("id", "N", decimal=0)
        writer.poly([ring])
        writer.record(7)
    path = case / "case_cost.tif"
    with rasterio.open(path) as source:
        profile = source.profile
        costs = np.full(source.shape, cost, dtype=np.float64)
    profile.update(dtype=costs.dtype)
    with rasterio.open(path, "w", **profile) as target:
        target.write(costs, 1)


def test_cost_sum_too_large_for_a_float_names_the_candidate(case):
    _write_candidate_and_cost(case, [(0, 12), (12, 12), (12, 0), (0, 0)], 1e308)
    with pytest.raises(ValueError) as error:
        load_problem(case, {"money": 1200}, RECIPE)
    assert str(error.value) == "cost: the sum of costs in cells to restore is too large for a float for IDs [7]"


def test_large_finite_cost_sum_loads(case):
    _write_candidate_and_cost(case, [(0, 12), (2, 12), (2, 11), (0, 11)], 8.9e307)
    with closing(load_problem(case, {"money": 1200}, RECIPE)) as problem:
        np.testing.assert_array_equal(problem.units.attributes["restoration_cost"], [2 * 8.9e307])


@pytest.mark.parametrize(
    ("solver", "args", "expected_ids"),
    [(greedy_gain_per_cost, ("money",), [1, 2, 3]), (enumerate_plans, (), [1, 2, 3]), (greedy, (), [0, 3])],
)
def test_solver_choices_with_money(money_problem, solver, args, expected_ids):
    result = solver(money_problem, *args)
    assert sorted(unit_id for _, unit_id in result.plan.choices) == expected_ids


def test_combined_budget_charges_money_and_limits_selections(case):
    with closing(load_problem(case, {"money": 1200, "selections": 2}, RECIPE)) as problem:
        assert problem.interventions["restore"].costs == {"money": "restoration_cost", "selections": 1}
        assert problem.budget.limits == {"money": 1200, "selections": 2}
        assert len(enumerate_plans(problem).plan.choices) == 2


def test_selection_budgets_share_an_identity_and_ignore_the_cost_raster(case):
    money_identity = CaseIdentity()
    with closing(load_problem(case, {"money": 1200}, RECIPE, case_identity=money_identity)):
        assert money_identity.sha256 is not None
    selection_hashes = []
    for with_cost in (True, False):
        if not with_cost:
            (case / "case_cost.tif").unlink()
        for budget in (2, {"selections": 2}):
            identity = CaseIdentity()
            with closing(load_problem(case, budget, RECIPE, case_identity=identity)) as problem:
                assert tuple(problem.landscape.layers) == ("habitat", "resistance")
                assert problem.interventions["restore"].costs == {"selections": 1}
                assert problem.budget.limits == {"selections": 2}
                assert identity.sha256 is not None
                selection_hashes.append(identity.sha256)
    assert len(set(selection_hashes)) == 1
    assert selection_hashes[0] != money_identity.sha256


@pytest.mark.parametrize(
    ("budget", "message"),
    [
        ({}, "budget must name selections, money or both"),
        ({"cost": 1}, "budget must name selections, money or both"),
        ({"selections": 1.5}, "budget in selections must be a nonnegative integer"),
        ({"selections": True}, "budget in selections must be a nonnegative integer"),
        ({"money": -1}, "budget in money must be finite and nonnegative"),
        ({"money": 10**309}, "budget in money must be finite and nonnegative"),
        ({"money": -(10**309)}, "budget in money must be finite and nonnegative"),
        ({"money": float("inf")}, "budget in money must be finite and nonnegative"),
        ({"money": True}, "budget in money must be finite and nonnegative"),
        ({"money": "1200"}, "budget in money must be finite and nonnegative"),
    ],
)
def test_invalid_budget_is_refused_before_loading(tmp_path, budget, message):
    with pytest.raises(ValueError) as error:
        load_problem(tmp_path, budget)
    assert str(error.value) == message


def test_money_requires_the_cost_raster_before_the_recipe(case):
    (case / "case_cost.tif").unlink()
    with pytest.raises(ValueError) as error:
        load_problem(case, {"money": 1200})
    assert str(error.value) == "cost: a budget in money needs case_cost.tif"


def test_money_refuses_a_cost_raster_on_another_grid(case):
    with rasterio.open(case / "case_cost.tif", "r+") as cost:
        cost.transform = Affine(1, 0, 1, 0, -1, 12)
    with pytest.raises(ValueError) as error:
        load_problem(case, {"money": 1200}, RECIPE)
    assert str(error.value) == "cost: layer must share the habitat grid and CRS"


@pytest.fixture
def candidate_cell(case):
    with closing(load_problem(case, 2, RECIPE)) as problem:
        return problem.units.cell(2)


def _write_cost(case, cell, value, nodata=None):
    path = case / "case_cost.tif"
    with rasterio.open(path) as source:
        costs = source.read(1).astype("int16")
        profile = source.profile
    costs[cell] = value
    profile.update(dtype=costs.dtype, nodata=nodata)
    with rasterio.open(path, "w", **profile) as target:
        target.write(costs, 1)


@pytest.mark.parametrize(("value", "nodata"), [(0, 0), (-1, None)], ids=["missing", "negative"])
def test_invalid_cost_names_the_candidate_to_restore(case, candidate_cell, value, nodata):
    _write_cost(case, candidate_cell, value, nodata)
    with pytest.raises(ValueError) as error:
        load_problem(case, {"money": 1200}, RECIPE)
    assert str(error.value) == "cost: missing, negative or non-finite costs in cells to restore for IDs [2]"


def test_negative_cost_on_existing_habitat_is_ignored(case, candidate_cell):
    with rasterio.open(case / "case_habitat.tif", "r+") as target:
        habitat = target.read(1)
        habitat[candidate_cell] = 1
        target.write(habitat, 1)
    _write_cost(case, candidate_cell, -1)
    with closing(load_problem(case, {"money": 1200}, RECIPE)) as problem:
        costs = problem.units.attributes["restoration_cost"]
        np.testing.assert_array_equal(costs, [900.0, 100.0, 0.0, 250.0])
