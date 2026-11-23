"""Known polygon features, runner transport and one real random episode."""

import numpy as np
import pytest
from ray import cloudpickle

from augurl.core import Budget, Plan, Protect, Units
from augurl.evaluate import Indicators
from augurl.families.connectivity.features import RestorationFeatures
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.families.connectivity.recipe import training_recipe
from augurl.objective import Objective, Term
from augurl.problem import Problem, Score
from augurl.rl.env import AugurlEnv


class CountHabitat:
    provides = ("habitat",)
    recipe = training_recipe(4, 0.5, min_probability=0.5)

    def __init__(self):
        self.calls = 0

    def prepare(self, problem):
        pass

    def evaluate(self, state):
        self.calls += 1
        return Indicators(
            {"habitat": int(state.layers["habitat"].sum())}, {"habitat": "cells"}, state.domain_area, "hand-count", 0
        )

    def close(self):
        pass


class Replant(Restore):
    name = "replant"


def polygon_problem(order=(0, 1, 2, 3), intervention_type=Restore):
    ids = np.array([99, 7, 42, 13])[list(order)]
    cells = ([1, 2], [3, 4], [6, 7, 8], [5])
    fractions = ([0.5, 1], [1, 0.25], [1, 1, 1], [1])
    units = Units(
        (1, 9),
        ids=tuple(ids),
        cells=np.concatenate([cells[i] for i in order]),
        fractions=np.concatenate([fractions[i] for i in order]),
        starts=np.r_[0, np.cumsum([len(cells[i]) for i in order])],
        attributes={"quality": np.array([4, 2, -1, 8])[list(order)], "unused": np.array([50, 60, 70, 80])[list(order)]},
    )
    return Problem(
        connectivity_landscape([[1, 0, 0, 0, 0, 0, 0, 0, 1]], [[1, 2, 4, 1, 1, np.nan, 1, 1, 1]], 10),
        units,
        {intervention_type.name: intervention_type({99, 7, 42}, 1)},
        Budget({"selections": 2}),
        CountHabitat(),
        Objective(terms=(Term("habitat"),)),
    )


def test_supplied_first_gains_match_computed_rows_and_refuse_wrong_problem_or_length():
    problem, other = polygon_problem(), polygon_problem()
    try:
        computed = RestorationFeatures(neighborhood_metric="grid")
        expected, glob = computed(problem, problem.initial_score)
        supplied = RestorationFeatures(neighborhood_metric="grid")
        supplied.supply_first_gains(problem, expected[:, -1])
        calls = problem.evaluator.calls
        actual, actual_glob = supplied(problem, problem.initial_score)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual_glob, glob)
        assert supplied.prepare(problem).evaluations == 0
        assert problem.evaluator.calls == calls
        with pytest.raises(ValueError, match="another problem"):
            supplied.prepare(other)
        for values in ([0, 1, 2], [[0], [1], [2], [3]], [0, 1, 2, np.nan]):
            with pytest.raises(ValueError, match="one finite value per unit"):
                RestorationFeatures().supply_first_gains(problem, values)
    finally:
        problem.close()
        other.close()


def test_grid_neighborhood_option_exposes_plan_context_and_keeps_barriers_and_defaults():
    landscape = connectivity_landscape([[1, 0, 0, 0, 0, 0, 1]], [[1, 800, 800, 800, np.nan, 800, 1]], 10)
    units = Units(landscape.shape, ids=(99, 7, 42), cells=[1, 2, 5], fractions=[1, 1, 1], starts=[0, 1, 2, 3])
    problem = Problem(
        landscape,
        units,
        {"restore": Restore(units.ids, 1)},
        Budget({"selections": 2}),
        CountHabitat(),
        Objective(terms=(Term("habitat"),)),
    )
    original = landscape.layers["resistance"].copy()
    default, grid = RestorationFeatures(), RestorationFeatures(neighborhood_metric="grid")
    try:
        initial = problem.initial_score
        cost_rows, cost_global = default(problem, initial)
        grid_rows, grid_global = grid(problem, initial)
        assert default.neighborhood_metric == "starting_cost"
        np.testing.assert_array_equal(cost_rows[:, 5:11], 0)
        np.testing.assert_array_equal(grid_rows[:, 5:8], [[1, 1, 1], [0, 1, 1], [1, 1, 1]])
        np.testing.assert_array_equal(grid_rows[:, 8:11], 0)
        np.testing.assert_array_equal(grid_rows[:, :5], cost_rows[:, :5])
        np.testing.assert_array_equal(grid_rows[:, 11:], cost_rows[:, 11:])
        np.testing.assert_array_equal(grid_global, cost_global)
        prepared = grid.prepare(problem)
        assert prepared.evaluations == 3
        assert prepared.distances == (1, 2, 4)
        calls = problem.evaluator.calls
        plan = problem.apply(Plan(), ("restore", 99))
        score = Score(plan, problem.render(plan), None, float("nan"))
        rows, glob = grid(problem, score)
        np.testing.assert_array_equal(rows[:, 8:11], [[0, 0, 0], [1, 1, 1], [0, 0, 0]])
        assert grid.prepare(problem) is prepared
        assert problem.evaluator.calls == calls
        np.testing.assert_array_equal(landscape.layers["resistance"], original)
        np.testing.assert_array_equal(glob, [0.5, 1 / 3])
    finally:
        problem.close()


def test_grid_neighborhood_preserves_eight_neighbor_diagonal_lengths():
    landscape = connectivity_landscape([[0, 0], [0, 1]], [[800, 800], [800, 1]], 100)
    units = Units(landscape.shape, ids=(9,), cells=[0], fractions=[1], starts=[0, 1])
    problem = Problem(
        landscape,
        units,
        {"restore": Restore({9}, 1)},
        Budget({"selections": 1}),
        CountHabitat(),
        Objective(terms=(Term("habitat"),)),
    )
    try:
        features = RestorationFeatures(groups=("surroundings",), neighborhood_metric="grid")
        rows, _ = features(problem, problem.initial_score)
        # The diagonal habitat is sqrt(2) raster steps away, independent of cell_size.
        np.testing.assert_array_equal(rows[0, 2:], [0, 1, 1])
        assert features.prepare(problem).evaluations == 0
    finally:
        problem.close()


@pytest.mark.parametrize("intervention_type", [Restore, Replant])
def test_every_feature_group_has_hand_counted_values_and_can_be_left_out(intervention_type):
    problem = polygon_problem(intervention_type=intervention_type)
    plan = problem.apply(Plan(), (intervention_type.name, 99))
    # Deliberately stale indicators and an unusable objective: features need
    # only the plan and render of the current state, as in end-only scoring.
    score = Score(plan, problem.render(plan), None, float("nan"))
    expected = {
        "geometry": [[2, 0, 3], [1, 0, 1], [2, 1 / 3, 1], [1, 0, 0]],
        "surroundings": [[0, 1, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
        "plan_surroundings": [[0, 0, 0], [0, 0, 1], [0, 0, 0], [0, 0, 0]],
        "first_gain": [[1], [0.5], [1], [0]],
        "attributes": [[4], [2], [-1], [8]],
    }
    groups = RestorationFeatures.GROUPS
    cases = [
        (),
        ("plan",),
        *[(name,) for name in groups],
        groups,
        *[tuple(name for name in groups if name != omitted) for omitted in groups],
    ]
    for enabled in cases:
        features = RestorationFeatures(groups=enabled, attributes=("quality",))
        before = problem.evaluator.calls
        rows, glob = features(problem, score)
        np.testing.assert_array_equal(rows[:, 0], [1, 0, 0, 0], err_msg=str(enabled))
        np.testing.assert_array_equal(rows[:, 1], [0, 1, 1, 0], err_msg=str(enabled))
        np.testing.assert_array_equal(glob, [0.5, 0.25])
        column = 2
        for name, values in expected.items():
            if name in enabled:
                width = len(values[0])
                np.testing.assert_array_equal(rows[:, column : column + width], values, err_msg=f"{enabled}: {name}")
                column += width
        assert rows.shape == (4, column)
        prepared = features.prepare(problem)
        assert prepared.evaluations == (3 if "first_gain" in enabled else 0)
        assert problem.evaluator.calls - before == prepared.evaluations
        if set(enabled) & {"surroundings", "plan_surroundings"}:
            assert prepared.distances == (1, 2, 4)
    # Columns in the file do not silently enter the default observation.
    assert RestorationFeatures()(problem, score)[0].shape == (4, 12)
    problem.close()


def test_rows_ignore_unit_order_scoring_schedule_and_survive_ray_transport(monkeypatch):
    permutation = [2, 0, 3, 1]
    original, reordered = polygon_problem(), polygon_problem(permutation)
    features = RestorationFeatures(attributes=("quality",))
    envs = [
        AugurlEnv(original, feature_function=features, reward_scale="initial_objective"),
        AugurlEnv(reordered, feature_function=features, scoring="end_only", reward_scale="initial_objective"),
    ]
    left, _ = envs[0].reset(seed=42)
    right, _ = envs[1].reset(seed=42)
    for unit_id in (None, 99, 7):
        if unit_id is not None:
            left, _, done, _, _ = envs[0].step(original.units.index(unit_id))
            right, _, other_done, _, _ = envs[1].step(reordered.units.index(unit_id))
            assert done == other_done == (unit_id == 7)
        np.testing.assert_array_equal(right["units"], left["units"][permutation])
        np.testing.assert_array_equal(right["global"], left["global"])
    assert left["global"][0] == 0
    assert not left["action_mask"].any()

    # The runner receives the factory and feature callable together, exactly
    # as in a training config. Shared problem references survive cloudpickle.
    factory, transported = cloudpickle.loads(cloudpickle.dumps((lambda: original, features)))
    copied = factory()
    calls = copied.evaluator.calls
    prepared = transported.prepare(copied)
    assert prepared.evaluations == 3
    assert copied.evaluator.calls == calls
    monkeypatch.setattr(copied.evaluator, "evaluate", lambda state: pytest.fail("re-evaluated"))
    monkeypatch.setattr("augurl.families.connectivity.features.grid_graph", lambda state: pytest.fail("rebuilt graph"))
    for score in (copied.initial_score, envs[0].score):
        rows, glob = transported(copied, score)
        reference_rows, reference_glob = features(original, score)
        np.testing.assert_array_equal(rows, reference_rows)
        np.testing.assert_array_equal(glob, reference_glob)
        assert transported.prepare(copied) is prepared
    for env in envs:
        env.close()
    copied.close()


def test_zero_scales_overlap_barriers_and_invalid_configuration():
    problem = polygon_problem()
    for kwargs, message in (
        ({"groups": ("unknown",)}, "group"),
        ({"groups": "geometry"}, "group"),
        ({"attributes": "quality"}, "column names"),
        ({"neighborhood_metric": "road_distance"}, "neighborhood_metric"),
    ):
        with pytest.raises(ValueError, match=message):
            RestorationFeatures(**kwargs)
    with pytest.raises(ValueError, match="unknown unit attributes"):
        RestorationFeatures(attributes=("missing",)).prepare(problem)
    problem.evaluator.recipe = training_recipe(4, 0.5, min_probability=0.75)
    radii = RestorationFeatures(groups=("surroundings",)).prepare(problem).distances
    reach = 4 * np.log(0.75) / np.log(0.5)
    np.testing.assert_allclose(radii, [reach / 4, reach / 2, reach])
    invalid = Problem(
        problem.landscape,
        problem.units,
        {"protect": Protect(problem.units.ids)},
        problem.budget,
        CountHabitat(),
        Objective(terms=(Term("habitat"),)),
    )
    with pytest.raises(ValueError, match="one restore"):
        RestorationFeatures().prepare(invalid)
    for budget in (0, 2):
        units = Units((1, 4), ids=(9, 1, 7), cells=[0, 0, 2], fractions=[0.5, 0.5, 1], starts=[0, 1, 2, 3])
        empty = Problem(
            connectivity_landscape([[0, 0, 0, 1]], [[1, 1, 1, 1]], 1),
            units,
            {"restore": Restore(units.ids, 1)},
            Budget({"selections": budget}),
            CountHabitat(),
            Objective(terms=(Term("habitat"),)),
        )
        features = RestorationFeatures()
        rows, glob = features(empty, empty.initial_score)
        assert np.isfinite(rows).all()
        np.testing.assert_array_equal(glob, [1 if budget else 0, 0])
        np.testing.assert_array_equal(rows[:, -1], [1 if budget else 0] * 3)
        if budget:
            plan = Plan([("restore", 9), ("restore", 1)])
            score = Score(plan, empty.render(plan), None, float("nan"))
            rows, glob = features(empty, score)
            # The two half-cell polygons restore one cell in unit 7's context.
            np.testing.assert_array_equal(rows[2, 8:11], [0, 1, 1])
            np.testing.assert_array_equal(glob, [0, 2 / 3])
        empty.close()
    zero = Problem(
        connectivity_landscape([[0]], [[1]], 1),
        Units((1, 1)),
        {"restore": Restore({0}, 1)},
        Budget({"selections": 0}),
        CountHabitat(),
        Objective(terms=(Term("habitat"),)),
    )
    with pytest.raises(ValueError, match="first_gain requires a nonzero starting objective"):
        RestorationFeatures().prepare(zero)
    rows, glob = RestorationFeatures(groups=())(zero, zero.initial_score)
    np.testing.assert_array_equal(rows, [[0, 0]])
    np.testing.assert_array_equal(glob, [0, 0])
    zero.close()
    invalid.close()
    problem.close()
