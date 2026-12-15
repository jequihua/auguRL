"""Known polygon features, runner transport and one real random episode."""

from copy import deepcopy
from dataclasses import replace
from weakref import ref

import numpy as np
import pytest
from ray import cloudpickle

from augurl.core import Budget, Plan, Protect, Units
from augurl.evaluate import Indicators
from augurl.families.connectivity.features import RestorationFeatures
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.families.connectivity.recipe import training_recipe
from augurl.families.designation.features import designation_features
from augurl.objective import Objective, Term
from augurl.problem import Problem, Score
from augurl.rl.env import AugurlEnv
from augurl.rl.named import UnitFeatures
from augurl.rl.train import build_training_config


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


class AnnotatedFeatures(RestorationFeatures):
    __slots__ = ("label",)


@pytest.mark.parametrize("metric", ["starting_cost", "grid"])
def test_named_restoration_order_id_join_and_warm_factory(metric, monkeypatch):
    template = polygon_problem()
    problem = replace(
        template,
        budget=Budget({"selections": 2, "money": 8}),
        interventions={"restore": Restore({99, 7, 42}, 1, costs={"selections": 1, "money": 2})},
    )
    base = RestorationFeatures(
        groups=RestorationFeatures.GROUPS[::-1], attributes=("unused", "quality"), neighborhood_metric=metric
    )
    calls = problem.evaluator.calls
    seen = []

    def selected(view):
        seen.append(view.balances)
        return view.ids, view.selected.astype(int)

    features = UnitFeatures(
        problem,
        base,
        static=[("survey", lambda p: [(7, 0), (13, 1), (99, 2), (42, 3)])],
        per_step=[("chosen", selected)],
        definition="sites_v1",
    )
    assert features.columns.units == (
        "selected",
        "available",
        "restorable_cells",
        "starting_fraction",
        "mean_resistance",
        "surroundings_quarter",
        "surroundings_half",
        "surroundings_full",
        "plan_surroundings_quarter",
        "plan_surroundings_half",
        "plan_surroundings_full",
        "first_gain",
        "attribute:unused",
        "attribute:quality",
        "relative_cost",
        "survey",
        "chosen",
    )
    assert features.columns.globals == ("remaining:money", "remaining:selections", "selected_fraction")
    assert features.columns.recipe == ("restoration-v1", ("restore",), (metric, (4, 0.5, 0.5, 8)), 1, "sites_v1")
    assert problem.evaluator.calls == calls
    assert seen == []
    rows, glob = features(problem, problem.initial_score)
    assert problem.evaluator.calls == calls + 3
    native, native_global = base(problem, problem.initial_score)
    np.testing.assert_array_equal(rows[:, :-2], native)
    np.testing.assert_array_equal(rows[:, -2], [2, 0, 3, 1])
    np.testing.assert_array_equal(rows[:, -1], 0)
    np.testing.assert_array_equal(glob, native_global)
    plan = problem.apply(Plan(), ("restore", 99))
    after = Score(plan, problem.render(plan), None, float("nan"))
    changed, balances = features(problem, after)
    assert seen == [(("money", 8), ("selections", 2)), (("money", 6), ("selections", 1))]
    np.testing.assert_array_equal(changed[:, -1], [1, 0, 0, 0])
    np.testing.assert_array_equal(balances, [0.75, 0.5, 0.25])
    factory, worker = cloudpickle.loads(cloudpickle.dumps((lambda: problem, features)))
    copied = factory()
    monkeypatch.setattr("augurl.families.connectivity.features.grid_graph", lambda state: pytest.fail("rebuilt graph"))
    np.testing.assert_array_equal(worker(copied, copied.initial_score)[0], rows)
    assert copied.evaluator.calls == calls + 3
    for item in (copied, problem, template):
        item.close()


@pytest.mark.parametrize(
    "change",
    [
        "attributes",
        "groups",
        "metric",
        "kernel_distance",
        "kernel_probability",
        "min_probability",
        "movement_neighbourhood",
        "unknown",
    ],
)
def test_named_restoration_refuses_stale_preparations_before_and_after_wrapping_and_transport(change):
    problem = polygon_problem()
    base = RestorationFeatures(groups=("attributes", "surroundings"), attributes=("quality", "unused"))
    prepared = base.prepare(problem)
    features = UnitFeatures(problem, base)
    if change == "attributes":
        base.attributes = base.attributes[::-1]
    elif change == "groups":
        base.groups = frozenset({"attributes", "plan_surroundings"})
    elif change == "metric":
        base.neighborhood_metric = "grid"
    elif change == "unknown":
        del prepared.layout
    else:
        settings = {
            "kernel_distance": 3,
            "kernel_probability": 0.25,
            "min_probability": 0.1,
            "movement_neighbourhood": 4,
        }
        problem.evaluator.recipe = replace(problem.evaluator.recipe, **{change: settings[change]})
    with pytest.raises(ValueError, match="layout|movement"):
        UnitFeatures(problem, base)
    with pytest.raises(ValueError, match="layout|movement"):
        features(problem, problem.initial_score)
    copied, worker = cloudpickle.loads(cloudpickle.dumps((problem, features)))
    with pytest.raises(ValueError, match="layout|movement"):
        worker(copied, copied.initial_score)
    copied.close()
    problem.close()


def test_named_restoration_checks_cold_recipes_interventions_and_final_width():
    problem = polygon_problem()
    base = RestorationFeatures(groups=("plan_surroundings",))
    features = UnitFeatures(problem, base)
    other = UnitFeatures(problem, RestorationFeatures(groups=("plan_surroundings",), neighborhood_metric="grid"))
    assert features.columns.units == other.columns.units
    assert features.columns.recipe != other.columns.recipe
    with pytest.raises(ValueError, match="designation"):
        UnitFeatures(problem, designation_features)
    with pytest.raises(ValueError, match="standard"):
        UnitFeatures(problem, AnnotatedFeatures())
    with pytest.raises(ValueError, match="reserved"):
        UnitFeatures(problem, base, static=[("Plan_surroundings_Full", sum)], definition="v1")
    renamed = polygon_problem(intervention_type=Replant)
    changed = polygon_problem()
    changed.evaluator.recipe = training_recipe(3, 0.5, min_probability=0.5)
    for invalid in [renamed, changed]:
        with pytest.raises(ValueError, match="recipe"):
            features(invalid, invalid.initial_score)
        invalid.close()
    prepared = base.prepare(problem)
    prepared.rows = np.column_stack((prepared.rows, np.zeros(4)))
    with pytest.raises(ValueError, match="shapes"):
        features(problem, problem.initial_score)
    problem.close()


@pytest.mark.parametrize("metric", ["starting_cost", "grid"])
def test_release_only_discarded_preparations_and_reuse_live_rows(metric, monkeypatch):
    features = AnnotatedFeatures(attributes=("unused", "quality"), neighborhood_metric=metric)
    features.label = "preview"
    kept = polygon_problem()
    expected, expected_global = features(kept, kept.initial_score)
    warm = features.prepare(kept)
    assert warm.layout == (frozenset(features.GROUPS), ("unused", "quality"), metric, (4, 0.5, 0.5, 8))
    for order in [(2, 0, 3, 1), (3, 2, 1, 0)]:
        other = polygon_problem(order)
        actual, _ = features(other, other.initial_score)
        np.testing.assert_array_equal(actual, expected[list(order)])
        problem_ref = ref(other)
        rows_ref = ref(features.prepare(other).rows)
        other.close()
        del other
        assert problem_ref() is None
        assert features.prepare(kept) is warm
        assert rows_ref() is None
    calls = kept.evaluator.calls
    factory, transported = cloudpickle.loads(cloudpickle.dumps((lambda: kept, features)))
    copied = factory()
    monkeypatch.setattr("augurl.families.connectivity.features.grid_graph", lambda state: pytest.fail("rebuilt graph"))
    for builder, problem in [(features, kept), (transported, copied)]:
        assert builder.label == "preview"
        rows, glob = builder(problem, problem.initial_score)
        np.testing.assert_array_equal(rows, expected)
        np.testing.assert_array_equal(glob, expected_global)
        assert problem.evaluator.calls == calls
        problem.close()


@pytest.mark.parametrize("algorithm", ["ppo", "impala"])
@pytest.mark.parametrize("gains", ["computed", "supplied", "legacy"])
def test_config_copy_keeps_preview_problem_and_copies_arrays(algorithm, gains, monkeypatch):
    problem = polygon_problem()
    features = AnnotatedFeatures()
    features.label = "preview"
    if gains != "computed":
        features.supply_first_gains(problem, [4, 3, 2, 0])
    if gains == "legacy":
        features._prepared = [(problem, features.prepare(problem))]
        features._first_gains = tuple(features._first_gains)
    expected, expected_global = features(problem, problem.initial_score)
    warm = features.prepare(problem)
    calls = problem.evaluator.calls
    config = build_training_config(lambda: problem, algorithm=algorithm, feature_function=features)
    copied = config.copy(copy_frozen=False).env_config
    assert copied["problem_factory"]() is problem
    builder = copied["feature_function"]
    assert builder is not features
    assert builder.label == features.label
    monkeypatch.setattr("augurl.families.connectivity.features.grid_graph", lambda state: pytest.fail("rebuilt graph"))
    prepared = builder.prepare(problem)
    assert prepared is not warm
    assert not np.shares_memory(prepared.rows, warm.rows)
    assert not np.shares_memory(prepared.neighborhoods[1].data, warm.neighborhoods[1].data)
    rows, glob = builder(problem, problem.initial_score)
    np.testing.assert_array_equal(rows, expected)
    np.testing.assert_array_equal(glob, expected_global)
    assert problem.evaluator.calls == calls
    with pytest.raises(ValueError, match="once before"):
        builder.supply_first_gains(problem, [0] * 4)
    if gains != "computed":
        np.testing.assert_array_equal(rows[:, -1], [4, 3, 2, 0])
        assert builder._first_gains[0] is problem
        assert not np.shares_memory(builder._first_gains[1], features._first_gains[1])
        other = polygon_problem()
        with pytest.raises(ValueError, match="another problem"):
            builder.prepare(other)
        other.close()
    problem.close()


@pytest.mark.parametrize("legacy", [False, True])
def test_late_supply_stays_forbidden_after_last_problem_dies(legacy):
    features = RestorationFeatures()
    problem = polygon_problem()
    prepared = features.prepare(problem)
    if legacy:
        features._prepared = [(problem, prepared)]
        assert features.prepare(problem) is prepared
    key = ref(problem)
    problem.close()
    del problem
    assert key() is None
    other = polygon_problem()
    for builder in (features, deepcopy(features), cloudpickle.loads(cloudpickle.dumps(features))):
        with pytest.raises(ValueError, match="once before"):
            builder.supply_first_gains(other, [0] * 4)
    other.close()


def test_failed_preparation_can_be_retried_with_supplied_gains(monkeypatch):
    problem = polygon_problem()
    features = RestorationFeatures()
    with monkeypatch.context() as patch:
        patch.setattr(CountHabitat, "evaluate", lambda self, state: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            features.prepare(problem)
    features.supply_first_gains(problem, [4, 3, 2, 0])
    with pytest.raises(ValueError, match="once before"):
        features.supply_first_gains(problem, [0] * 4)
    np.testing.assert_array_equal(features.prepare(problem).rows[:, -1], [4, 3, 2, 0])
    problem.close()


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


def assert_neighborhoods(prepared, shape, expected):
    assert prepared.distances == (1, 2, 4)
    for matrix, (pointers, cells) in zip(prepared.neighborhoods, expected, strict=True):
        assert matrix.format == "csr"
        assert matrix.shape == shape
        assert matrix.indptr.dtype == np.int32
        assert matrix.indices.dtype == np.int32
        assert matrix.data.dtype == np.float64
        np.testing.assert_array_equal(matrix.indptr, pointers)
        np.testing.assert_array_equal(matrix.indices, cells)
        np.testing.assert_array_equal(matrix.data, np.ones(len(cells)))


@pytest.mark.parametrize(
    "metric, expected",
    [
        (
            "starting_cost",
            [
                ([0, 0, 0, 0, 0], []),
                ([0, 1, 1, 1, 1], [0]),
                ([0, 3, 4, 4, 4], [0, 3, 4, 2]),
            ],
        ),
        (
            "grid",
            [
                ([0, 2, 3, 3, 3], [0, 3, 2]),
                ([0, 3, 5, 5, 5], [0, 3, 4, 1, 2]),
                ([0, 3, 6, 6, 6], [0, 3, 4, 0, 1, 2]),
            ],
        ),
    ],
)
def test_polygon_neighborhoods_keep_empty_rows_at_and_beyond_barrier(metric, expected):
    # Unit 42 covers all cells to the right of the barrier. Unit 13 covers the barrier itself.
    problem = polygon_problem()
    try:
        features = RestorationFeatures(groups=("surroundings",), neighborhood_metric=metric)
        assert_neighborhoods(features.prepare(problem), (4, 9), expected)
    finally:
        problem.close()


def test_neighborhoods_without_candidates_have_zero_rows():
    problem = Problem(
        connectivity_landscape([[1]], [[1]], 1),
        Units((1, 1), ids=(), cells=[], fractions=[], starts=[0]),
        {"restore": Restore(set(), 1)},
        Budget({"selections": 0}),
        CountHabitat(),
        Objective(terms=(Term("habitat"),)),
    )
    try:
        prepared = RestorationFeatures(groups=("plan_surroundings",)).prepare(problem)
        assert_neighborhoods(prepared, (0, 1), [([0], [])] * 3)
    finally:
        problem.close()


def neighborhood_summary(features, prepared, observation):
    """Inspect one problem's prepared neighbourhoods and legal rows before network conversion."""
    radii = []
    for radius, matrix in zip(prepared.distances, prepared.neighborhoods, strict=True):
        pointers = matrix.indptr
        radii.append(
            {
                "radius": radius,
                "empty_rows": np.count_nonzero(pointers[:-1] == pointers[1:]),
                "memberships": matrix.nnz,
                "bytes": pointers.nbytes + matrix.indices.nbytes + matrix.data.nbytes,
            }
        )
    legal = (observation["action_mask"] > 0) & (observation["unit_valid_mask"] > 0)
    rows = observation["units"][legal]
    _, counts = np.unique(rows, axis=0, return_counts=True)
    return {
        "metric": features.neighborhood_metric,
        "surroundings": "surroundings" in features.groups,
        "plan_surroundings": "plan_surroundings" in features.groups,
        "radii": radii,
        "legal_rows": len(rows),
        "distinct_rows": len(counts),
        "largest_multiplicity": int(counts.max(initial=0)),
    }


@pytest.mark.parametrize(
    "groups", [(), ("surroundings",), ("plan_surroundings",), ("surroundings", "plan_surroundings")]
)
def test_neighborhood_summary_distinguishes_empty_rows_from_zero_counts(groups):
    problem = polygon_problem()
    features = RestorationFeatures(groups=groups)
    env = AugurlEnv(problem, feature_function=features, max_units=5, reward_scale="initial_objective")
    try:
        observation, _ = env.reset(seed=42)
        prepared = features.prepare(problem)
        np.testing.assert_array_equal(observation["action_mask"], [1, 1, 1, 0, 0])
        np.testing.assert_array_equal(observation["unit_valid_mask"], [1, 1, 1, 1, 0])
        if "plan_surroundings" in groups:
            np.testing.assert_array_equal(observation["units"][:, prepared.plan_columns], np.zeros((5, 3)))
        # A spurious legal bit in padding must not admit that row.
        observation["action_mask"][-1] = 1
        calls = problem.evaluator.calls
        report = neighborhood_summary(features, prepared, observation)
        assert problem.evaluator.calls == calls
        assert report["metric"] == "starting_cost"
        assert report["surroundings"] is ("surroundings" in groups)
        assert report["plan_surroundings"] is ("plan_surroundings" in groups)
        expected = [
            {"radius": 1, "empty_rows": 4, "memberships": 0, "bytes": 20},
            {"radius": 2, "empty_rows": 3, "memberships": 1, "bytes": 32},
            {"radius": 4, "empty_rows": 2, "memberships": 4, "bytes": 68},
        ]
        assert report["radii"] == (expected if groups else [])
        assert report["legal_rows"] == 3
        assert report["distinct_rows"] == (2 if "surroundings" in groups else 1)
        assert report["largest_multiplicity"] == (2 if "surroundings" in groups else 3)
    finally:
        env.close()


def test_neighborhood_summary_preserves_precision_and_handles_no_legal_rows():
    problem = polygon_problem()
    features = RestorationFeatures(
        groups=("plan_surroundings", "attributes"), attributes=("quality",), neighborhood_metric="grid"
    )
    env = AugurlEnv(problem, feature_function=features, reward_scale="initial_objective")
    try:
        observation, _ = env.reset(seed=42)
        prepared = features.prepare(problem)
        # Give two otherwise identical candidates attributes that round to the same float32.
        rows = observation["units"]
        rows[:2, -1] = [1.0, np.nextafter(1.0, 2.0)]
        np.testing.assert_array_equal(rows[0].astype(np.float32), rows[1].astype(np.float32))
        calls = problem.evaluator.calls
        report = neighborhood_summary(features, prepared, observation)
        assert problem.evaluator.calls == calls
        assert report["metric"] == "grid"
        assert report["radii"] == [
            {"radius": 1, "empty_rows": 2, "memberships": 3, "bytes": 56},
            {"radius": 2, "empty_rows": 2, "memberships": 5, "bytes": 80},
            {"radius": 4, "empty_rows": 2, "memberships": 6, "bytes": 92},
        ]
        assert report["legal_rows"] == 3
        assert report["distinct_rows"] == 3
        assert report["largest_multiplicity"] == 1

        env.step(0)
        terminal, _, done, _, _ = env.step(1)
        assert done
        calls = problem.evaluator.calls
        final = neighborhood_summary(features, prepared, terminal)
        assert problem.evaluator.calls == calls
        assert final["radii"] == report["radii"]
        assert final["legal_rows"] == 0
        assert final["distinct_rows"] == 0
        assert final["largest_multiplicity"] == 0
    finally:
        env.close()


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
