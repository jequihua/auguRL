"""Fixed-grid patch membership, distances and scorer settings."""

from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from augurl.core import Budget, Plan, Units
from augurl.families.connectivity import ConnectivityRecipe, Kernel
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.fixed_graph import FixedGraphEvaluator
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.families.connectivity.reference import block_patches
from augurl.problem import Problem


def test_restoring_a_cell_changes_only_its_block():
    habitat = np.array(
        [
            [1, 0, 1, 1, 0, 0, 1],
            [0, 0, 0, 0, 1, 0, 1],
            [0, 0, 0, 0, 0, 1, 1],
            [1, 1, 1, 1, 1, 1, 1],
        ],
        bool,
    )
    before = block_patches(habitat, 3)
    assert np.array_equal(before > 0, habitat)
    assert before[0, 0] != before[0, 2]
    assert before[0, 2] != before[0, 3]
    assert before[0, 3] == before[1, 4] == before[2, 5]
    assert before[2, 5] != before[3, 5]
    habitat[0, 1] = True
    after = block_patches(habitat, 3)
    assert after[0, 0] == after[0, 1] == after[0, 2]
    other_blocks = np.ones_like(habitat)
    other_blocks[:3, :3] = False
    for row, col in zip(*np.nonzero(other_blocks & habitat), strict=True):
        assert np.array_equal(before == before[row, col], after == after[row, col])


def test_block_cutoff_matches_a_whole_grid_search_from_every_cell():
    size, block_size, cell_size = 40, 5, 10
    habitat = np.ones((size, size), bool)
    state = SimpleNamespace(layers={"habitat": habitat, "resistance": np.ones(habitat.shape)}, cell_size=cell_size)
    recipe = ConnectivityRecipe(2, 0.5, patches="block", block_size=block_size, min_probability=0.05)
    measured = ReferenceEvaluator(recipe).evaluate(state)

    # Build this all-habitat graph directly from the block coordinates and unit resistance.
    rows, columns, costs = [], [], []
    for row, col in np.ndindex(habitat.shape):
        for dr, dc in ((0, 1), (1, -1), (1, 0), (1, 1)):
            r, c = row + dr, col + dc
            if r < size and 0 <= c < size:
                same_patch = row // block_size == r // block_size and col // block_size == c // block_size
                rows.append(row * size + col)
                columns.append(r * size + c)
                step = 1.4142136 if dr and dc else 1.0
                costs.append(0.0 if same_patch else step)
    graph = coo_matrix((costs, (rows, columns)), shape=(habitat.size, habitat.size)).tocsr()
    kernel = Kernel(2, 0.5)
    distances = dijkstra(graph, directed=False, limit=kernel.reach(0.05))
    expected = cell_size**4 * np.exp(-kernel.alpha * distances).sum()
    assert measured.values["N"] == pytest.approx(expected, rel=1e-9, abs=0)


def test_zero_capacity_habitat_joins_its_neighbours_and_barriers_separate_them():
    habitat = np.array([[True, True, True, False, True]])
    layers = {"capacity": np.array([[2.0, 0.0, 3.0, 0.0, 4.0]]), "resistance": np.array([[1.0, 1.0, 1.0, np.nan, 1.0]])}
    recipe = ConnectivityRecipe(2, 0.5, patches="block", block_size=3)
    state = SimpleNamespace(cell_size=10, layers={**layers, "habitat": habitat})
    assert ReferenceEvaluator(recipe).evaluate(state).values["N"] == (2 + 3) ** 2 + 4**2
    pixel = ReferenceEvaluator(replace(recipe, patches="pixel", block_size=None))
    pixel_state = SimpleNamespace(cell_size=10, layers=layers)
    singles = ReferenceEvaluator(replace(recipe, block_size=1))
    assert singles.evaluate(state).values == pixel.evaluate(pixel_state).values


@pytest.mark.parametrize("cutoff", [0, 0.3])
def test_minimum_area_filters_capacity_and_free_travel(cutoff):
    habitat = np.array([[1, 1, 1, 0, 1, 1, 0, 1, 1, 1]], bool)
    state = SimpleNamespace(
        cell_size=10,
        layers={
            "habitat": habitat,
            "capacity": np.array([[2, 0, 3, 0, 1000, 1000, 0, 4, 0, 5]]),
            "resistance": np.array([[1, 1, 1, 1, 5, 5, 1, 1, 1, 1]]),
        },
    )
    recipe = ConnectivityRecipe(13, 0.5, patches="block", block_size=10, minarea=0.025, min_probability=cutoff)
    measured = ReferenceEvaluator(recipe).evaluate(state)
    # The retained capacities are 5 and 9. Crossing the intervening cells
    # costs 1 + 3 + 5 + 3 + 1, including the internal step of the dropped patch.
    assert measured.values["N"] == pytest.approx(5**2 + 9**2 + 2 * 5 * 9 * 0.5, rel=1e-12, abs=0)
    assert measured.error_bounds["N"] == pytest.approx(cutoff * (5 + 9) ** 2, rel=1e-12, abs=0)


def test_exact_error_bound_ignores_large_capacity_on_a_dropped_patch():
    state = SimpleNamespace(
        cell_size=10,
        layers={"habitat": np.array([[True]]), "capacity": np.array([[1e300]]), "resistance": np.array([[1.0]])},
    )
    measured = ReferenceEvaluator(ConnectivityRecipe(1, 0.5, patches="block", block_size=2, minarea=0.02)).evaluate(
        state
    )
    assert measured.values == {"PC": 0, "EC": 0, "N": 0}
    assert measured.error_bounds == {"PC": 0, "EC": 0, "N": 0}


def test_block_scorers_name_unsupported_settings():
    recipe = ConnectivityRecipe(2, 0.5, patches="block", block_size=2)
    for name, value in (("patch_neighbourhood", 4), ("save_paths", True), ("within_patch_travel", True)):
        with pytest.raises(ValueError) as error:
            ReferenceEvaluator(replace(recipe, **{name: value}))
        assert str(error.value) == f"reference evaluator cannot honour {name}={value!r}"
    with pytest.raises(ValueError) as error:
        FixedGraphEvaluator(recipe)
    assert str(error.value) == "fixed_graph evaluator cannot honour patches='block'"


def test_exact_block_addition_returns_full_score_and_all_remaining_actions():
    habitat = np.array([[1, 0, 0, 1, 0, 0, 1]], bool)
    landscape = connectivity_landscape(habitat, np.where(habitat, 1, 3), 10)
    evaluator = ReferenceEvaluator(ConnectivityRecipe(2, 0.5, patches="block", block_size=2))
    problem = Problem(
        landscape, Units(habitat.shape), {"restore": Restore({1, 2, 4, 5}, 1)}, Budget({"selections": 2}), evaluator
    )
    try:
        chosen = ("restore", 1)
        after = problem.render(Plan({chosen}))
        initial = problem.initial_score
        result = evaluator.evaluate_addition(initial.state, initial.indicators, after)
        assert result.route == "reference"
        assert result.values == evaluator.evaluate(after).values
        remaining = (("restore", 2), ("restore", 4), ("restore", 5))
        assert evaluator.affected_actions(problem, chosen, remaining) == remaining
    finally:
        problem.close()


@pytest.mark.parametrize(("reach", "recheck"), [(1.6, True), (1.60016, True), (1.59984, False)])
def test_pixel_recheck_at_twice_the_reach_after_32_steps(reach, recheck):
    landscape = connectivity_landscape([[0] * 33], [[0.1] * 33], 1)
    evaluator = ReferenceEvaluator(Kernel(reach, 0.5), min_probability=0.5)
    problem = Problem(
        landscape, Units(landscape.shape), {"restore": Restore({0, 32}, 0.1)}, Budget({"selections": 2}), evaluator
    )
    with closing(problem):
        chosen, other = ("restore", 0), ("restore", 32)
        assert problem.available_actions(Plan()) == (chosen, other)
        # Adding 0.1 along the path can give 3.2000000000000015 instead of 3.2.
        assert evaluator.affected_actions(problem, chosen, (other,)) == ((other,) if recheck else ())


def test_local_block_updates_use_the_full_scores_area_on_a_fractional_grid():
    habitat = np.array([[1, 0, 0, 0, 1, 0, 1]], bool)
    landscape = connectivity_landscape(habitat, np.where(habitat, 1, 4), 1.1)
    evaluator = ReferenceEvaluator(ConnectivityRecipe(2, 0.5, patches="block", block_size=2, min_probability=0.1))
    problem = Problem(
        landscape, Units(landscape.shape), {"restore": Restore({1, 2, 3}, 1)}, Budget({"selections": 3}), evaluator
    )
    with closing(problem):
        previous = problem.initial_score
        for unit_id in (1, 2, 3):
            plan = problem.apply(previous.plan, ("restore", unit_id))
            updated = problem.score(plan, previous=previous)
            full = problem.score(plan, use_cache=False)
            if unit_id == 1:
                assert updated.indicators.route == "reference-local"
            assert full.indicators.domain_area == habitat.size * 1.1**2
            assert full.indicators.domain_area != updated.state.domain_area
            assert updated.indicators.domain_area == full.indicators.domain_area
            assert updated.indicators.values == full.indicators.values
            assert updated.indicators.error_bounds == full.indicators.error_bounds
            previous = updated
