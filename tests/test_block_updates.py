"""One-choice updates and checked greedy gains for fixed-grid habitat patches."""

from contextlib import closing

import numpy as np
import pytest

from augurl.core import Budget, Landscape, Plan, SetLayers, Units
from augurl.evaluate import check_evaluator
from augurl.families.connectivity import ConnectivityRecipe
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.families.connectivity.reference import block_patches
from augurl.problem import Problem
from augurl.solve import greedy_local
from test_local_update import _assert_same_score


def _action(row, column):
    return ("restore", row * 40 + column)


CHOICES = (_action(8, 2), _action(33, 35), _action(8, 17), _action(7, 9), _action(9, 5))


def _problem(block_size, budget):
    habitat = np.zeros((40, 40), dtype=bool)
    habitat[8, :17] = True
    habitat[8, 2] = False
    habitat[20:32:3, 2:34:3] = True
    land = connectivity_landscape(habitat, np.where(habitat, 1, 20), 10)
    candidates = CHOICES + tuple(
        _action(*cell) for cell in ((19, 2), (19, 11), (21, 14), (26, 1), (27, 23), (28, 27), (32, 4))
    )
    recipe = ConnectivityRecipe(1, 0.5, patches="block", block_size=block_size, min_probability=0.125)
    return Problem(
        land,
        Units(land.shape),
        {"restore": Restore({unit for _, unit in candidates}, 1)},
        Budget({"selections": budget}),
        ReferenceEvaluator(recipe),
    )


@pytest.mark.parametrize("size", [2, 5])
def test_block_updates_follow_five_single_restorations(size):
    with closing(_problem(size, budget=5)) as problem:
        previous = problem.initial_score
        before = block_patches(previous.state.layers["habitat"], size)
        assert before[8, 1] != before[8, 3]
        plans, routes = [Plan()], []
        for choice in CHOICES:
            plan = problem.apply(previous.plan, choice)
            updated = problem.score(plan, previous=previous)
            _assert_same_score(updated, problem.score(plan, use_cache=False))
            if choice == CHOICES[0]:
                patches = block_patches(updated.state.layers["habitat"], size)
                # A gap separates two patches of one 5x5 block. In a 2x2 block
                # all occupied cells are already eight-neighbours.
                assert (patches[8, 1] == patches[8, 3]) == (size == 5)
            if choice == CHOICES[1]:
                patches = block_patches(updated.state.layers["habitat"], size)
                new_patch = patches[33, 35]
                assert new_patch > 0 and np.count_nonzero(patches == new_patch) == 1
            previous = updated
            plans.append(plan)
            routes.append(updated.indicators.route)
        assert "reference-local" in routes[:2]
        check_evaluator(problem, plans[:3], full_rel_tol=0, full_abs_tol=0, update_rel_tol=1e-9, update_abs_tol=0)


def test_block_update_uses_full_score_at_equal_source_count():
    # The changed cell reaches one habitat cell before and two afterwards.
    # The isolated third habitat cell makes the new total exactly three.
    land = connectivity_landscape([[1, 0, 0, 0, 1]], [[1, 1, 20, 20, 1]], 1)
    recipe = ConnectivityRecipe(1, 0.5, patches="block", block_size=2, min_probability=0.5)
    with closing(
        Problem(
            land, Units(land.shape), {"restore": Restore({1}, 1)}, Budget({"selections": 1}), ReferenceEvaluator(recipe)
        )
    ) as problem:
        plan = problem.apply(Plan(), ("restore", 1))
        updated = problem.score(plan, previous=problem.initial_score)
        assert updated.indicators.route == "reference"
        _assert_same_score(updated, problem.score(plan, use_cache=False))


@pytest.mark.parametrize(
    ("path_resistance", "distance"),
    [([0.1, 0.1, 0.3, 0.3], 0.6), ([2.0**-54] * 17 + [2.0], 1.0)],
)
def test_block_update_counts_ordered_pair_at_rounded_cutoff(path_resistance, distance):
    # Summing from the restored cell rounds above the cutoff. The reverse
    # path rounds to the cutoff, even across the longer run of tiny costs.
    end = len(path_resistance) - 1
    resistance = np.array([path_resistance + [20, 1, 20, 1]])
    habitat = np.zeros_like(resistance, dtype=bool)
    habitat[0, [end, end + 2, end + 4]] = True
    land = connectivity_landscape(habitat, resistance, 1)
    recipe = ConnectivityRecipe(distance, 0.5, patches="block", block_size=2, min_probability=0.5)
    with closing(
        Problem(
            land,
            Units(land.shape),
            {"restore": Restore({0}, path_resistance[0])},
            Budget({"selections": 1}),
            ReferenceEvaluator(recipe),
        )
    ) as problem:
        plan = problem.apply(Plan(), ("restore", 0))
        updated = problem.score(plan, previous=problem.initial_score)
        assert updated.indicators.route == "reference-local"
        assert updated.indicators.values["N"] == 4.5  # four self pairs and one pair of weight 0.5
        _assert_same_score(updated, problem.score(plan, use_cache=False))


def test_block_update_preserves_small_capacities_when_dominant_cell_is_removed():
    capacity = np.array([[1.0, 0, 0, 0, 2.0**-30, 0, 0, 0, 2.0**-30]])
    habitat = capacity > 0
    land = Landscape(
        capacity.shape, 1, {"habitat": habitat, "capacity": capacity, "resistance": np.where(habitat, 1, 20)}
    )
    recipe = ConnectivityRecipe(1, 0.5, patches="block", block_size=2, min_probability=0.5)
    with closing(
        Problem(
            land,
            Units(land.shape),
            {"set_layers": SetLayers({0, 4, 8}, {"capacity": 0})},
            Budget({"selections": 2}),
            ReferenceEvaluator(recipe),
        )
    ) as problem:
        previous = problem.initial_score
        assert previous.indicators.values["N"] == 1
        plan = problem.apply(Plan(), ("set_layers", 0))
        reduced = problem.score(plan, previous=previous)
        assert reduced.indicators.route == "reference-local"
        assert reduced.indicators.values["N"] == 2.0**-59
        _assert_same_score(reduced, problem.score(plan, use_cache=False))
        # Both branches use the same predecessor and leave one small capacity.
        for cell in (4, 8):
            branch = problem.apply(plan, ("set_layers", cell))
            updated = problem.score(branch, previous=reduced)
            assert updated.indicators.route == "reference-local"
            assert updated.indicators.values["N"] == 2.0**-60
            _assert_same_score(updated, problem.score(branch, use_cache=False))


def test_block_greedy_keeps_distant_gains_and_refreshes_connected_candidates():
    with closing(_problem(3, budget=4)) as problem:
        assert len(problem.available_actions(Plan())) == 12
        bridge, connected, far = CHOICES[0], CHOICES[3], CHOICES[1]
        # These restorations are seven columns apart. Crossing the occupied
        # blocks of the habitat strip brings them within the three-cost cutoff.
        assert connected in problem.affected_actions(bridge, (connected, far))
        result = greedy_local(problem, check_gains=True)
        assert len(result.selection_order) == 4
        assert result.check_evaluations > 0
        assert result.max_gain_relative_error <= 1e-9


@pytest.mark.parametrize("cutoff", [0, 0.5])
def test_four_restorations_across_minimum_area(cutoff):
    habitat = np.zeros((1, 40), bool)
    habitat[0, [0, 1, 5, 15, 16, 25, 26, 35, 36]] = True
    land = connectivity_landscape(habitat, np.where(habitat, 1, 29), 10)
    recipe = ConnectivityRecipe(1, 0.5, patches="block", block_size=5, minarea=0.015, min_probability=cutoff)
    choices = (6, 8, 9, 17)
    with closing(
        Problem(
            land,
            Units(land.shape),
            {"restore": Restore(choices, 1)},
            Budget({"selections": 4}),
            ReferenceEvaluator(recipe),
        )
    ) as problem:
        previous = problem.initial_score
        remaining = tuple(("restore", unit) for unit in choices[1:])
        assert problem.affected_actions(("restore", 6), remaining) == remaining
        # One more cell at 6 lifts the singleton at 5 over the minimum. At
        # 8, a new singleton stays below it until the restoration at 9.
        assert block_patches(habitat, 5, cell_size=10, minarea=0.015)[0, 5] == 0
        for unit in choices:
            plan = problem.apply(previous.plan, ("restore", unit))
            updated = problem.score(plan, previous=previous)
            fresh = problem.score(plan, use_cache=False)
            assert updated.indicators.values["N"] == pytest.approx(fresh.indicators.values["N"], rel=1e-9, abs=0)
            if unit == 6:
                assert updated.indicators.values["N"] > previous.indicators.values["N"]
                labels = block_patches(updated.state.layers["habitat"], 5, cell_size=10, minarea=0.015)
                assert labels[0, 5] == labels[0, 6] > 0
            previous = updated
