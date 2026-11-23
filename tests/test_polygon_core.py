"""Footprint, protection and account boundaries that can change plan results."""

from itertools import permutations

import numpy as np
import pytest

from augurl.core import (
    Budget,
    Plan,
    Protect,
    Units,
    action_mask,
    apply_action,
    render,
)
from augurl.core.interventions import INTERVENTIONS
from augurl.families.connectivity import Kernel
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import Restore, cell_capacity, connectivity_landscape
from augurl.problem import Problem


def test_flat_footprints_preserve_ids_attributes_and_validate_inputs():
    cells = np.array([0, 1, 1, 2])
    fractions = np.array([0.4, 0.5, 0.5, 1])
    starts = np.array([0, 2, 4])
    price = np.array([3.5, 6.5])
    units = Units(
        (1, 3),
        ids=(91, 7),
        cells=cells,
        fractions=fractions,
        starts=starts,
        attributes={"price": price, "elevation": [-10, 20]},
    )
    assert units.ids == (91, 7)
    assert units.index(91) == 0
    assert units.index(7) == 1
    for unit_id, expected_cells, expected_fractions in (
        (91, [0, 1], [0.4, 0.5]),
        (7, [1, 2], [0.5, 1]),
    ):
        actual_cells, actual_fractions = units.footprint(unit_id)
        np.testing.assert_array_equal(actual_cells, expected_cells)
        np.testing.assert_array_equal(actual_fractions, expected_fractions)
    cells[:] = 0
    fractions[:] = 0
    starts[:] = 0
    price[:] = 0
    np.testing.assert_array_equal(units.cells, [0, 1, 1, 2])
    np.testing.assert_array_equal(units.fractions, [0.4, 0.5, 0.5, 1])
    np.testing.assert_array_equal(units.starts, [0, 2, 4])
    np.testing.assert_array_equal(units.attributes["price"], [3.5, 6.5])
    for array in (units.cells, units.fractions, units.starts, units.attributes["price"]):
        assert array.ndim == 1
        with pytest.raises(ValueError):
            array[0] = 99
    with pytest.raises(TypeError):
        units.attributes["price"] = [0, 0]
    cell_units = Units((1, 2), ids=(40, 3))
    assert cell_units.cell(40) == (0, 0)
    assert cell_units.unit_id(0, 1) == 3
    np.testing.assert_array_equal(cell_units.cells, [0, 1])
    np.testing.assert_array_equal(cell_units.fractions, [1, 1])
    np.testing.assert_array_equal(cell_units.starts, [0, 1, 2])
    cases = [
        ({"cells": [-1]}, "outside the grid"),
        ({"cells": [2]}, "outside the grid"),
        ({"cells": [0.5]}, "integer"),
        ({"fractions": [0]}, "fractions"),
        ({"fractions": [-0.1]}, "fractions"),
        ({"fractions": [1.01]}, "fractions"),
        ({"fractions": [np.nan]}, "fractions"),
        ({"fractions": [np.inf]}, "fractions"),
        ({"cells": [0, 0], "fractions": [0.2, 0.2], "starts": [0, 2]}, "twice"),
        ({"ids": (8, 9), "cells": [0, 0], "fractions": [0.6, 0.5], "starts": [0, 1, 2]}, "sum to more than 1"),
        ({"ids": (8, 8), "cells": [0, 1], "fractions": [1, 1], "starts": [0, 1, 2]}, "unique"),
        ({"starts": [0, 0]}, "starts"),
        ({"fractions": None}, "together"),
        ({"attributes": {"price": [1, 2]}}, "one numeric value"),
        ({"attributes": {"price": ["bad"]}}, "numeric"),
        ({"attributes": {"price": [np.inf]}}, "finite"),
    ]
    for overrides, message in cases:
        values = dict(ids=(8,), cells=[0], fractions=[1], starts=[0, 1])
        values.update(overrides)
        with pytest.raises(ValueError, match=message):
            Units((1, 2), **values)


def test_named_accounts_exact_overspend_free_and_shared_charges():
    landscape = connectivity_landscape([[0, 0]], [[9, 9]], 1)
    cases = [
        # name, attribute costs, charges, limits, selected IDs, final balances
        (
            "hand example",
            [3.5, 6.5],
            {"money": "price", "selections": 1},
            {"money": 10, "selections": 2},
            (40, 7),
            {"money": 0, "selections": 0},
        ),
        ("exact", [0, 0], {"money": 200}, {"money": 200}, (40,), {"money": 0}),
        ("overspend", [0, 0], {"money": 200.01}, {"money": 200}, (), {"money": 200}),
        ("free", [0, 0], {"money": 0}, {"money": 0}, (40, 7), {"money": 0}),
        (
            "total and category",
            [200, 200],
            {"money": "price", "category": "price"},
            {"money": 200, "category": 200},
            (40,),
            {"money": 0, "category": 0},
        ),
        (
            "category overspend",
            [200, 200],
            {"money": "price", "category": "price"},
            {"money": 400, "category": 199},
            (),
            {"money": 400, "category": 199},
        ),
        ("missing account", [0, 0], {"money": 1}, {}, (), {}),
        ("decimal exact", [0.1, 0.2], {"money": "price"}, {"money": 0.3}, (40, 7), {"money": 0}),
        ("decimal overspend", [0.1, 0.2], {"money": "price"}, {"money": 0.299}, (40,), {"money": 0.199}),
    ]
    for label, prices, costs, limits, selected, expected_balances in cases:
        units = Units((1, 2), ids=(40, 7), attributes={"price": prices})
        args = (landscape, units, {"protect": Protect({40, 7}, costs=costs)}, Budget(limits))
        for order in permutations(selected):
            plan = Plan()
            for unit_id in order:
                assert action_mask(*args, plan)[("protect", unit_id)], label
                plan = apply_action(*args, plan, ("protect", unit_id))
            state = render(*args, plan)
            assert state.balances == expected_balances, label
            assert state.protected_units == frozenset(selected), label
            if not selected or label == "decimal overspend":
                unit_id = 7 if selected else 40
                assert not action_mask(*args, plan)[("protect", unit_id)], label
                with pytest.raises(ValueError, match="unavailable"):
                    apply_action(*args, plan, ("protect", unit_id))
                with pytest.raises(ValueError, match="unavailable"):
                    render(*args, plan.add(("protect", unit_id)))
                assert render(*args, plan).balances == expected_balances, label


def test_cost_and_account_validation():
    for value in (-1, np.nan, np.inf, -np.inf, True):
        with pytest.raises(ValueError, match="finite and nonnegative"):
            Budget({"money": value})
        for intervention in (Protect, lambda ids, **kwargs: Restore(ids, 1, **kwargs)):
            with pytest.raises(ValueError, match="finite and nonnegative"):
                intervention({0}, costs={"money": value})
    landscape = connectivity_landscape([[0]], [[9]], 1)
    for attributes, cost, message in (
        ({"price": [-1]}, "price", "nonnegative"),
        ({}, "price", "unknown cost attribute"),
    ):
        with pytest.raises(ValueError, match=message):
            render(
                landscape,
                Units((1, 1), attributes=attributes),
                {"protect": Protect({0}, costs={"money": cost})},
                Budget({"money": 2}),
                Plan(),
            )
    costs = {"money": 2}
    protect = Protect({0}, costs=costs)
    costs["money"] = 99
    assert protect.costs == {"money": 2}
    with pytest.raises(TypeError):
        protect.costs["money"] = 0


def test_protection_threshold_partial_designations_and_masks():
    landscape = connectivity_landscape([[1, 0]], [[2, 9]], 2)
    cases = [
        ([np.nextafter(0.3, 0)], 0.3, False),
        ([0.3], 0.3, True),
        ([np.nextafter(0.3, 1)], 0.3, True),
        ([0.2, 0.2], 0.3, True),
        ([0.4], 0.5, False),
        ([0.5], 0.5, True),
        ([0.1] * 10, 1, True),
    ]
    for fractions, threshold, credited in cases:
        ids = tuple(range(20, 20 + len(fractions)))
        units = Units(
            (1, 2),
            ids=(*ids, 99),
            cells=[0] * len(ids) + [1],
            fractions=[*fractions, 1],
            starts=np.arange(len(ids) + 2),
        )
        args = (landscape, units, {"protect": Protect(ids)}, Budget({"selections": len(ids)}))
        # Both orders for complementary shares; longer sums need only reversal.
        for order in (ids, ids[::-1]):
            plan = Plan()
            initial = render(*args, plan, protection_coverage_threshold=threshold)
            np.testing.assert_array_equal(initial.designation_coverage, [[0, 0]])
            np.testing.assert_array_equal(initial.protected_cells, [[False, False]])
            assert not action_mask(*args, plan)[("protect", 99)]
            for index, unit_id in enumerate(order):
                assert action_mask(*args, plan)[("protect", unit_id)]
                plan = apply_action(*args, plan, ("protect", unit_id))
                assert not action_mask(*args, plan)[("protect", unit_id)]
                with pytest.raises(ValueError, match="unavailable"):
                    apply_action(*args, plan, ("protect", unit_id))
                if len(ids) == 2 and index == 0:
                    partial = render(*args, plan)
                    assert partial.designation_coverage[0, 0] == 0.2
                    assert not partial.protected_cells[0, 0]
            state = render(*args, plan, protection_coverage_threshold=threshold)
            expected_coverage = 1 if len(ids) == 10 else sum(fractions)
            np.testing.assert_array_equal(state.designation_coverage, [[expected_coverage, 0]])
            np.testing.assert_array_equal(state.protected_cells, [[credited, False]])
            np.testing.assert_array_equal(state.layers["habitat"], landscape.layers["habitat"])
            np.testing.assert_array_equal(state.layers["resistance"], landscape.layers["resistance"])
            np.testing.assert_array_equal(cell_capacity(state), cell_capacity(initial))
            assert state.protected_units == frozenset(ids)
            assert state.balances == {"selections": 0}
            for array in (state.designation_coverage, state.protected_cells):
                with pytest.raises(ValueError):
                    array[0, 0] = 0
    for threshold in (0, -1, 1.01, np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="threshold"):
            render(*args, Plan(), protection_coverage_threshold=threshold)


def test_polygon_restore_protect_and_accounts_are_order_independent():
    landscape = connectivity_landscape([[0, 0, 0, 1]], [[9, 9, 9, 1]], 2)
    units = Units(
        (1, 4),
        ids=(90, 7),
        cells=[0, 1, 2, 0, 3],
        fractions=[0.5, 0.49, 1, 0.5, 1],
        starts=[0, 3, 5],
        attributes={"restore_price": [0.1, 0.2], "protect_price": [0.2, 0.1]},
    )
    interventions = {
        "restore": Restore({90, 7}, 2, costs={"money": "restore_price", "selections": 1}),
        "protect": Protect({90, 7}, costs={"money": "protect_price", "selections": 1}),
    }
    problem = Problem(
        landscape,
        units,
        interventions,
        Budget({"money": 0.6, "selections": 4}),
        ReferenceEvaluator(Kernel(5, 0.5)),
        protection_coverage_threshold=0.5,
    )
    try:
        assert problem.reward_scale == (3 / 4) ** 2
        choices = (("protect", 90), ("restore", 90), ("protect", 7), ("restore", 7))
        for order in permutations(choices):
            plan = Plan()
            for action in order:
                plan = problem.apply(plan, action)
            assert plan == Plan(choices)
            state = problem.render(plan)
            np.testing.assert_array_equal(state.layers["habitat"], [[1, 0, 1, 1]])
            np.testing.assert_array_equal(state.layers["resistance"], [[2, 9, 2, 2]])
            np.testing.assert_array_equal(cell_capacity(state), [[4, 0, 4, 4]])
            np.testing.assert_array_equal(state.designation_coverage, [[1, 0.49, 1, 1]])
            np.testing.assert_array_equal(state.protected_cells, [[1, 0, 1, 1]])
            assert state.protected_units == frozenset({90, 7})
            assert state.balances == {"money": 0, "selections": 0}
            assert problem.available_actions(plan) == ()
    finally:
        problem.close()


def test_registered_protect_uses_the_existing_action_decoder():
    from augurl.rl.env import AugurlEnv

    assert INTERVENTIONS["protect"] is Protect
    assert INTERVENTIONS["restore"] is Restore
    landscape = connectivity_landscape([[1, 0]], [[1, 9]], 1)
    problem = Problem(
        landscape,
        Units((1, 2), ids=(20, 4)),
        {"protect": INTERVENTIONS["protect"]({20, 4}), "restore": INTERVENTIONS["restore"]({4}, 1)},
        Budget({"selections": 3}),
        ReferenceEvaluator(Kernel(5, 0.5)),
    )
    env = AugurlEnv(problem)
    try:
        env.reset(seed=42)
        assert env.actions == (("protect", 20), ("protect", 4), ("restore", 20), ("restore", 4))
        for index in (0, 3, 1):
            env.step(index)
        assert env.plan == Plan({("protect", 20), ("restore", 4), ("protect", 4)})
        assert env.score.state.protected_units == frozenset({20, 4})
        np.testing.assert_array_equal(env.score.state.protected_cells, [[1, 1]])
        np.testing.assert_array_equal(env.score.state.layers["habitat"], [[1, 1]])
        assert env.score.state.balances == {"selections": 0}
    finally:
        env.close()
