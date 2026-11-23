"""Grid planning contracts: one renderer, additive plans and feasibility masks."""

from itertools import permutations

import numpy as np
import pytest

from augurl.core import (
    Budget,
    Plan,
    Units,
    action_mask,
    apply_action,
    render,
)
from augurl.core.interventions import INTERVENTIONS
from augurl.families.connectivity.landscape import Restore, cell_capacity, connectivity_landscape


def grid(limit=3):
    landscape = connectivity_landscape([[1, 0, 0], [0, 0, 0]], [[1, 20, 20], [20, 20, 20]], 2)
    units = Units(landscape.shape)
    interventions = {"restore": Restore({0, 1, 2, 4}, habitat_resistance=2)}
    return landscape, units, interventions, Budget({"selections": limit})


def test_landscape_validation_and_barriers():
    with pytest.raises(ValueError, match="shape"):
        connectivity_landscape(np.zeros((2, 3)), np.ones((3, 2)), 1)
    for size in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="cell"):
            connectivity_landscape([[0]], [[1]], size)
    for habitat, resistance in (([0, 0], [1, 1]), (np.zeros((0, 2)), np.ones((0, 2)))):
        with pytest.raises(ValueError):
            connectivity_landscape(habitat, resistance, 1)
    for resistance in (0, -1, np.inf):
        with pytest.raises(ValueError, match="resistance"):
            connectivity_landscape([[0]], [[resistance]], 1)
    barrier = connectivity_landscape([[0]], [[np.nan]], 1)
    assert np.isnan(barrier.layers["resistance"][0, 0])
    with pytest.raises(ValueError):
        connectivity_landscape([[1]], [[np.nan]], 1)


def test_cell_ids_registry_and_count_accounts():
    landscape, units, interventions, budget = grid()
    assert landscape.shape == (2, 3)
    assert landscape.cell_area == 4
    assert landscape.domain_area == 24
    assert units.ids == (0, 1, 2, 3, 4, 5)
    for unit_id, cell in enumerate(((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2))):
        assert units.cell(unit_id) == cell
        assert units.unit_id(*cell) == unit_id
    assert Units((2, 3)).ids == units.ids
    assert INTERVENTIONS["restore"] is Restore
    assert interventions["restore"].name == "restore"
    assert interventions["restore"].costs == {"selections": 1}
    assert budget.limits == {"selections": 3}
    for limits in ({"selections": -1}, {"selections": 1.5}, {"selections": np.inf}):
        with pytest.raises(ValueError):
            Budget(limits)
    for resistance in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError):
            Restore({1}, resistance)


def test_every_order_has_the_same_plan_state_and_balances():
    args = grid()
    choices = (("restore", 1), ("restore", 2), ("restore", 4))
    expected_plan = Plan(frozenset(choices))
    for order in permutations(choices):
        plan = Plan()
        for action in order:
            previous = plan
            plan = apply_action(*args, plan, action)
            assert previous.choices < plan.choices
        assert plan == expected_plan
        state = render(*args, plan)
        np.testing.assert_array_equal(state.layers["habitat"], [[1, 1, 1], [0, 1, 0]])
        np.testing.assert_array_equal(state.layers["resistance"], [[1, 2, 2], [20, 2, 20]])
        np.testing.assert_array_equal(cell_capacity(state), [[4, 4, 4], [0, 4, 0]])
        assert state.balances == {"selections": 0}
        assert state.cell_size == 2
        assert state.domain_area == 24
    initial = render(*args, Plan())
    np.testing.assert_array_equal(cell_capacity(initial), [[4, 0, 0], [0, 0, 0]])
    assert initial.balances == {"selections": 3}


def test_masks_and_invalid_actions_leave_the_plan_unchanged():
    args = grid()
    empty = Plan()
    assert action_mask(*args, empty) == {
        ("restore", 0): False,
        ("restore", 1): True,
        ("restore", 2): True,
        ("restore", 3): False,
        ("restore", 4): True,
        ("restore", 5): False,
    }
    selected = apply_action(*args, empty, ("restore", 1))
    assert not action_mask(*args, selected)[("restore", 1)]
    assert action_mask(*args, selected)[("restore", 2)]
    exhausted_args = (*args[:3], Budget({"selections": 1}))
    assert not any(action_mask(*exhausted_args, selected).values())
    missing_account_args = (*args[:3], Budget({}))
    assert not any(action_mask(*missing_account_args, empty).values())
    cases = [
        (args, empty, ("restore", 0)),  # already habitat
        (args, empty, ("restore", 3)),  # ineligible
        (args, selected, ("restore", 1)),  # already selected
        (exhausted_args, selected, ("restore", 2)),
        (missing_account_args, empty, ("restore", 1)),
        (args, empty, ("unknown", 1)),
        (args, empty, ("restore", -1)),
        (args, empty, ("restore", 6)),
    ]
    for inputs, plan, action in cases:
        before = plan.choices
        with pytest.raises(ValueError):
            apply_action(*inputs, plan, action)
        assert plan.choices == before
    for choices in ({("restore", 0)}, {("restore", 3)}, {("unknown", 1)}):
        with pytest.raises(ValueError):
            render(*args, Plan(choices))


def test_zero_gain_does_not_make_a_feasible_action_unavailable():
    landscape, units, _, budget = grid()
    args = (landscape, units, {"restore": Restore({5}, 2)}, budget)
    empty = Plan()
    action = ("restore", 5)
    assert action_mask(*args, empty)[action]
    after = render(*args, apply_action(*args, empty, action))
    before = render(*args, empty)

    # An illustrative local habitat measure: adjacent habitat pairs. The
    # isolated restoration has zero immediate gain in it, but is still allowed.
    def adjacent_pairs(habitat):
        return int((habitat[:, :-1] & habitat[:, 1:]).sum() + (habitat[:-1, :] & habitat[1:, :]).sum())

    assert adjacent_pairs(before.layers["habitat"]) == 0
    assert adjacent_pairs(after.layers["habitat"]) == 0
    assert after.layers["habitat"][1, 2]
    assert after.balances == {"selections": 2}


def test_inputs_plans_and_rendered_results_do_not_share_mutable_state():
    habitat = np.array([[1, 0]], dtype=bool)
    resistance = np.array([[1.0, 20.0]])
    eligible = {1}
    limits = {"selections": 1}
    choices = {("restore", 1)}
    landscape = connectivity_landscape(habitat, resistance, 2)
    restore = Restore(eligible, 2)
    budget = Budget(limits)
    plan = Plan(choices)
    habitat[:] = False
    resistance[:] = 99
    eligible.clear()
    limits["selections"] = 99
    choices.clear()
    np.testing.assert_array_equal(landscape.layers["habitat"], [[1, 0]])
    np.testing.assert_array_equal(landscape.layers["resistance"], [[1, 20]])
    assert restore.eligible == frozenset({1})
    assert budget.limits == {"selections": 1}
    assert plan.choices == frozenset({("restore", 1)})
    state = render(landscape, Units(landscape.shape), {"restore": restore}, budget, plan)
    for array in (
        landscape.layers["habitat"],
        landscape.layers["resistance"],
        state.layers["habitat"],
        state.layers["resistance"],
        cell_capacity(state),
    ):
        with pytest.raises(ValueError):
            array.flat[0] = 0
    with pytest.raises(TypeError):
        budget.limits["selections"] = 2
    with pytest.raises(TypeError):
        state.balances["selections"] = 2
    with pytest.raises(AttributeError):
        plan.choices = frozenset()
    empty = Plan()
    assert empty.add(("restore", 1)) == plan
    assert empty.choices == frozenset()
