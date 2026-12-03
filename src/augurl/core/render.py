"""The single path from a set of choices to a landscape state."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from types import MappingProxyType

import numpy as np

from .budget import Budget
from .interventions import Intervention, SetLayers
from .landscape import Landscape, _grid_layers
from .plan import Action, Plan
from .units import Units


@dataclass(frozen=True, eq=False)
class RenderedState:
    """The layers, account balances and protection that result from a plan.

    Attributes
    ----------
    shape : tuple[int, int]
        Number of grid rows and columns.
    layers : Mapping[str, numpy.ndarray]
        Read-only rasters after applying all choices, keyed by layer name.
    balances : Mapping[str, int | float]
        Amount left in each account, in that account's units.
    cell_size : float
        Side length of one square cell in grid distance units, such as metres.
    designation_coverage : numpy.ndarray
        Fraction of each cell covered by protected units, between zero and one.
    protected_cells : numpy.ndarray
        Boolean grid marking cells whose coverage meets the protection threshold.
    protected_units : frozenset[int]
        IDs of units under protection, even if their cells fall below the threshold.
    """

    shape: tuple[int, int]
    layers: Mapping[str, np.ndarray]
    balances: Mapping[str, int | float]
    cell_size: float
    designation_coverage: np.ndarray
    protected_cells: np.ndarray
    protected_units: frozenset[int]

    def __post_init__(self):
        # A copied state can replace one layer while sharing the frozen rest.
        object.__setattr__(self, "layers", _grid_layers(self.layers, self.shape, copy=False))

    @property
    def domain_area(self) -> float:
        """Area of the whole grid in squared grid distance units."""
        return math.prod(self.shape) * self.cell_size * self.cell_size


def _available(action, units, interventions, layers, balances, choices) -> bool:
    # Plan validates the pair before an untrusted action reaches this helper.
    name, unit_id = action
    intervention = interventions.get(name)
    if intervention is None or unit_id not in intervention.eligible or action in choices:
        return False
    return intervention.changes(layers, units, unit_id) and all(
        account in balances and balances[account] >= Fraction(str(cost))
        for account, cost in intervention.charges(units, unit_id).items()
    )


def _render(landscape, units, interventions, budget, plan, protection_coverage_threshold):
    if units.shape != landscape.shape:
        raise ValueError("units and landscape must have the same shape")
    threshold = float(protection_coverage_threshold)
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("protection coverage threshold must be finite, above 0 and at most 1")
    for name, intervention in interventions.items():
        if name != intervention.name:
            raise ValueError("intervention key must match its registered name")
        intervention.validate(units)
        if isinstance(intervention, SetLayers):
            intervention.validate_layers(landscape.layers)
    layers = {name: array.copy() for name, array in landscape.layers.items()}
    # Exact decimal-spelling arithmetic keeps 0.1 + 0.2 within a 0.3 budget,
    # without an overspending tolerance or independently rounded charges.
    balances = {account: Fraction(str(limit)) for account, limit in budget.limits.items()}
    protected_units = set()
    for action in sorted(plan.choices):
        # Effect eligibility is against the baseline. Distinct half-cell
        # effects retain their own treatment and cost in either order.
        if not _available(action, units, interventions, landscape.layers, balances, ()):
            raise ValueError(f"unavailable action: {action!r}")
        name, unit_id = action
        intervention = interventions[name]
        intervention.apply(layers, protected_units, units, unit_id)
        for account, cost in intervention.charges(units, unit_id).items():
            balances[account] -= Fraction(str(cost))
    coverage = units.coverage(protected_units)
    protected_cells = coverage >= threshold
    coverage.flags.writeable = False
    protected_cells.flags.writeable = False
    public_balances = {
        account: int(value) if value.denominator == 1 else float(value) for account, value in balances.items()
    }
    state = RenderedState(
        landscape.shape,
        layers,
        MappingProxyType(public_balances),
        landscape.cell_size,
        coverage,
        protected_cells,
        frozenset(protected_units),
    )
    return state, balances


def render(
    landscape: Landscape,
    units: Units,
    interventions: Mapping[str, Intervention],
    budget: Budget,
    plan: Plan,
    *,
    protection_coverage_threshold: float = 0.30,
) -> RenderedState:
    """Apply a plan to copies of the landscape layers and account balances.

    Apply choices in sorted order. Each unit must be eligible, its intervention's
    `changes` method must accept it on the original layers, and the remaining
    balances must cover its charges. Protection records the unit ID even when
    its footprint falls below the cell protection threshold.

    Parameters
    ----------
    landscape : Landscape
        Grid and original layers on which to apply the plan.
    units : Units
        Unit IDs, footprints and attributes on the same grid.
    interventions : Mapping[str, Intervention]
        Allowed interventions keyed by their registered names.
    budget : Budget
        Initial limits in each account's units.
    plan : Plan
        Choices to validate and apply.
    protection_coverage_threshold : float, optional
        Minimum fraction of a cell covered by protected units for the
        cell to count as protected. Must be above zero and at most one.
        Defaults to 0.30.

    Returns
    -------
    RenderedState
        Layers and remaining balances, with the protected unit IDs,
        fractions covered and mask of cells that meet the threshold.
    """
    return _render(landscape, units, interventions, budget, plan, protection_coverage_threshold)[0]


def action_mask(
    landscape: Landscape,
    units: Units,
    interventions: Mapping[str, Intervention],
    budget: Budget,
    plan: Plan,
    *,
    protection_coverage_threshold: float = 0.30,
) -> dict[Action, bool]:
    """Check which choices can be added to a plan.

    Parameters
    ----------
    landscape : Landscape
        Grid whose original layers are passed to the intervention's `changes` method.
    units : Units
        Unit IDs, footprints and attributes on the same grid.
    interventions : Mapping[str, Intervention]
        Allowed interventions keyed by their registered names.
    budget : Budget
        Initial limits from which the plan's charges are deducted.
    plan : Plan
        Choices already made.
    protection_coverage_threshold : float, optional
        Minimum protected fraction for a cell when rendering the plan,
        above zero and at most one. Defaults to 0.30.

    Returns
    -------
    dict[tuple[str, int], bool]
        One entry per intervention and unit, sorted by intervention name
        then in the supplied unit order. A choice is available if it is new,
        eligible, affordable and accepted by the intervention's `changes` method.
        For protection, that method accepts the unit regardless of cell coverage.
    """
    _, balances = _render(landscape, units, interventions, budget, plan, protection_coverage_threshold)
    assert units.ids is not None
    mask = dict.fromkeys(product(sorted(interventions), units.ids), False)
    for name, intervention in interventions.items():
        for unit_id in intervention.eligible:
            action = (name, unit_id)
            mask[action] = _available(action, units, interventions, landscape.layers, balances, plan.choices)
    return mask


def apply_action(
    landscape: Landscape,
    units: Units,
    interventions: Mapping[str, Intervention],
    budget: Budget,
    plan: Plan,
    action: Action,
    *,
    protection_coverage_threshold: float = 0.30,
) -> Plan:
    """Add an eligible, affordable choice to a plan.

    Parameters
    ----------
    landscape : Landscape
        Grid whose original layers are passed to the intervention's `changes` method.
    units : Units
        Unit IDs, footprints and attributes on the same grid.
    interventions : Mapping[str, Intervention]
        Allowed interventions keyed by their registered names.
    budget : Budget
        Initial account limits used to check the total charges.
    plan : Plan
        Choices already made.
    action : tuple[str, int]
        Intervention name and unit ID to add.
    protection_coverage_threshold : float, optional
        Minimum protected fraction for a cell when rendering the plan,
        above zero and at most one. Defaults to 0.30.

    Returns
    -------
    Plan
        A new plan containing the original choices and the added choice.

    Raises
    ------
    ValueError
        The choice is unknown, already present, or ineligible for the unit.
        The intervention's `changes` method rejects it on the original layers,
        or the remaining balances do not cover its charges.
    """
    (action,) = Plan((action,)).choices
    _, balances = _render(landscape, units, interventions, budget, plan, protection_coverage_threshold)
    if not _available(action, units, interventions, landscape.layers, balances, plan.choices):
        raise ValueError(f"unavailable action: {action!r}")
    return plan.add(action)
