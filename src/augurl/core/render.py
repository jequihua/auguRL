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
    """Validate and replay a plan on copies; no order-dependent history is used.

    Protection is reported as raw coverage, the thresholded cell mask, and selected unit IDs.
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
    """Availability by intervention name, then caller unit order."""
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
    """Add an available choice, or raise without changing the original plan."""
    (action,) = Plan((action,)).choices
    _, balances = _render(landscape, units, interventions, budget, plan, protection_coverage_threshold)
    if not _available(action, units, interventions, landscape.layers, balances, plan.choices):
        raise ValueError(f"unavailable action: {action!r}")
    return plan.add(action)
