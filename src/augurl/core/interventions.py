"""Registered footprint effects with fixed or unit-attribute account charges."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import ClassVar

import numpy as np

from .budget import amount
from .units import as_id


def _same_value(left, right):
    """Compare numeric values exactly, including matching NaN components."""

    def equal(a, b):
        return (a == b) | (np.isnan(a) & np.isnan(b))

    return equal(left.real, right.real) & equal(left.imag, right.imag)


@dataclass(frozen=True)
class Intervention:
    eligible: frozenset[int]
    costs: Mapping[str, int | float | str] = field(
        default_factory=lambda: {"selections": 1},
        kw_only=True,
    )

    def __post_init__(self):
        object.__setattr__(self, "eligible", frozenset(as_id(i) for i in self.eligible))
        costs = dict(self.costs)
        for account, cost in costs.items():
            if not isinstance(account, str) or not account:
                raise ValueError("cost account names must be nonempty strings")
            if isinstance(cost, str):
                if not cost:
                    raise ValueError("cost attribute name must be nonempty")
            else:
                costs[account] = amount(cost, f"cost for {account!r}")
        object.__setattr__(self, "costs", MappingProxyType(costs))

    def validate(self, units) -> None:
        for unit_id in self.eligible:
            units.index(unit_id)
        for cost in self.costs.values():
            if isinstance(cost, str):
                if cost not in units.attributes:
                    raise ValueError(f"unknown cost attribute: {cost!r}")
                if np.any(units.attributes[cost] < 0):
                    raise ValueError(f"cost attribute {cost!r} must be nonnegative")

    def charges(self, units, unit_id: int) -> dict[str, int | float]:
        index = units.index(unit_id)
        return {
            account: units.attributes[cost][index].item() if isinstance(cost, str) else cost
            for account, cost in self.costs.items()
        }


@dataclass(frozen=True)
class SetLayers(Intervention):
    """Set a scalar on each named raster wherever the unit covers at least half."""

    values: Mapping[str, bool | int | float | complex]
    name: ClassVar[str] = "set_layers"

    def __post_init__(self):
        super().__post_init__()
        values = {}
        for name, value in self.values.items():
            if not isinstance(name, str) or not name:
                raise ValueError("layer names must be nonempty strings")
            scalar = np.asarray(value)
            if scalar.ndim != 0 or scalar.dtype.kind not in "biufc":
                raise ValueError(f"value for layer {name!r} must be a numeric scalar")
            values[name] = scalar.item()
        object.__setattr__(self, "values", MappingProxyType(values))

    def _value_for(self, name, layers):
        if name not in layers:
            raise ValueError(f"unknown layer: {name!r}")
        dtype = layers[name].dtype
        value = self.values[name]
        scalar: np.ndarray[tuple[()], np.dtype[np.number | np.bool_]] = np.asarray(value)
        if scalar.dtype == dtype:
            return value
        with np.errstate(over="ignore", invalid="ignore"):
            stored = (scalar if dtype.kind == "c" else scalar.real).astype(dtype).item()
        if not _same_value(stored, value):
            raise ValueError(f"layer {name!r} cannot represent {value!r}")
        return stored

    def validate_layers(self, layers) -> None:
        for name in self.values:
            self._value_for(name, layers)

    def covered_cells(self, units, unit_id: int):
        cells, fractions = units.footprint(unit_id)
        return cells[fractions >= 0.5]

    def changes(self, layers, units, unit_id: int) -> bool:
        cells = self.covered_cells(units, unit_id)
        for name in self.values:
            current = layers[name].flat[cells]
            if not _same_value(current, self._value_for(name, layers)).all():
                return True
        return False

    def apply(self, layers, protected_units, units, unit_id: int) -> None:
        cells = self.covered_cells(units, unit_id)
        for name in self.values:
            layers[name].flat[cells] = self._value_for(name, layers)


@dataclass(frozen=True)
class Protect(Intervention):
    name: ClassVar[str] = "protect"

    def changes(self, layers, units, unit_id: int) -> bool:
        # A first designation is meaningful even below the credit threshold.
        return True

    def apply(self, layers, protected_units, units, unit_id: int) -> None:
        protected_units.add(unit_id)


INTERVENTIONS = {SetLayers.name: SetLayers, Protect.name: Protect}
