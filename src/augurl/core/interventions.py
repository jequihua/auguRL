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
    """The eligible units and account charges shared by interventions.

    To use a subclass in a problem, give it a `name`, a `changes` method
    that tests a unit against the original layers, and an `apply` method
    that updates the working layers or the set of protected units.

    Parameters
    ----------
    eligible : frozenset[int]
        IDs of units on which this intervention is allowed.
    costs : Mapping[str, int | float | str], optional
        Charge per choice for each account, in that account's units. Give
        a fixed nonnegative amount or the name of a unit attribute that
        supplies it. The default charges one selection.
    """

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
        """Check the eligible unit IDs and the attributes named in the costs.

        Parameters
        ----------
        units : Units
            Units that must contain every eligible ID and every named cost
            attribute. All values in a cost attribute must be nonnegative.
        """
        for unit_id in self.eligible:
            units.index(unit_id)
        for cost in self.costs.values():
            if isinstance(cost, str):
                if cost not in units.attributes:
                    raise ValueError(f"unknown cost attribute: {cost!r}")
                if np.any(units.attributes[cost] < 0):
                    raise ValueError(f"cost attribute {cost!r} must be nonnegative")

    def charges(self, units, unit_id: int) -> dict[str, int | float]:
        """Look up the charge to each account for choosing one unit.

        Parameters
        ----------
        units : Units
            Units supplying any attributes named in the costs.
        unit_id : int
            ID of the unit to price.

        Returns
        -------
        dict[str, int | float]
            Fixed charges and attribute values keyed by account name, in
            each account's units.
        """
        index = units.index(unit_id)
        return {
            account: units.attributes[cost][index].item() if isinstance(cost, str) else cost
            for account, cost in self.costs.items()
        }


@dataclass(frozen=True)
class SetLayers(Intervention):
    """An intervention that sets layer values where a unit covers at least half a cell.

    Parameters
    ----------
    eligible : frozenset[int]
        IDs of units eligible for the change.
    values : Mapping[str, bool | int | float | complex]
        New value for each named layer. Each layer must be able to store
        its value exactly.
    costs : Mapping[str, int | float | str], optional
        Charge to each account per choice, in that account's units. Give a
        fixed amount or a unit attribute name. Defaults to one selection.
    """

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
        """Check that each target layer can store its new value exactly.

        Parameters
        ----------
        layers : Mapping[str, numpy.ndarray]
            Named rasters that must include all layers in `values`.
        """
        for name in self.values:
            self._value_for(name, layers)

    def covered_cells(self, units, unit_id: int):
        """Find the cells where one unit meets the half-coverage threshold.

        Parameters
        ----------
        units : Units
            Units supplying cell footprints and covered fractions.
        unit_id : int
            ID of the unit whose footprint to test.

        Returns
        -------
        numpy.ndarray
            Flat row-major indices of cells at least half covered by this unit.
        """
        cells, fractions = units.footprint(unit_id)
        return cells[fractions >= 0.5]

    def changes(self, layers, units, unit_id: int) -> bool:
        """Check whether applying this intervention would change a layer value.

        Parameters
        ----------
        layers : Mapping[str, numpy.ndarray]
            Named rasters to compare with the target values.
        units : Units
            Units supplying cell footprints.
        unit_id : int
            ID of the unit to test.

        Returns
        -------
        bool
            Whether a target differs in any cell at least half covered by the unit.
        """
        cells = self.covered_cells(units, unit_id)
        for name in self.values:
            current = layers[name].flat[cells]
            if not _same_value(current, self._value_for(name, layers)).all():
                return True
        return False

    def apply(self, layers, protected_units, units, unit_id: int) -> None:
        """Write the target values in cells at least half covered by the unit.

        Parameters
        ----------
        layers : Mapping[str, numpy.ndarray]
            Named writable rasters to update in place.
        protected_units : set[int]
            Set of protected unit IDs, unused by this intervention.
        units : Units
            Units supplying cell footprints.
        unit_id : int
            ID of the unit whose cells to update.
        """
        cells = self.covered_cells(units, unit_id)
        for name in self.values:
            layers[name].flat[cells] = self._value_for(name, layers)


@dataclass(frozen=True)
class Protect(Intervention):
    """An intervention that adds a unit to the set under protection.

    Parameters
    ----------
    eligible : frozenset[int]
        IDs of units eligible for protection.
    costs : Mapping[str, int | float | str], optional
        Charge to each account per choice, in that account's units. Give a
        fixed amount or a unit attribute name. Defaults to one selection.
    """

    name: ClassVar[str] = "protect"

    def changes(self, layers, units, unit_id: int) -> bool:
        """Treat the first choice to protect a unit as a change.

        Parameters
        ----------
        layers : Mapping[str, numpy.ndarray]
            Landscape layers, unused for this check.
        units : Units
            Planning units, unused for this check.
        unit_id : int
            ID of the unit proposed for protection.

        Returns
        -------
        bool
            Always `True`, even when the footprint covers too little of
            any cell to meet the protection threshold. The action mask
            checks eligibility, affordability and repeated choices separately.
        """
        # A first designation is meaningful even below the credit threshold.
        return True

    def apply(self, layers, protected_units, units, unit_id: int) -> None:
        """Add the unit ID to the set under protection.

        Parameters
        ----------
        layers : Mapping[str, numpy.ndarray]
            Landscape layers, unused by this intervention.
        protected_units : set[int]
            Set of protected unit IDs to update in place.
        units : Units
            Planning units, unused when recording the ID.
        unit_id : int
            ID of the unit to protect.
        """
        protected_units.add(unit_id)


INTERVENTIONS = {SetLayers.name: SetLayers, Protect.name: Protect}
