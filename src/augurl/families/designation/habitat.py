"""Feature amounts summed over protected units, without raster threshold credit."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from time import perf_counter
from types import MappingProxyType
from typing import ClassVar

import numpy as np

from augurl.core.units import as_id
from augurl.evaluate.base import Indicators


def habitat_indicator_name(feature: str) -> str:
    """Keep arbitrary feature labels separate from connectivity indicators."""
    return f"habitat:{feature}"


def _protected_amounts(evaluator, state):
    indices = evaluator._indices
    if indices is None:
        raise RuntimeError("prepare the habitat evaluator before evaluation")
    protected = evaluator.initially_protected | state.protected_units
    if not protected <= indices.keys():
        raise ValueError("protected unit is missing from the amounts table")
    # Sort row indices so the same set has the same summation order.
    rows = sorted(indices[unit_id] for unit_id in protected)
    with np.errstate(over="ignore"):
        return evaluator.amounts[rows].sum(axis=0)


@dataclass(frozen=True, eq=False)
class HabitatEvaluator:
    """A scorer that credits feature amounts for each protected unit once.

    Attributes
    ----------
    amounts : numpy.ndarray
        Finite, nonnegative habitat amounts. Each row corresponds to a unit
        in the prepared problem's unit order. Each column corresponds to a feature.
    features : tuple[str, ...]
        Distinct nonempty feature labels, in column order.
    initially_protected : frozenset[int]
        Unit IDs credited before any choices. Additional protection on a unit
        already credited does not count its amount twice.
    _indices : Mapping[int, int] or None
        Internal lookup from prepared unit IDs to row positions in the amounts table.
    """

    amounts: np.ndarray
    features: tuple[str, ...]
    initially_protected: frozenset[int] = frozenset()
    name = "habitat"
    required_layers: ClassVar[tuple[str, ...]] = ()
    _indices: Mapping[int, int] | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        features = tuple(self.features)
        if (
            not features
            or any(not isinstance(name, str) or not name for name in features)
            or len(set(features)) != len(features)
        ):
            raise ValueError("features must have unique nonempty names")
        amounts = np.array(self.amounts, dtype=float, copy=True)
        if amounts.ndim != 2 or amounts.shape[1] != len(features) or not len(amounts):
            raise ValueError("amounts need one row per unit and one column per feature")
        if not np.isfinite(amounts).all() or (amounts < 0).any():
            raise ValueError("amounts must be finite and nonnegative")
        amounts.flags.writeable = False
        object.__setattr__(self, "amounts", amounts)
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "initially_protected", frozenset(as_id(i) for i in self.initially_protected))

    @property
    def provides(self) -> tuple[str, ...]:
        """The `habitat:<feature>` signal names in table-column order."""
        return tuple(habitat_indicator_name(feature) for feature in self.features)

    @property
    def settings(self) -> dict[str, int]:
        # Amounts, feature labels and existing protection are fixed inputs of
        # the prepared problem; caches never cross that problem boundary.
        """The number of initially protected units in this scorer's settings."""
        return {"initially_protected_units": len(self.initially_protected)}

    def prepare(self, problem) -> None:
        """Associate the rows of the amounts table with the problem's unit IDs.

        Parameters
        ----------
        problem : Problem
            Problem with one unit per table row, including all initially protected IDs.
        """
        if len(problem.units.ids) != len(self.amounts):
            raise ValueError("amounts need one row per unit")
        for unit_id in self.initially_protected:
            problem.units.index(unit_id)
        object.__setattr__(
            self, "_indices", MappingProxyType({unit_id: index for index, unit_id in enumerate(problem.units.ids)})
        )

    def evaluate(self, state) -> Indicators:
        """Sum each habitat feature across the union of protected units.

        Parameters
        ----------
        state : RenderedState
            Rendered state supplying the newly designated unit IDs and domain area.

        Returns
        -------
        Indicators
            One `habitat:<feature>` signal in amount units for each column.
            Each credited unit contributes its whole table row regardless of
            the fraction of a cell that it covers.
        """
        started = perf_counter()
        credited = _protected_amounts(self, state)
        return Indicators(
            values=dict(zip(self.provides, map(float, credited), strict=False)),
            units={name: "amount" for name in self.provides},
            domain_area=state.domain_area,
            route="habitat:protected_unit_sum",
            seconds=perf_counter() - started,
            settings=self.settings,
        )

    def close(self) -> None:
        """Finish using the scorer, which has no external resources to release."""
