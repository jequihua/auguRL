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


@dataclass(frozen=True, eq=False)
class HabitatEvaluator:
    """Rows follow the prepared problem's unit order; columns follow features.

    Initial protection and selected protection form a set: a unit's table row
    is counted once, regardless of its cell coverage or its acquisition cost.
    Each feature is reported as ``habitat:<feature>`` in the common indicators.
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
        return tuple(habitat_indicator_name(feature) for feature in self.features)

    @property
    def settings(self) -> dict[str, int]:
        # Amounts, feature labels and existing protection are fixed inputs of
        # the prepared problem; caches never cross that problem boundary.
        return {"initially_protected_units": len(self.initially_protected)}

    def prepare(self, problem) -> None:
        if len(problem.units.ids) != len(self.amounts):
            raise ValueError("amounts need one row per unit")
        for unit_id in self.initially_protected:
            problem.units.index(unit_id)
        object.__setattr__(
            self, "_indices", MappingProxyType({unit_id: index for index, unit_id in enumerate(problem.units.ids)})
        )

    def evaluate(self, state) -> Indicators:
        started = perf_counter()
        if self._indices is None:
            raise RuntimeError("prepare the habitat evaluator before evaluation")
        protected = self.initially_protected | state.protected_units
        if not protected <= self._indices.keys():
            raise ValueError("protected unit is missing from the amounts table")
        # Sort row indices so the same set has the same summation order.
        rows = sorted(self._indices[unit_id] for unit_id in protected)
        with np.errstate(over="ignore"):
            credited = self.amounts[rows].sum(axis=0)
        return Indicators(
            values=dict(zip(self.provides, map(float, credited), strict=False)),
            units={name: "amount" for name in self.provides},
            domain_area=state.domain_area,
            route="habitat:protected_unit_sum",
            seconds=perf_counter() - started,
            settings=self.settings,
        )

    def close(self) -> None:
        """No external resources are retained."""
