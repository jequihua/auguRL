"""The raster layers, cell capacities and restoration used for connectivity."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar
from weakref import WeakKeyDictionary

import numpy as np

from augurl.core import Landscape, RenderedState, SetLayers
from augurl.core.interventions import INTERVENTIONS


def _encode_resistance(values):
    return np.where(np.isnan(values), 0.0, values)


_OBSERVATION_LAYERS = {"habitat": np.asarray, "resistance": _encode_resistance}
CONNECTIVITY_LAYERS = tuple(_OBSERVATION_LAYERS)


def connectivity_landscape(habitat, resistance, cell_size) -> Landscape:
    """Build the two layers on a square-cell grid, with NaN marking barriers."""
    habitat = np.asarray(habitat)
    resistance = np.asarray(resistance, dtype=float)
    if habitat.shape != resistance.shape:
        raise ValueError("habitat and resistance must have the same shape")
    if habitat.ndim != 2 or not habitat.size:
        raise ValueError("landscape layers must be nonempty two-dimensional arrays")
    if not np.isin(habitat, (0, 1)).all():
        raise ValueError("habitat must contain only boolean or 0/1 values")
    habitat = habitat.astype(bool, copy=False)
    landscape = Landscape(
        habitat.shape, cell_size, {"habitat": habitat, "resistance": resistance}, observation_layers=_OBSERVATION_LAYERS
    )
    resistance = landscape.layers["resistance"]
    if np.isinf(resistance).any() or (resistance <= 0).any():
        raise ValueError("resistance must be positive, with NaN only for barriers")
    if np.isnan(resistance[landscape.layers["habitat"]]).any():
        raise ValueError("habitat cannot occupy a NaN resistance barrier")
    return landscape


def connectivity_from_rasters(rasters, cell_size) -> Landscape:
    """Normalize the two case rasters together, giving habitat a resistance of one."""
    habitat = rasters["habitat"]
    if not np.isin(habitat.compressed(), (0, 1)).all():
        raise ValueError("habitat: usable cells must contain only 0 or 1")
    outside = np.ma.getmaskarray(habitat)
    habitat = np.asarray(habitat.filled(0), dtype=bool)
    resistance = rasters["resistance"].astype(float).filled(np.nan)
    resistance[~np.isfinite(resistance) | (resistance <= 0) | outside] = np.nan
    resistance[habitat] = 1
    return connectivity_landscape(habitat, resistance, cell_size)


_derived_capacities = WeakKeyDictionary()


def cell_capacity(state) -> np.ndarray:
    """Use supplied cell capacities or derive them once per rendered state."""
    if "capacity" in state.layers:
        return state.layers["capacity"]
    if type(state) is RenderedState:
        cached = _derived_capacities.get(state)
        if cached is not None:
            return cached
    area = state.cell_size * state.cell_size
    capacity = np.asarray(state.layers["habitat"], dtype=float) * area
    capacity.flags.writeable = False
    if type(state) is RenderedState:
        return _derived_capacities.setdefault(state, capacity)
    return capacity


def patch_capacity(state) -> np.ndarray:
    """Return the capacity raster for a graph whose patches contain only habitat."""
    habitat = state.layers["habitat"]
    capacity = np.asarray(cell_capacity(state), float)
    if (
        capacity.shape != habitat.shape
        or not np.isfinite(capacity).all()
        or (capacity < 0).any()
        or (capacity[~habitat] != 0).any()
    ):
        raise ValueError("capacity must have the habitat shape, be finite and nonnegative, and be zero outside habitat")
    return capacity


@dataclass(frozen=True)
class Restore(SetLayers):
    values: Mapping = field(init=False, repr=False)
    habitat_resistance: float
    name: ClassVar[str] = "restore"

    def __post_init__(self):
        resistance = float(self.habitat_resistance)
        if not math.isfinite(resistance) or resistance <= 0:
            raise ValueError("habitat resistance must be finite and positive")
        object.__setattr__(self, "habitat_resistance", resistance)
        object.__setattr__(self, "values", {"habitat": True, "resistance": resistance})
        super().__post_init__()

    def restored_cells(self, units, unit_id: int):
        """A subclass changing the habitat footprint must declare its cells here."""
        return super().covered_cells(units, unit_id)

    def covered_cells(self, units, unit_id: int):
        return self.restored_cells(units, unit_id)

    def changes(self, layers, units, unit_id: int) -> bool:
        return bool(np.any(layers["habitat"].flat[self.restored_cells(units, unit_id)] == 0))


INTERVENTIONS[Restore.name] = Restore
