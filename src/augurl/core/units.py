"""Stable unit IDs, numeric columns and flat, precomputed cell footprints."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Integral
from types import MappingProxyType

import numpy as np


def _coverage(cells, fractions, size):
    """Sum each cell once, with the same rounding for validation and rendering."""
    result = np.zeros(size)
    order = np.argsort(cells)
    unique, starts = np.unique(cells[order], return_index=True)
    for cell, start, end in zip(unique, starts, (*starts[1:], len(cells)), strict=False):
        result[cell] = math.fsum(fractions[order[start:end]])
    return result


def as_id(value) -> int:
    """Validate a nonnegative integer unit or grid ID and return a plain int."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("unit ID must be a nonnegative integer")
    return int(value)


@dataclass(frozen=True, eq=False)
class Units:
    """Without footprint arguments, every grid cell is one full-cell unit.

    Supplied IDs keep their caller order. ``cells`` are flattened row-major
    grid indices; ``starts`` has one offset per unit plus the final array
    length. Numeric attribute columns follow the ID order. All arrays are
    copied and made read-only; no per-unit footprint objects are retained.
    """

    shape: tuple[int, int]
    ids: tuple[int, ...] | None = None
    cells: np.ndarray | None = None
    fractions: np.ndarray | None = None
    starts: np.ndarray | None = None
    attributes: Mapping[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        shape = tuple(self.shape)
        if len(shape) != 2 or any(as_id(n) == 0 for n in shape):
            raise ValueError("units need a positive two-dimensional shape")
        shape = tuple(int(n) for n in shape)
        size = shape[0] * shape[1]
        supplied = (self.cells is not None, self.fractions is not None, self.starts is not None)
        if any(supplied) and not all(supplied):
            raise ValueError("footprints need cells, fractions and starts together")
        if all(supplied):
            if self.ids is None:
                raise ValueError("supplied footprints need caller unit IDs")
            ids = tuple(as_id(value) for value in self.ids)
            cells = np.asarray(self.cells)
            starts = np.asarray(self.starts)
            fractions = np.array(self.fractions, dtype=float, copy=True)
            if cells.ndim != 1 or (cells.size and cells.dtype.kind not in "iu"):
                raise ValueError("footprint cells must be flat integer grid indices")
            if np.any(cells < 0) or np.any(cells >= size):
                raise ValueError("footprint cell is outside the grid")
            if (
                fractions.shape != cells.shape
                or not np.isfinite(fractions).all()
                or ((fractions <= 0) | (fractions > 1)).any()
            ):
                raise ValueError("footprint fractions must be finite, above 0 and at most 1")
            if (
                starts.ndim != 1
                or starts.dtype.kind not in "iu"
                or len(starts) != len(ids) + 1
                or starts[0] != 0
                or starts[-1] != len(cells)
                or np.any(starts[1:] <= starts[:-1])
            ):
                raise ValueError("footprint starts must delimit one nonempty footprint per unit")
            cells = np.array(cells, dtype=np.intp, copy=True)
            starts = np.array(starts, dtype=np.intp, copy=True)
            for start, end in zip(starts[:-1], starts[1:], strict=True):
                if len(np.unique(cells[start:end])) != end - start:
                    raise ValueError("a footprint contains the same cell twice in one unit")
            # Allow shared-edge rounding while preserving each polygon's fraction
            # and the inclusive half-coverage restoration rule.
            if np.any(_coverage(cells, fractions, size) > 1 + 1e-6):
                raise ValueError("footprint fractions over all units sum to more than 1 + 1e-6 in a cell")
        else:
            ids = tuple(range(size)) if self.ids is None else tuple(as_id(i) for i in self.ids)
            if len(ids) != size:
                raise ValueError("cell units need one ID per grid cell")
            cells = np.arange(size, dtype=np.intp)
            fractions = np.ones(size)
            starts = np.arange(size + 1, dtype=np.intp)
        if len(set(ids)) != len(ids):
            raise ValueError("unit IDs must be unique")
        attributes = {}
        for name, values in self.attributes.items():
            if not isinstance(name, str) or not name:
                raise ValueError("attribute names must be nonempty strings")
            column = np.asarray(values)
            if column.shape != (len(ids),) or column.dtype.kind not in "iuf":
                raise ValueError(f"attribute {name!r} needs one numeric value per unit")
            column = np.array(column, copy=True)
            if not np.isfinite(column).all():
                raise ValueError(f"attribute {name!r} must be finite")
            column.flags.writeable = False
            attributes[name] = column
        for name, array in (("cells", cells), ("fractions", fractions), ("starts", starts)):
            array.flags.writeable = False
            object.__setattr__(self, name, array)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "ids", ids)
        object.__setattr__(self, "attributes", MappingProxyType(attributes))
        self._indices: Mapping[int, int]
        object.__setattr__(self, "_indices", MappingProxyType({value: i for i, value in enumerate(ids)}))

    def index(self, unit_id: int) -> int:
        unit_id = as_id(unit_id)
        if unit_id not in self._indices:
            raise ValueError(f"unknown unit ID: {unit_id}")
        return self._indices[unit_id]

    def footprint(self, unit_id: int) -> tuple[np.ndarray, np.ndarray]:
        index = self.index(unit_id)
        assert self.starts is not None and self.cells is not None and self.fractions is not None
        start, end = self.starts[index : index + 2]
        return self.cells[start:end], self.fractions[start:end]

    def cell(self, unit_id: int) -> tuple[int, int]:
        cells, fractions = self.footprint(unit_id)
        if len(cells) != 1 or fractions[0] != 1:
            raise ValueError("unit does not have a single full-cell footprint")
        return divmod(int(cells[0]), self.shape[1])

    def coverage(self, unit_ids) -> np.ndarray:
        assert self.ids is not None
        assert self.starts is not None and self.cells is not None and self.fractions is not None
        selected = np.zeros(len(self.ids), dtype=bool)
        for unit_id in unit_ids:
            selected[self.index(unit_id)] = True
        entries = np.repeat(selected, np.diff(self.starts))
        coverage = _coverage(self.cells[entries], self.fractions[entries], self.shape[0] * self.shape[1]).reshape(
            self.shape
        )
        return np.minimum(coverage, 1, out=coverage)

    def unit_id(self, row: int, column: int) -> int:
        row, column = as_id(row), as_id(column)
        if row >= self.shape[0] or column >= self.shape[1]:
            raise ValueError("cell is outside the units grid")
        cell = row * self.shape[1] + column
        matches = np.flatnonzero((self.cells == cell) & (self.fractions == 1))
        if len(matches) == 1:
            assert self.starts is not None and self.ids is not None
            index = int(np.searchsorted(self.starts, matches[0], side="right") - 1)
            if self.starts[index + 1] - self.starts[index] == 1:
                return self.ids[index]
        raise ValueError("cell does not identify a single full-cell unit")
