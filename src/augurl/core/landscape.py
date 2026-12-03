"""Array inputs on one square-cell grid."""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from numbers import Integral
from types import MappingProxyType

import numpy as np


def _grid_layers(layers, shape, *, copy):
    """Snapshot each raster, sharing a previous snapshot when copying a state."""
    frozen = {}
    for name, values in layers.items():
        if not isinstance(name, str) or not name:
            raise ValueError("layer names must be nonempty strings")
        array = np.asarray(values)
        if array.shape != shape:
            raise ValueError(f"layer {name!r} must have grid shape {shape}")
        if array.dtype.kind not in "biufc":
            raise ValueError(f"layer {name!r} must be numeric")
        # A read-only view can still have a mutable backing buffer.
        if copy or not isinstance(array.base, bytes):
            array = np.ndarray(shape, dtype=array.dtype, buffer=array.tobytes())
        frozen[name] = array
    return MappingProxyType(frozen)


@dataclass(frozen=True, eq=False)
class Landscape:
    """A square-cell grid with named raster layers.

    Parameters
    ----------
    shape : tuple[int, int]
        Number of rows and columns, each at least one.
    cell_size : float
        Side length of one cell in grid distance units, such as metres.
        Must be finite and positive.
    layers : Mapping[str, numpy.ndarray]
        Numeric or boolean raster for each layer name. Each raster must
        have the grid shape. The landscape keeps a read-only copy.
    observation_layers : Mapping[str, Callable], optional
        Function for each layer to include in a raster observation, in
        observation order. Each function takes the named raster and returns
        its encoded array. Defaults to an empty mapping.
    """

    shape: tuple[int, int]
    cell_size: float
    layers: Mapping[str, np.ndarray]
    observation_layers: Mapping[str, Callable[[np.ndarray], np.ndarray]] = field(default_factory=dict)

    def __post_init__(self):
        shape = tuple(self.shape)
        if len(shape) != 2 or any(isinstance(n, bool) or not isinstance(n, Integral) or n <= 0 for n in shape):
            raise ValueError("landscape layers must be nonempty two-dimensional arrays")
        shape = tuple(int(n) for n in shape)
        size = float(self.cell_size)
        if not math.isfinite(size) or size <= 0:
            raise ValueError("cell size must be finite and positive")
        if not math.isfinite(size * size * math.prod(shape)):
            raise ValueError("cell size must give a finite domain area")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "cell_size", size)
        object.__setattr__(self, "layers", _grid_layers(self.layers, shape, copy=True))
        encoders = dict(self.observation_layers)
        for name, encode in encoders.items():
            if name not in self.layers:
                raise ValueError(f"unknown observation layer: {name!r}")
            if not callable(encode):
                raise ValueError(f"observation layer {name!r} needs a callable encoder")
        object.__setattr__(self, "observation_layers", MappingProxyType(encoders))

    def __reduce__(self):
        # Rebuild the read-only arrays and mapping when a grid travels to a worker.
        return type(self), (self.shape, self.cell_size, dict(self.layers), dict(self.observation_layers))

    @property
    def cell_area(self) -> float:
        """Area of one cell in squared grid distance units."""
        return self.cell_size * self.cell_size

    @property
    def domain_area(self) -> float:
        """Area of all cells in squared grid distance units."""
        return math.prod(self.shape) * self.cell_area
