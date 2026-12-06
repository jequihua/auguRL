"""Generate small projected restoration cases without external data."""

from numbers import Integral
from pathlib import Path
from typing import cast

import numpy as np
import rasterio
import shapefile
from rasterio import Affine
from rasterio.crs import CRS


def write_synthetic_case(folder: str | Path, size: int, seed: int) -> Path:
    """Write a square restoration case with two patches and four candidates.

    Parameters
    ----------
    folder : str or Path
        New or empty case folder. Its name prefixes the input files.
    size : int
        Number of one-metre cells along each side, at least three.
    seed : int
        Nonnegative random seed for the patch rows, resistance values,
        four distinct one-cell candidate polygons and restoration costs.

    Returns
    -------
    Path
        Folder containing the habitat, resistance and cost rasters and the
        projected candidate shapefile.

    Raises
    ------
    ValueError
        The side length is not an integer of at least three cells or the
        random seed is invalid.
    FileExistsError
        The case folder already contains files or subfolders.
    """
    if isinstance(size, bool) or not isinstance(size, Integral) or size < 3:
        raise ValueError("size must be an integer of at least 3 cells per side")
    size = int(size)
    rng = np.random.default_rng(seed)
    habitat = np.zeros((size, size), dtype=np.uint8)
    # Opposite edges keep the patches separate even with diagonal adjacency.
    habitat[rng.integers(size, size=2), [0, size - 1]] = 1
    resistance = rng.integers(2, 10, size=habitat.shape, dtype=np.uint8)
    resistance[habitat == 1] = 1
    cells = rng.choice(np.flatnonzero(habitat == 0), size=4, replace=False)
    cost = np.array([100, 250, 900], dtype=np.uint16)[rng.integers(3, size=habitat.shape)]

    case = Path(folder)
    case.mkdir(parents=True, exist_ok=True)
    if any(case.iterdir()):
        raise FileExistsError(f"case folder must be empty: {case}")
    crs = CRS.from_epsg(3035)
    transform = Affine(1, 0, 0, 0, -1, size)
    for layer, values in (("habitat", habitat), ("resistance", resistance), ("cost", cost)):
        with rasterio.open(
            case / f"{case.name}_{layer}.tif",
            "w",
            driver="GTiff",
            height=size,
            width=size,
            count=1,
            dtype=values.dtype,
            crs=crs,
            transform=transform,
        ) as raster:
            raster.write(values, 1)

    path = case / f"{case.name}_candidates.shp"
    with shapefile.Writer(str(path), shapeType=shapefile.POLYGON) as target:
        writer = cast(shapefile.Writer, target)  # PyShp types __enter__ as its base class even though it returns self.
        writer.field("id", "N", decimal=0)  # pyright: ignore[reportArgumentType]  # PyShp's @wraps hides bound self.
        for unit_id, cell in enumerate(cells):
            row, col = divmod(int(cell), size)
            left, top = col, size - row
            right, bottom = left + 1, top - 1
            writer.poly([[(left, top), (right, top), (right, bottom), (left, bottom), (left, top)]])
            writer.record(unit_id)
    path.with_suffix(".prj").write_text(crs.to_wkt(), encoding="utf-8")
    return case
