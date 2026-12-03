"""Load a family's prepared case rasters and candidate polygons."""

import hashlib
import json
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import cast

import numpy as np
import rasterio
import shapefile
from rasterio.crs import CRS
from rasterio.errors import CRSError

from augurl.core import Budget, Landscape, Units
from augurl.evaluate import Evaluator
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import (
    CONNECTIVITY_LAYERS,
    Restore,
    connectivity_from_rasters,
)
from augurl.families.connectivity.recipe import ConnectivityRecipe
from augurl.objective import Objective, ObjectiveProtocol
from augurl.problem import Problem

from .footprints import load_footprints


@dataclass
class CaseIdentity:
    """Remember or verify the georeferenced inputs used for case training."""

    sha256: str | None = None

    def check(self, landscape, transform, crs, footprints):
        # source_hash covers all five shapefile components, including the DBF
        # attributes and projection. Raster values include GDAL's applied masks.
        grid = [landscape.shape, tuple(transform), crs.to_wkt(), footprints.source_hash]
        schema = [(name, layer.dtype.newbyteorder("<").str) for name, layer in landscape.layers.items()]
        # Saved connectivity identities used this implicit schema.
        if schema != list(zip(CONNECTIVITY_LAYERS, ("|b1", "<f8"), strict=False)):
            grid.append(schema)
        digest = hashlib.sha256(json.dumps(grid).encode())
        # NumPy's array type on Python 3.11 omits the buffer interface accepted by hashlib.
        update = cast(Callable[[np.ndarray], None], digest.update)
        for name, dtype in schema:
            update(np.ascontiguousarray(landscape.layers[name], dtype=dtype))
        update(np.ascontiguousarray(footprints.starts, dtype="<i8"))
        update(np.ascontiguousarray(footprints.cells, dtype="<i8"))
        update(np.ascontiguousarray(footprints.fractions, dtype="<f8"))
        actual = digest.hexdigest()
        if self.sha256 is not None and self.sha256 != actual:
            raise ValueError("case_folder inputs differ from the case used to compute first gains")
        self.sha256 = actual


def _projected_metres(crs, layer):
    if not crs:
        raise ValueError(f"{layer}: missing CRS")
    if not crs.is_projected or crs.linear_units_factor[1] != 1:
        raise ValueError(f"{layer}: CRS must be projected in metres")


def _same_crs(left, right):
    # Identical projection parameters are sufficient even when the
    # shapefile says 'unknown' and the GeoTIFF supplies a named system.
    return left == right or left.to_dict() == right.to_dict()


def _read_raster(path, layer):
    with rasterio.open(path) as source:
        _projected_metres(source.crs, layer)
        transform = source.transform
        if (
            not np.isfinite(tuple(transform)).all()
            or transform.a <= 0
            or transform.e != -transform.a
            or transform.b != 0
            or transform.d != 0
        ):
            raise ValueError(f"{layer}: cells must be square and north-up without rotation")
        if source.count != 1:
            raise ValueError(f"{layer}: expected one raster band")
        return source.read(1, masked=True), source.crs, transform


def _case_rasters(case, layer_names):
    if isinstance(layer_names, str) or not isinstance(layer_names, Sequence) or not layer_names:
        raise ValueError("a case folder needs an ordered sequence of at least one layer name")
    for name in layer_names:
        if not isinstance(name, str) or not name or name in (".", "..") or any(char in name for char in "/\\:\x00"):
            raise ValueError(f"invalid layer name for a case folder: {name!r}")
    if len({Path(name) for name in layer_names}) != len(layer_names):
        raise ValueError("case folder layer names must be unique")

    first_name, *others = layer_names
    first, crs, transform = _read_raster(case / f"{case.name}_{first_name}.tif", first_name)
    rasters = {first_name: first}
    for name in others:
        raster, layer_crs, layer_transform = _read_raster(case / f"{case.name}_{name}.tif", name)
        if raster.shape != first.shape or layer_transform != transform or not _same_crs(crs, layer_crs):
            raise ValueError(f"{name}: layer must share the {first_name} grid and CRS")
        rasters[name] = raster
    return rasters, crs, transform


def _numeric_attributes(columns, numeric_fields):
    attributes, omitted = {}, []
    for name, values in columns.items():
        column = np.asarray(values)
        if name not in numeric_fields:
            reason = "non-numeric values"
        elif any(value is None for value in values):
            reason = "missing values"
        elif not np.isfinite(column).all():
            reason = "missing or non-finite values"
        else:
            attributes[name] = column
            continue
        omitted.append(f"{name!r} ({reason})")
    if omitted:
        warnings.warn("candidates: omitted attribute columns: " + ", ".join(omitted), UserWarning, stacklevel=4)
    return attributes


def _case_id_field(fields):
    return next((field for field in ("candidate_", "id") if field in fields), None)


def _dbf_id(value):
    # DBF decimal fields can contain whole IDs. Leave other values to core validation.
    if isinstance(value, (float, np.floating)) and np.isfinite(value) and value >= 0 and value == int(value):
        return int(value)
    return value


def load_problem(
    case_folder: str | Path,
    budget: int,
    recipe: ConnectivityRecipe | None = None,
    *,
    producer: Evaluator | None = None,
    objective: ObjectiveProtocol | None = None,
    cache_dir: str | Path | None = None,
    case_identity: CaseIdentity | None = None,
) -> Problem:
    """Load a restoration problem from habitat, resistance and candidate files.

    Habitat cells have resistance one. Missing habitat marks cells outside
    the domain, as does missing, non-finite or nonpositive resistance on
    non-habitat cells.

    Parameters
    ----------
    case_folder : str or Path
        Folder containing `<case>_habitat.tif`, `<case>_resistance.tif`
        and `<case>_candidates.shp` with its companion files. The resolved
        folder's name supplies `<case>`.
    budget : int
        Nonnegative number of selections. Restoring one unit costs one
        selection.
    recipe : ConnectivityRecipe or None
        Recipe for the reference scorer. Although the default is `None`,
        the reference scorer requires a recipe. You can omit it when
        supplying your own scorer.
    producer : Evaluator or None
        Existing scorer to use, or `None` to construct the reference
        scorer. On failure, a caller-supplied scorer stays with the caller.
    objective : ObjectiveProtocol or None
        Objective for scoring the plan. By default it uses the recipe's
        metric, or `PC` when a scorer is supplied without a recipe.
    cache_dir : str or Path or None
        Optional folder for the polygon footprint cache. Omit to keep
        footprints in memory only.
    case_identity : CaseIdentity or None
        Optional holder that records the input identity on the first load
        and checks subsequent loads against it.

    Returns
    -------
    Problem
        Prepared problem with one restoration intervention. Close the
        problem to release its scorer.

    Raises
    ------
    ValueError
        The budget is invalid, neither a producer nor a recipe was
        supplied, the reference scorer does not support the recipe,
        or a candidate would restore a cell outside the domain.
    """
    if isinstance(budget, bool) or not isinstance(budget, Integral) or budget < 0:
        raise ValueError("budget in selections must be a nonnegative integer")
    if producer is None and recipe is None:
        raise ValueError("recipe is required unless a producer is supplied")
    evaluator = ReferenceEvaluator(recipe) if producer is None else producer
    try:
        landscape, units = load_case(
            case_folder,
            CONNECTIVITY_LAYERS,
            connectivity_from_rasters,
            cache_dir=cache_dir,
            case_identity=case_identity,
        )
        assert units.ids is not None
        restore = Restore(frozenset(units.ids), habitat_resistance=1)
        resistance = landscape.layers["resistance"]
        for unit_id in units.ids:
            if np.isnan(resistance.flat[restore.restored_cells(units, unit_id)]).any():
                raise ValueError(f"candidates: restoration for ID {unit_id} enters outside cells")
        if objective is None:
            objective = Objective(recipe.metric) if recipe is not None else Objective()
        return Problem(
            landscape, units, {"restore": restore}, Budget({"selections": int(budget)}), evaluator, objective
        )
    except BaseException:
        if producer is None:
            evaluator.close()
        raise


def load_case(
    case_folder: str | Path,
    layer_names: Sequence[str],
    build_landscape: Callable[[Mapping[str, np.ma.MaskedArray], float], Landscape],
    *,
    cache_dir: str | Path | None = None,
    case_identity: CaseIdentity | None = None,
) -> tuple[Landscape, Units]:
    """Read a family's raster layers and candidate polygons on a shared grid.

    The projected grid has square, north-up cells measured in metres. Unit
    IDs come from `candidate_`, then `id`, then the shapefile record IDs.
    Whole, nonnegative floating-point IDs are converted to integers. Complete
    finite numeric columns become unit attributes. Warnings list omitted
    columns and candidates that extend beyond the grid.

    Parameters
    ----------
    case_folder : str or Path
        Folder containing `<case>_<layer>.tif` for each layer and
        `<case>_candidates.shp` with its companion files. The resolved
        folder's name supplies `<case>`.
    layer_names : sequence of str
        Distinct names in the order expected by the family. The first
        raster supplies the grid and coordinate reference system.
    build_landscape : callable
        Family function receiving the ordered mapping of names to masked
        raster arrays and the cell width in metres. It must return a
        landscape with those layers on the same grid.
    cache_dir : str or Path or None
        Optional folder for the polygon footprint cache.
    case_identity : CaseIdentity or None
        Optional holder that records or checks the identity of the grid,
        layer data and polygon inputs.

    Returns
    -------
    tuple of Landscape and Units
        The family's landscape and the candidates with their grid
        footprints and numeric attributes.

    Raises
    ------
    ValueError
        A layer or the candidate projection is invalid, the grids or
        coordinate systems disagree, the built landscape does not match
        the declared layers and grid, or a candidate has an empty footprint.
    """
    case = Path(case_folder).resolve()
    rasters, crs, transform = _case_rasters(case, layer_names)
    first_name = layer_names[0]
    shape = rasters[first_name].shape
    candidates_path = case / f"{case.name}_candidates.shp"
    projection = candidates_path.with_suffix(".prj")
    if not projection.is_file():
        raise ValueError("candidates: missing CRS (.prj)")
    try:
        candidate_crs = CRS.from_wkt(projection.read_text(encoding="utf-8-sig"))
    except CRSError as exc:
        raise ValueError("candidates: invalid CRS (.prj)") from exc
    _projected_metres(candidate_crs, "candidates")
    if not _same_crs(crs, candidate_crs):
        raise ValueError(f"candidates: CRS must match the {first_name} grid")

    landscape = build_landscape(rasters, transform.a)
    if landscape.shape != shape or landscape.cell_size != transform.a:
        raise ValueError(f"family landscape must share the {first_name} grid")
    if landscape.layers.keys() != set(layer_names):
        raise ValueError(f"family landscape must provide the declared layers {tuple(layer_names)!r}")
    footprints = load_footprints(candidates_path, shape, transform, cache_dir=cache_dir)
    if case_identity is not None:
        case_identity.check(landscape, transform, crs, footprints)
    id_field = _case_id_field(footprints.attributes)
    ids = tuple(map(_dbf_id, footprints.attributes[id_field])) if id_field else footprints.ids
    empty_ids = [unit_id for unit_id, count in zip(ids, np.diff(footprints.starts), strict=False) if count == 0]
    if empty_ids:
        raise ValueError(f"candidates: empty grid footprints for IDs {empty_ids}")
    if footprints.outside_grid:
        warnings.warn(
            "candidates: polygon area outside the grid for IDs "
            + str([unit_id for unit_id, area in zip(ids, footprints.outside_areas, strict=False) if area > 0]),
            UserWarning,
            stacklevel=3,
        )
    # Read DBF types as well as values: an empty case still has text columns.
    with shapefile.Reader(str(candidates_path)) as source:
        reader = cast(shapefile.Reader, source)  # PyShp types __enter__ as its base class even though it returns self.
        numeric_fields = {field[0] for field in reader.fields[1:] if field[1] in ("N", "F")}
    units = Units(
        shape,
        ids,  # pyright: ignore[reportArgumentType]  # Units validates the raw DBF IDs that remain after conversion.
        footprints.cells,
        footprints.fractions,
        footprints.starts,
        _numeric_attributes(footprints.attributes, numeric_fields),
    )
    return landscape, units
