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
    """Read ``<case>_{habitat,resistance}.tif`` and ``<case>_candidates.shp``.

    The resolved folder name gives the case name. Candidate IDs use
    ``candidate_`` or ``id`` when present, otherwise the shapefile record IDs. Integral,
    nonnegative DBF floating-point IDs become integers; attributes stay raw.

    Complete numeric columns become unit attributes; warnings name every
    omitted column and its reason. Missing habitat is outside; non-habitat
    cells with masked, non-finite or nonpositive resistance are also outside
    (NaN resistance). Habitat resistance is 1, as in the prepared cases.
    Footprints are kept on disk only when the caller supplies a cache directory.
    A supplied case_identity records the first loaded inputs and checks later
    loads against them. Supply a recipe to build the reference evaluator, or
    pass an existing producer. The default objective uses the recipe's metric
    (PC without a recipe). The returned problem owns its producer. If loading
    fails, the caller retains ownership of a producer it supplied.
    """
    if isinstance(budget, bool) or not isinstance(budget, Integral) or budget < 0:
        raise ValueError("budget in selections must be a nonnegative integer")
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
    """Read one ``<case>_<layer>.tif`` per name and ``<case>_candidates.shp``.

    The first raster supplies the grid, transform and projected CRS. The family
    receives all the masked rasters together, in declaration order, and the cell
    size in metres. It returns a landscape with the declared layers on that grid.
    A folder requires at least one layer. Candidate attributes, footprint caching
    and the optional case identity follow the same rules as ``load_problem``.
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
