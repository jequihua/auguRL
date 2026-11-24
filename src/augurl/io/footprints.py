"""Exact polygon/cell intersections, optionally cached in a caller's folder.

Inputs must already share a coordinate system. The grid is a north-up affine
transform and (rows, columns); alignment and CRS checks belong to the loader.
"""

import hashlib
import json
import math
import os
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from numbers import Integral
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import MappingProxyType
from typing import cast

import numpy as np
import shapefile
import shapely
from rasterio import Affine
from shapely.geometry import shape as geometry_shape


@dataclass(frozen=True)
class CandidatePolygons:
    ids: tuple[int, ...]
    polygons: tuple
    attributes: Mapping[str, tuple]


@dataclass(frozen=True, eq=False)
class Footprints:
    """Row-major flat arrays, with one ``starts`` interval per input polygon.

    Empty intervals are retained and named by ``empty_ids``. ``outside_areas``
    reports the area outside the rectangular grid for every ID, in coordinate
    units squared. Fractions are actual intersections, never renormalized for
    shared-edge rounding. At most eight floating-point epsilons of GEOS area
    roundoff above a full cell are bounded to one. Tolerated shared-edge overlaps
    can make the sum in a cell slightly greater than one. The core allows this
    excess up to 1e-6. Empty footprints remain in this IO result.
    Attribute columns retain strings and nulls as well as numeric values.
    """

    shape: tuple[int, int]
    ids: tuple[int, ...]
    cells: np.ndarray
    fractions: np.ndarray
    starts: np.ndarray
    outside_areas: np.ndarray
    attributes: Mapping[str, tuple]
    cache_path: Path | None = None
    cache_hit: bool = False
    source_hash: str | None = None

    def __post_init__(self):
        for name in ("cells", "fractions", "starts", "outside_areas"):
            array = np.array(getattr(self, name), copy=True)
            array.flags.writeable = False
            object.__setattr__(self, name, array)
        columns = {name: tuple(values) for name, values in self.attributes.items()}
        object.__setattr__(self, "attributes", MappingProxyType(columns))

    @property
    def empty_ids(self) -> tuple[int, ...]:
        return tuple(unit_id for unit_id, count in zip(self.ids, np.diff(self.starts), strict=False) if count == 0)

    @property
    def outside_grid(self) -> dict[int, float]:
        return {unit_id: float(area) for unit_id, area in zip(self.ids, self.outside_areas, strict=False) if area > 0}


def _ids(values, count):
    ids = tuple(range(count)) if values is None else tuple(values)
    if len(ids) != count or any(
        isinstance(value, bool) or not isinstance(value, Integral) or value < 0 for value in ids
    ):
        raise ValueError("polygons need one nonnegative integer ID each")
    if len(set(ids)) != count:
        raise ValueError("polygon IDs must be unique")
    return tuple(int(value) for value in ids)


def _grid(shape, transform):
    shape = tuple(shape)
    if len(shape) != 2 or any(isinstance(n, bool) or not isinstance(n, Integral) or n <= 0 for n in shape):
        raise ValueError("grid shape must contain two positive integers")
    transform = Affine(*transform)
    if (
        not np.isfinite(tuple(transform)).all()
        or transform.b != 0
        or transform.d != 0
        or transform.a <= 0
        or transform.e != -transform.a
        or (transform.g, transform.h, transform.i) != (0, 0, 1)
    ):
        raise ValueError("grid must have finite, north-up, square cells without rotation")
    # Pyright loses the checked length of two when the entries are converted.
    shape = cast(tuple[int, int], tuple(int(n) for n in shape))
    left, top = transform.c, transform.f
    right = left + shape[1] * transform.a
    bottom = top + shape[0] * transform.e
    if (
        not all(math.isfinite(value) for value in (right, bottom, transform.a**2))
        or right <= left
        or bottom >= top
        or transform.a**2 == 0
    ):
        raise ValueError("grid extent and cell area must be finite and positive")
    return shape, transform, shapely.box(left, bottom, right, top)


@contextmanager
def candidate_reader(path: Path):
    """Open a polygon shapefile with the DBF encoding declared by its case."""
    cpg = path.with_suffix(".cpg")
    encoding = cpg.read_text(encoding="utf-8-sig").strip() if cpg.exists() else "utf-8"
    with shapefile.Reader(str(path), encoding=encoding) as source:
        reader = cast(shapefile.Reader, source)  # PyShp types __enter__ as its base class even though it returns self.
        if reader.shapeType not in (shapefile.POLYGON, shapefile.POLYGONM, shapefile.POLYGONZ):
            raise ValueError("candidate shapefile must contain polygons")
        yield reader


def read_candidates(path: str | Path, *, id_field: str | None = None) -> CandidatePolygons:
    """Read all shapes and DBF columns, using a named ID column or record IDs.

    The optional CPG sidecar supplies the encoding; UTF-8 is used without one.
    No projection, alignment, geometry repair or attribute coercion is done.
    """
    with candidate_reader(Path(path)) as reader:
        columns = {field[0]: [] for field in reader.fields[1:]}
        if id_field is not None and id_field not in columns:
            raise ValueError(f"unknown polygon ID column: {id_field!r}")
        polygons, record_ids = [], []
        for shape in reader.iterShapes():
            assert shape is not None  # No spatial filter was supplied.
            # Deleted DBF rows still occupy a physical slot in the shape file.
            record = reader.record(shape.oid)
            if record is None:
                continue
            geometry = shape.__geo_interface__
            polygons.append(geometry_shape(geometry))  # pyright: ignore[reportArgumentType]  # GeoJSON TypedDict is a dict.
            record_ids.append(record.oid)
            for name, value in zip(columns, record, strict=False):
                columns[name].append(value)
    ids = _ids(record_ids if id_field is None else columns[id_field], len(polygons))
    return CandidatePolygons(
        ids, tuple(polygons), MappingProxyType({name: tuple(values) for name, values in columns.items()})
    )


def compute_footprints(polygons, shape, transform, *, ids=None, attributes=None) -> Footprints:
    """Intersect each polygon with every cell it touches, retaining positive area.

    Shared polygon area strictly above 1e-6 cell area is refused, including
    overlaps outside the grid. Both polygons retain their exact fractions
    when the shared-edge rounding lies within that tolerance.
    """
    shape, transform, extent = _grid(shape, transform)
    polygons = tuple(polygons)
    ids = _ids(ids, len(polygons))
    attributes = {} if attributes is None else attributes
    for name, column in attributes.items():
        if not isinstance(name, str) or not name or len(column) != len(ids):
            raise ValueError("attribute columns need a name and one value per polygon")
    for unit_id, polygon in zip(ids, polygons, strict=True):
        if not isinstance(polygon, (shapely.Polygon, shapely.MultiPolygon)):
            raise ValueError(f"candidate {unit_id} must be a polygon")
        if not polygon.is_valid or not math.isfinite(polygon.area):
            raise ValueError(f"candidate {unit_id} has invalid polygon geometry")
    cell_size, cell_area = transform.a, transform.a**2
    geometries = np.asarray(polygons, dtype=object)
    pairs = shapely.STRtree(geometries).query(geometries)
    left, right = pairs[:, pairs[0] < pairs[1]]
    shared = shapely.area(shapely.intersection(geometries[left], geometries[right]))
    overlaps = [
        (ids[i], ids[j]) for i, j in zip(left[shared > cell_area * 1e-6], right[shared > cell_area * 1e-6], strict=True)
    ]
    if overlaps:
        raise ValueError(f"polygons overlap above 1e-6 cell area; ID pairs: {overlaps}")

    cell_parts, fraction_parts, starts, outside = [], [], [0], []
    for unit_id, polygon in zip(ids, polygons, strict=True):
        clipped = polygon.intersection(extent)
        outside.append(polygon.difference(extent).area)
        if clipped.area == 0:
            starts.append(starts[-1])
            continue
        minx, miny, maxx, maxy = clipped.bounds
        col0 = max(0, math.floor((minx - transform.c) / cell_size))
        col1 = min(shape[1], math.ceil((maxx - transform.c) / cell_size))
        row0 = max(0, math.floor((transform.f - maxy) / cell_size))
        row1 = min(shape[0], math.ceil((transform.f - miny) / cell_size))
        rows, cols = np.mgrid[row0:row1, col0:col1]
        rows, cols = rows.ravel(), cols.ravel()
        x0, y1 = transform.c + cols * cell_size, transform.f - rows * cell_size
        cells = shapely.box(x0, y1 - cell_size, x0 + cell_size, y1)
        areas = shapely.area(shapely.intersection(clipped, cells))
        covered = areas > 0
        fractions = areas[covered] / cell_area
        if not np.isfinite(fractions).all() or (fractions > 1 + 8 * np.finfo(float).eps).any():
            raise ValueError(f"candidate {unit_id} has invalid cell intersection areas")
        # GEOS can report 100.00000000000001 for a full 100 m² cell. Bound
        # that arithmetic roundoff only; do not adjust shared polygon areas.
        fractions = np.minimum(fractions, 1)
        if not math.isclose(math.fsum(fractions) * cell_area, clipped.area, rel_tol=1e-9):
            raise ValueError(f"candidate {unit_id} footprint does not conserve its in-grid area")
        cell_parts.append(rows[covered] * shape[1] + cols[covered])
        fraction_parts.append(fractions)
        starts.append(starts[-1] + len(fractions))
    cells = np.concatenate(cell_parts) if cell_parts else np.empty(0, dtype=np.intp)
    fractions = np.concatenate(fraction_parts) if fraction_parts else np.empty(0)
    return Footprints(
        shape, ids, cells, fractions, np.asarray(starts, dtype=np.intp), np.asarray(outside, dtype=float), attributes
    )


def _input_hashes(path, shape, transform):
    components = {}
    for suffix in (".shp", ".shx", ".dbf", ".prj", ".cpg"):
        component = path.with_suffix(suffix)
        if component.exists():
            with component.open("rb") as stream:
                components[suffix] = hashlib.file_digest(stream, "sha256").hexdigest()
        else:
            components[suffix] = None
    if components[".shp"] is None or components[".dbf"] is None:
        raise ValueError("candidate shapefile needs both .shp and .dbf files")
    source_hash = hashlib.sha256(json.dumps(components, sort_keys=True).encode()).hexdigest()
    grid_hash = hashlib.sha256(json.dumps([shape, tuple(transform)], separators=(",", ":")).encode()).hexdigest()
    return components[".shp"], source_hash, grid_hash


def load_footprints(
    path: str | Path, shape, transform, *, id_field: str | None = None, cache_dir: str | Path | None = None
) -> Footprints:
    """Read candidate columns and reuse exact footprints for unchanged inputs.

    With no cache directory the arrays are computed in memory. When one is
    supplied, the cache filename hashes together the SHA-256 digests of the SHP
    file and the grid's shape/transform, keeping Windows paths short. A stored
    digest of all five shapefile components also invalidates the cache when
    attributes, encoding or projection change.
    Only arrays are cached, with pickle disabled; columns and IDs are read fresh.
    """
    path = Path(path)
    shape, transform, _ = _grid(shape, transform)
    polygon_hash, source_hash, grid_hash = _input_hashes(path, shape, transform)
    candidates = read_candidates(path, id_field=id_field)
    cache_hash = hashlib.sha256(bytes.fromhex(polygon_hash) + bytes.fromhex(grid_hash)).hexdigest()
    cache_path = None if cache_dir is None else Path(cache_dir) / f"footprints-v1-{cache_hash}.npz"
    if cache_path is not None and cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as saved:
            # Earlier archives could pair a deleted row's shape with a later live ID.
            if saved.get("version", 1) == 2 and saved["source_hash"].item() == source_hash:
                return Footprints(
                    shape,
                    candidates.ids,
                    saved["cells"],
                    saved["fractions"],
                    saved["starts"],
                    saved["outside_areas"],
                    candidates.attributes,
                    cache_path,
                    True,
                    source_hash,
                )
    result = compute_footprints(
        candidates.polygons, shape, transform, ids=candidates.ids, attributes=candidates.attributes
    )
    if cache_path is None:
        return replace(result, source_hash=source_hash)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=cache_path.parent, suffix=".npz", delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(
                stream,
                version=2,
                source_hash=source_hash,
                cells=result.cells,
                fractions=result.fractions,
                starts=result.starts,
                outside_areas=result.outside_areas,
            )
        os.replace(temporary, cache_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return replace(result, cache_path=cache_path, source_hash=source_hash)
