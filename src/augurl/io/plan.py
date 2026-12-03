"""Write chosen candidate polygons in the order of a plan."""

import os
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import cast

import shapefile

from augurl.core.units import as_id

from .footprints import candidate_reader
from .load import _case_id_field, _dbf_id

PLAN_SUFFIXES = (".shp", ".shx", ".dbf", ".prj")


def write_plan(case_folder: str | Path, polygon_ids: Sequence[int], target: str | Path) -> Path:
    """Write the selected candidate polygons to a new shapefile.

    Parameters
    ----------
    case_folder : str or Path
        Folder containing the original candidate polygons and projection.
    polygon_ids : sequence of int
        Unique candidate IDs in selection order. An empty sequence writes an
        empty plan.
    target : str or Path
        New `.shp` file in an existing folder. The `.shx`, `.dbf` and
        `.prj` components must also be new.

    Returns
    -------
    Path
        Target shapefile with the original geometries and projection.
        Its integer fields hold the unit `id` and one-based `order`.

    Raises
    ------
    FileExistsError
        A target component already exists.
    ValueError
        The target suffix is invalid, an ID repeats in the plan or the
        candidates, or a requested unit is absent from the case.
    """
    target = Path(target)
    if target.suffix != ".shp":
        raise ValueError("plan target must end in .shp")
    paths = tuple(target.with_suffix(suffix) for suffix in PLAN_SUFFIXES)
    for path in paths:
        if os.path.lexists(path):
            raise FileExistsError(f"plan target already exists: {path}")
    ids = tuple(as_id(value) for value in polygon_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate polygon ID in the plan")

    case = Path(case_folder).resolve()
    candidates = case / f"{case.name}_candidates.shp"
    projection = candidates.with_suffix(".prj").read_bytes()
    with candidate_reader(candidates) as reader:
        field = _case_id_field([name for name, *_ in reader.fields[1:]])
        rows = {}
        for record in reader.iterRecords(fields=[field] if field else None):
            assert record is not None  # Deleted DBF rows are skipped by default.
            unit_id = as_id(_dbf_id(record[0])) if field else record.oid
            if unit_id in rows:
                raise ValueError(f"duplicate candidate ID: {unit_id}")
            rows[unit_id] = record.oid
        for unit_id in ids:
            if unit_id not in rows:
                raise ValueError(f"unknown polygon ID: {unit_id}")

        # Claim each component exclusively, including when another caller passed
        # the existence check above. On failure remove only the files we created.
        created = {}
        try:
            with ExitStack() as stack:
                files = []
                for path in paths:
                    stream = stack.enter_context(path.open("x+b"))
                    created[path] = os.fstat(stream.fileno())
                    files.append(stream)
                shp, shx, dbf, prj = files
                with shapefile.Writer(shp=shp, shx=shx, dbf=dbf, shapeType=reader.shapeType) as output:
                    writer = cast(shapefile.Writer, output)  # PyShp types __enter__ as the base class.
                    width = len(str(max(ids, default=0)))
                    writer.field("id", "N", size=width, decimal=0)  # pyright: ignore[reportArgumentType]  # Bound PyShp field.
                    writer.field("order", "N", size=len(str(len(ids))), decimal=0)  # pyright: ignore[reportArgumentType]
                    for order, unit_id in enumerate(ids, 1):
                        shape = reader.shape(rows[unit_id])
                        assert shape is not None  # No spatial filter was supplied.
                        writer.shape(shape)
                        writer.record(unit_id, order)
                prj.write(projection)
        except BaseException:
            for path, original in created.items():
                try:
                    if os.path.samestat(original, path.lstat()):
                        path.unlink()
                except FileNotFoundError:
                    pass
            raise
    return target
