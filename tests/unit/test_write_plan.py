"""Round-trip a selection through the public shapefile writer."""

from contextlib import closing

import numpy as np
import pytest
import rasterio
import shapefile

from augurl.core import Plan
from augurl.families.connectivity import training_recipe
from augurl.io import load_problem, write_plan
from augurl.io.footprints import load_footprints
from augurl.io.synthetic import write_synthetic_case


@pytest.fixture
def case(tmp_path):
    return write_synthetic_case(tmp_path / "case", size=6, seed=42)


@pytest.mark.parametrize(
    ("id_fields", "ids"),
    [
        (["id", "candidate_"], (31, 19, 47)),
        (["id"], (123456789012345, 11, 5)),
        ([], (0, 1, 2)),
    ],
)
def test_write_plan_preserves_loaded_ids_geometry_and_projection(case, tmp_path, id_fields, ids):
    source = case / "case_candidates.shp"
    columns = {"candidate_": [31, 19, 47], "id": [123456789012345, 11, 5]}
    with shapefile.Writer(str(source), shapeType=shapefile.POLYGONZ) as writer:
        writer.field("quality", "N", decimal=0)
        for name in id_fields:
            writer.field(name, "N", size=18, decimal=1 if name == "candidate_" else 0)
        for index in range(3):
            # Separate exterior rings; Z and measure values differ at each vertex.
            rings = []
            for y in (0, 2):
                x = 2 * index
                points = [(x, y), (x, y + 1), (x + 1, y + 1), (x + 1, y), (x, y)]
                rings.append([(a, b, a + b + 5, a - b + 4) for a, b in points])
            writer.polyz(rings)
            writer.record(index, *(columns[name][index] for name in id_fields))

    projection = source.with_suffix(".prj")
    projection.write_bytes(b"\xef\xbb\xbf" + projection.read_bytes() + b"\r\n")
    with closing(load_problem(case, 2, training_recipe())) as problem:
        assert problem.units.ids == ids
    target = tmp_path / "chosen.shp"
    write_plan(case, [ids[2], ids[0]], target)
    assert {p.suffix for p in tmp_path.glob("chosen.*")} == {".shp", ".shx", ".dbf", ".prj"}
    assert target.with_suffix(".prj").read_bytes() == projection.read_bytes()
    with shapefile.Reader(str(source)) as candidates, shapefile.Reader(str(target)) as saved:
        assert saved.shapeType == candidates.shapeType == shapefile.POLYGONZ
        assert [(f[0], f[1], f[3]) for f in saved.fields[1:]] == [("id", "N", 0), ("order", "N", 0)]
        assert [list(record) for record in saved.records()] == [[ids[2], 1], [ids[0], 2]]
        for shape, index in zip(saved.shapes(), [2, 0], strict=True):
            original = candidates.shape(index)
            assert shape.shapeType == original.shapeType
            assert shape.parts == original.parts
            assert shape.points == original.points
            assert shape.z == original.z
            assert shape.m == original.m


@pytest.mark.parametrize("ids", [[0, 999], [2, 2]])
def test_invalid_selection_leaves_no_plan_files(case, tmp_path, ids):
    with pytest.raises(ValueError):
        write_plan(case, ids, tmp_path / "chosen.shp")
    assert list(tmp_path.iterdir()) == [case]


@pytest.mark.parametrize("suffix", [".shp", ".shx", ".dbf", ".prj"])
def test_existing_companion_is_preserved(case, tmp_path, suffix):
    target = tmp_path / "chosen.shp"
    existing = target.with_suffix(suffix)
    existing.write_bytes(b"keep this file")
    with pytest.raises(FileExistsError):
        write_plan(case, [1], target)
    assert set(tmp_path.iterdir()) == {case, existing}
    assert existing.read_bytes() == b"keep this file"


def test_missing_projection_leaves_no_plan_files(case, tmp_path):
    (case / "case_candidates.prj").unlink()
    with pytest.raises((OSError, ValueError)):
        write_plan(case, [1], tmp_path / "chosen.shp")
    assert list(tmp_path.iterdir()) == [case]


def test_geometry_write_failure_leaves_no_partial_plan(case, tmp_path, monkeypatch):
    write_shape = shapefile.Writer.shape
    written = []

    def fail_after_first(writer, shape):
        if written:
            raise OSError("interrupted geometry write")
        write_shape(writer, shape)
        written.append(shape)

    monkeypatch.setattr(shapefile.Writer, "shape", fail_after_first)
    with pytest.raises(OSError, match="interrupted geometry write"):
        write_plan(case, [0, 1], tmp_path / "chosen.shp")
    assert written
    assert list(tmp_path.iterdir()) == [case]


def test_write_plan_requires_shp_extension(case, tmp_path):
    with pytest.raises(ValueError):
        write_plan(case, [0], tmp_path / "chosen.csv")
    assert list(tmp_path.iterdir()) == [case]


def test_empty_selection_is_a_readable_polygon_file(case, tmp_path):
    target = tmp_path / "empty.shp"
    write_plan(case, [], target)
    with shapefile.Reader(str(target)) as saved:
        assert saved.shapeType == shapefile.POLYGON
        assert saved.records() == []
        assert saved.shapes() == []
    assert target.with_suffix(".prj").read_bytes() == (case / "case_candidates.prj").read_bytes()


@pytest.mark.parametrize("legacy_cache", [False, True], ids=["fresh", "legacy-cache"])
def test_deleted_dbf_row_preserves_the_restored_and_exported_polygons(case, tmp_path, legacy_cache):
    source = case / "case_candidates.shp"
    # A DBF deletion marks the row. Its geometry remains in the SHP at its original index.
    with source.with_suffix(".dbf").open("r+b") as dbf:
        dbf.seek(8)
        first_record = int.from_bytes(dbf.read(2), "little")
        dbf.seek(first_record)
        dbf.write(b"*")

    with shapefile.Reader(str(source)) as candidates, rasterio.open(case / "case_habitat.tif") as raster:
        shapes = candidates.shapes()
        grid, transform = raster.shape, raster.transform
        cells = []
        for shape in shapes:
            left, bottom, right, top = shape.bbox
            row, col = raster.index((left + right) / 2, (bottom + top) / 2)
            cells.append(row * raster.width + col)

    cache_dir = tmp_path / "footprints" if legacy_cache else None
    if legacy_cache:
        saved = load_footprints(source, grid, transform, cache_dir=cache_dir)
        # Reproduce the archive produced by pairing the three live rows with the first three shapes.
        np.savez_compressed(
            saved.cache_path,
            source_hash=saved.source_hash,
            starts=saved.starts,
            cells=cells[:-1],
            fractions=saved.fractions,
            outside_areas=saved.outside_areas,
        )

    order = [3, 1, 2]
    with closing(load_problem(case, 1, training_recipe(), cache_dir=cache_dir)) as problem:
        assert problem.units.ids == (1, 2, 3)
        original = problem.landscape.layers["habitat"]
        for unit_id in order:
            plan = problem.apply(Plan(), ("restore", unit_id))
            restored = problem.score(plan, use_cache=False).state.layers["habitat"]
            assert np.flatnonzero(restored & ~original).tolist() == [cells[unit_id]]

    target = tmp_path / "chosen.shp"
    write_plan(case, order, target)
    with shapefile.Reader(str(target)) as exported:
        assert [list(record) for record in exported.records()] == [[3, 1], [1, 2], [2, 3]]
        assert [shape.points for shape in exported.shapes()] == [shapes[unit_id].points for unit_id in order]
    if legacy_cache:
        with np.load(saved.cache_path, allow_pickle=False) as rebuilt:
            assert rebuilt["version"].item() == 2
            assert rebuilt["cells"].tolist() == cells[1:]
        assert load_footprints(source, grid, transform, cache_dir=cache_dir).cache_hit
