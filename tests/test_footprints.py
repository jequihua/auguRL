"""Exact area, source identity and retained candidate data at the IO boundary."""

import math
from unittest.mock import Mock

import numpy as np
import pytest
import shapefile
import shapely
from rasterio import Affine
from shapely.affinity import scale, translate
from shapely.geometry import shape as geometry_shape

from augurl.io import footprints


def test_hand_made_polygons_have_exact_cells_fractions_and_conserve_area():
    rectangle = shapely.box(1, 1, 3, 3)
    cases = [
        ("on grid lines", rectangle, [5, 6, 9, 10], [1] * 4, 0),
        (
            "half-cell shift",
            translate(rectangle, 0.5, 0.5),
            [1, 2, 3, 5, 6, 7, 9, 10, 11],
            [0.25, 0.5, 0.25, 0.5, 1, 0.5, 0.25, 0.5, 0.25],
            0,
        ),
        ("triangle", shapely.Polygon([(0, 0), (2, 0), (0, 2)]), [8, 12, 13], [0.5, 1, 0.5], 0),
        (
            "hole",
            shapely.Polygon(shapely.box(0, 0, 3, 3).exterior.coords, [shapely.box(1, 1, 2, 2).exterior.coords]),
            [4, 5, 6, 8, 10, 12, 13, 14],
            [1] * 8,
            0,
        ),
        ("beyond grid", shapely.box(-1, 2, 2, 5), [0, 1, 4, 5], [1] * 4, 5),
        ("touches grid only", shapely.box(4, 0, 5, 1), [], [], 1),
        ("empty polygon", shapely.Polygon(), [], [], 0),
        ("multipart", shapely.MultiPolygon([shapely.box(0, 0, 1, 1), shapely.box(3, 3, 4, 4)]), [3, 12], [1, 1], 0),
    ]
    for cell_size, x_origin, y_origin in ((1, 0, 0), (10, 4203730, 2690770)):
        transform = Affine(cell_size, 0, x_origin, 0, -cell_size, y_origin + 4 * cell_size)
        extent = shapely.box(x_origin, y_origin, x_origin + 4 * cell_size, y_origin + 4 * cell_size)
        for label, polygon, expected_cells, expected_fractions, expected_outside in cases:
            polygon = translate(scale(polygon, cell_size, cell_size, origin=(0, 0)), x_origin, y_origin)
            result = footprints.compute_footprints([polygon], (4, 4), transform, ids=[91])
            assert result.ids == (91,), label
            assert result.shape == (4, 4), label
            np.testing.assert_array_equal(result.cells, expected_cells, err_msg=label)
            np.testing.assert_array_equal(result.fractions, expected_fractions, err_msg=label)
            np.testing.assert_array_equal(result.starts, [0, len(expected_cells)], err_msg=label)
            np.testing.assert_array_equal(result.outside_areas, [expected_outside * cell_size**2])
            assert result.empty_ids == (() if expected_cells else (91,)), label
            expected_report = {91: expected_outside * cell_size**2} if expected_outside else {}
            assert result.outside_grid == expected_report, label
            assert math.fsum(result.fractions) * cell_size**2 == pytest.approx(
                polygon.intersection(extent).area, rel=1e-9, abs=0
            ), label
            for array in (result.cells, result.fractions, result.starts, result.outside_areas):
                assert array.ndim == 1
                assert not array.flags.writeable


def test_overlap_threshold_names_ids_and_preserves_allowed_rounding():
    for cell_size, shared_fraction in ((1, 0), (1, 0.5e-6), (1, 1e-6), (1, 2e-6), (10, 0.5e-6), (10, 2e-6)):
        polygons = [
            shapely.box(-cell_size, 0, 0, cell_size),
            shapely.box(-shared_fraction * cell_size, 0, cell_size, cell_size),
        ]
        transform = Affine(cell_size, 0, -cell_size, 0, -cell_size, cell_size)
        if shared_fraction > 1e-6:
            with pytest.raises(ValueError, match=r"overlap.*\(91, 7\)"):
                footprints.compute_footprints(polygons, (1, 2), transform, ids=(91, 7))
        else:
            result = footprints.compute_footprints(polygons, (1, 2), transform, ids=(91, 7))
            for index, polygon in enumerate(polygons):
                start, end = result.starts[index : index + 2]
                assert math.fsum(result.fractions[start:end]) * cell_size**2 == pytest.approx(
                    polygon.area, rel=1e-9, abs=0
                )
            assert math.fsum(result.fractions[result.cells == 0]) == pytest.approx(
                1 + shared_fraction, rel=0, abs=1e-15
            )
    # Spatial validation is not restricted to the grid's rectangle.
    with pytest.raises(ValueError, match=r"overlap.*\(91, 7\)"):
        footprints.compute_footprints([shapely.box(5, 5, 7, 7)] * 2, (1, 1), Affine(1, 0, 0, 0, -1, 1), ids=(91, 7))


def test_invalid_geometry_ids_and_grid_are_refused_without_repair():
    transform = Affine(1, 0, 0, 0, -1, 1)
    polygon = shapely.box(0, 0, 1, 1)
    for polygons, ids, message in (
        ([shapely.LineString([(0, 0), (1, 1)])], [7], "candidate 7 must be a polygon"),
        ([shapely.Polygon([(0, 0), (1, 1), (1, 0), (0, 1)])], [7], "candidate 7.*invalid"),
        ([polygon], [-1], "nonnegative integer"),
        ([polygon], [True], "nonnegative integer"),
        ([polygon, polygon], [7, 7], "unique"),
    ):
        with pytest.raises(ValueError, match=message):
            footprints.compute_footprints(polygons, (1, 1), transform, ids=ids)
    for shape, grid_transform in (
        ((0, 1), transform),
        ((1.5, 1), transform),
        ((1, 1), Affine(1, 0.1, 0, 0, -1, 1)),
        ((1, 1), Affine(1, 0, 0, 0, -2, 1)),
        ((1, 1), Affine(1, 0, 0, 0, 1, 1)),
        ((1, 1), Affine(1, 0, np.nan, 0, -1, 1)),
    ):
        with pytest.raises(ValueError, match="grid"):
            footprints.compute_footprints([polygon], shape, grid_transform)
    result = footprints.compute_footprints([], (1, 1), Affine(1, 0, 0, 0, -1, 1))
    assert result.ids == ()
    assert result.cells.size == 0
    assert result.fractions.size == 0
    np.testing.assert_array_equal(result.starts, [0])
    assert result.empty_ids == ()
    assert result.outside_grid == {}


def _write_candidates(path, *, shift=0, label="café"):
    with shapefile.Writer(str(path)) as writer:
        writer.field("unit_id", "N", decimal=0)
        writer.field("species", "C", size=20)
        writer.field("price", "N", size=12, decimal=2)
        for unit_id, x, price in ((91, shift, 3.5), (7, 2 + shift, None)):
            writer.poly([[(x, 0), (x, 1), (x + 1, 1), (x + 1, 0), (x, 0)]])
            writer.record(unit_id, label, price)
    path.with_suffix(".cpg").write_text("UTF-8", encoding="ascii")


def test_cache_reuses_exact_inputs_and_invalidates_geometry_grid_and_attributes(tmp_path, monkeypatch):
    path = tmp_path / "candidates.shp"
    _write_candidates(path)
    before = {suffix: path.with_suffix(suffix).read_bytes() for suffix in (".shp", ".shx", ".dbf", ".cpg")}
    transform = Affine(1, 0, 0, 0, -1, 2)
    compute = Mock(wraps=footprints.compute_footprints)
    monkeypatch.setattr(footprints, "compute_footprints", compute)
    # The hermetic verification's temp root made two full hashes in a cache
    # filename exceed Windows MAX_PATH. Exercise that boundary with real IO.
    padding = max(0, 160 - len(str(tmp_path.resolve())) - len("/cache_"))
    cache_dir = tmp_path / ("cache_" + "x" * padding)
    old_name = "footprints-v1-" + "a" * 64 + "-" + "b" * 64 + ".npz"
    assert len(str(cache_dir.resolve() / old_name)) >= 260
    kwargs = dict(id_field="unit_id", cache_dir=cache_dir)
    first = footprints.load_footprints(path, (2, 4), transform, **kwargs)
    second = footprints.load_footprints(path, (2, 4), transform, **kwargs)
    assert compute.call_count == 1
    assert not first.cache_hit
    assert second.cache_hit
    assert first.cache_path == second.cache_path
    assert len(str(first.cache_path.resolve())) < 260
    assert len(first.cache_path.stem.removeprefix("footprints-v1-")) == 64
    assert first.ids == (91, 7)
    assert second.ids == first.ids
    assert second.attributes == {"unit_id": (91, 7), "species": ("café", "café"), "price": (3.5, None)}
    for name in ("cells", "fractions", "starts", "outside_areas"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
    for suffix, content in before.items():
        assert path.with_suffix(suffix).read_bytes() == content
    record_ids = footprints.load_footprints(path, (2, 4), transform, cache_dir=kwargs["cache_dir"])
    assert record_ids.cache_hit
    assert record_ids.ids == (0, 1)
    assert compute.call_count == 1
    for count, shape, changed_transform in (
        (2, (3, 4), transform),
        (3, (2, 4), Affine(1, 0, 1, 0, -1, 2)),
        (4, (2, 4), Affine(2, 0, 0, 0, -2, 4)),
    ):
        changed = footprints.load_footprints(path, shape, changed_transform, **kwargs)
        assert compute.call_count == count
        assert not changed.cache_hit
        assert changed.cache_path != first.cache_path
        if count == 3:
            assert changed.empty_ids == (91,)
            assert changed.outside_grid == {91: 1}
            loaded = footprints.load_footprints(path, shape, changed_transform, **kwargs)
            assert loaded.cache_hit
            assert loaded.empty_ids == (91,)
            assert loaded.outside_grid == {91: 1}
        if count == 4:
            np.testing.assert_array_equal(changed.cells, [4, 5])
            np.testing.assert_array_equal(changed.fractions, [0.25, 0.25])
    _write_candidates(path, label="changed")
    assert path.read_bytes() == before[".shp"]
    changed_columns = footprints.load_footprints(path, (2, 4), transform, **kwargs)
    assert compute.call_count == 5
    assert not changed_columns.cache_hit
    assert changed_columns.cache_path == first.cache_path
    assert changed_columns.attributes["species"] == ("changed", "changed")
    _write_candidates(path, shift=0.5)
    changed_geometry = footprints.load_footprints(path, (2, 4), transform, **kwargs)
    assert compute.call_count == 6
    assert not changed_geometry.cache_hit
    assert changed_geometry.cache_path != first.cache_path
    np.testing.assert_array_equal(changed_geometry.fractions, [0.5] * 4)
    with pytest.raises(ValueError, match="unknown polygon ID column"):
        footprints.read_candidates(path, id_field="missing")


def test_projected_full_cell_roundoff_keeps_area_and_bounded_fractions():
    # Preserve the projected coordinates of Zurich candidate 810, including
    # the rounding that put one full cell an ULP above 100 m².
    polygon = geometry_shape(
        {
            "type": "MultiPolygon",
            "coordinates": [
                [
                    [
                        (4211400, 2698030.0000000037),
                        (4211410, 2698030.0000000056),
                        (4211410, 2698010.000000006),
                        (4211400, 2698010.000000004),
                        (4211400, 2698000.0000000023),
                        (4211420, 2698000.0000000033),
                        (4211420, 2697990.000000005),
                        (4211380, 2697989.9999999986),
                        (4211380, 2697970.0000000023),
                        (4211370, 2697969.999999999),
                        (4211370, 2698000.0000000065),
                        (4211380, 2697999.999999999),
                        (4211380, 2698010.0000000037),
                        (4211390, 2698009.999999999),
                        (4211390, 2698020.0000000023),
                        (4211400, 2698020.0000000056),
                        (4211400, 2698030.0000000037),
                    ],
                ],
                [
                    [
                        (4211360, 2697970.000000007),
                        (4211370, 2697969.999999999),
                        (4211370, 2697960.0000000033),
                        (4211360, 2697960.000000004),
                        (4211360, 2697970.000000007),
                    ],
                ],
                [
                    [
                        (4211330, 2697960.000000001),
                        (4211340, 2697960.000000007),
                        (4211340, 2697930.0000000056),
                        (4211350, 2697930.000000006),
                        (4211350, 2697960.0000000047),
                        (4211360, 2697960.000000004),
                        (4211360, 2697940.0),
                        (4211370, 2697940.0000000047),
                        (4211370, 2697950.0000000005),
                        (4211380, 2697950.0000000033),
                        (4211380, 2697960.0000000056),
                        (4211410, 2697960.0000000023),
                        (4211410, 2697930.0),
                        (4211420, 2697930.0000000014),
                        (4211420, 2697900.0000000023),
                        (4211430, 2697900.000000002),
                        (4211430, 2697890.000000003),
                        (4211410, 2697889.999999998),
                        (4211410, 2697920.0000000023),
                        (4211400, 2697920.0000000065),
                        (4211400, 2697939.9999999977),
                        (4211380, 2697940.0000000065),
                        (4211380, 2697920.000000002),
                        (4211390, 2697919.9999999995),
                        (4211390, 2697910.0000000047),
                        (4211380, 2697910.0),
                        (4211380, 2697880.0000000023),
                        (4211390, 2697880.000000001),
                        (4211390, 2697869.9999999995),
                        (4211370, 2697870.0000000065),
                        (4211370, 2697860.0000000005),
                        (4211360, 2697860.0000000047),
                        (4211360, 2697850.000000003),
                        (4211350, 2697850.0),
                        (4211350, 2697860.000000002),
                        (4211270, 2697860.000000002),
                        (4211270, 2697910.000000001),
                        (4211290, 2697910.0000000005),
                        (4211290, 2697920.000000005),
                        (4211270, 2697919.999999997),
                        (4211270, 2697950.0000000037),
                        (4211280, 2697950.000000001),
                        (4211280, 2697930.0000000014),
                        (4211290, 2697930.0000000023),
                        (4211290, 2697940.000000002),
                        (4211300, 2697940.000000003),
                        (4211300, 2697950.0),
                        (4211330, 2697950.000000005),
                        (4211330, 2697960.000000001),
                    ],
                    [
                        (4211300, 2697940.000000003),
                        (4211300, 2697900.0000000037),
                        (4211290, 2697900.000000006),
                        (4211290, 2697890.000000005),
                        (4211310, 2697890.0000000056),
                        (4211310, 2697940.000000002),
                        (4211300, 2697940.000000003),
                    ],
                    [
                        (4211350, 2697930.000000006),
                        (4211350, 2697920.000000001),
                        (4211330, 2697919.9999999995),
                        (4211330, 2697880.0000000023),
                        (4211340, 2697880.000000003),
                        (4211340, 2697870.0000000014),
                        (4211360, 2697870.000000003),
                        (4211360, 2697930.000000004),
                        (4211350, 2697930.000000006),
                    ],
                ],
            ],
        }
    )
    transform = Affine(10, 0, 4203730, 0, -10, 2703480)
    result = footprints.compute_footprints([polygon], (1271, 1335), transform, ids=[810])
    cell_area = transform.a**2
    assert np.all(result.fractions > 0)
    assert np.all(result.fractions <= 1)
    assert result.fractions[result.cells == 732345].item() == 1
    assert math.fsum(result.fractions) * cell_area == pytest.approx(polygon.area, rel=1e-9, abs=0)
