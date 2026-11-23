import numpy as np
import pytest
import rasterio
import shapefile
from rasterio import Affine

from augurl.core import Landscape
from augurl.io import load_case
from augurl.io.load import CaseIdentity

TRANSFORM = Affine(2, 0, 10, 0, -2, 20)
CRS = rasterio.crs.CRS.from_epsg(3035)


@pytest.fixture
def case(tmp_path):
    folder = tmp_path / "plots"
    folder.mkdir()
    path = folder / "plots_candidates.shp"
    with shapefile.Writer(str(path), shapeType=shapefile.POLYGON) as writer:
        writer.field("id", "N", decimal=0)
        writer.poly([[(12, 18), (12, 20), (14, 20), (14, 18), (12, 18)]])
        writer.record(7)
    path.with_suffix(".prj").write_text(CRS.to_wkt(), encoding="utf-8")
    return folder


def _raster(case, name, values, *, dtype="int16", crs=CRS, transform=TRANSFORM):
    values = np.asarray(values, dtype=dtype)
    with rasterio.open(
        case / f"{case.name}_{name}.tif",
        "w",
        driver="GTiff",
        height=values.shape[0],
        width=values.shape[1],
        count=1,
        dtype=values.dtype,
        crs=crs,
        transform=transform,
        nodata=99,
    ) as target:
        target.write(values, 1)


def _as_layers(rasters, cell_size):
    return Landscape(
        next(iter(rasters.values())).shape, cell_size, {name: values.filled(0) for name, values in rasters.items()}
    )


def test_load_case_applies_one_family_rule_and_places_polygons_on_the_raster_grid(case):
    names = ("zone", "depth", "offset")
    _raster(case, "zone", [[1, 99, 2]])
    _raster(case, "depth", [[3, 4, 5]])
    _raster(case, "offset", [[2, 1, 4]])

    def joint_layers(rasters, cell_size):
        assert tuple(rasters) == names
        zone = rasters["zone"].filled(0)
        depth = np.where(zone, rasters["depth"] - rasters["offset"], 0)
        return Landscape(zone.shape, cell_size, {"zone": zone, "depth": depth, "offset": rasters["offset"]})

    landscape, units = load_case(case, names, joint_layers)
    assert landscape.cell_size == 2
    assert landscape.shape == (1, 3)
    np.testing.assert_array_equal(landscape.layers["zone"], [[1, 0, 2]])
    np.testing.assert_array_equal(landscape.layers["depth"], [[1, 0, 1]])
    np.testing.assert_array_equal(landscape.layers["offset"], [[2, 1, 4]])
    assert units.ids == (7,)
    np.testing.assert_array_equal(units.attributes["id"], [7])
    np.testing.assert_array_equal(units.cells, [1])
    np.testing.assert_array_equal(units.fractions, [1.0])


@pytest.mark.parametrize(
    "values, options",
    [
        ([[3, 4]], {}),
        ([[3, 4, 5]], {"transform": Affine(2, 0, 11, 0, -2, 20)}),
        ([[3, 4, 5]], {"crs": rasterio.crs.CRS.from_epsg(32632)}),
    ],
)
def test_load_case_checks_each_raster_against_first_declared_grid(case, values, options):
    _raster(case, "zone", [[1, 2, 3]])
    _raster(case, "depth", [[4, 5, 6]])
    _raster(case, "offset", values, **options)
    with pytest.raises(ValueError, match="offset: layer must share the zone grid and CRS"):
        load_case(case, ("zone", "depth", "offset"), _as_layers)


@pytest.mark.parametrize(
    "names, message",
    [
        ((), "at least one"),
        ("depth", "ordered sequence"),
        ({"depth"}, "ordered sequence"),
        (("depth", "depth"), "unique"),
        (("depth", "../bad"), "invalid layer name"),
        (("depth", r"..\bad"), "invalid layer name"),
    ],
)
def test_load_case_refuses_invalid_layer_declarations_before_reading(tmp_path, names, message):
    with pytest.raises(ValueError, match=message):
        load_case(tmp_path, names, _as_layers)


def test_load_case_reports_missing_declared_raster(case):
    _raster(case, "zone", [[1, 2, 3]])
    with pytest.raises(rasterio.errors.RasterioIOError, match="plots_depth.tif"):
        load_case(case, ("zone", "depth"), _as_layers)


@pytest.mark.parametrize(
    "shape, cell_size, name, message",
    [
        ((3, 1), 2, "depth", "share the depth grid"),
        ((1, 3), 1, "depth", "share the depth grid"),
        ((1, 3), 2, "other", "provide the declared layers.*depth"),
    ],
)
def test_family_must_build_declared_layers_on_the_file_grid(case, shape, cell_size, name, message):
    _raster(case, "depth", [[1, 2, 3]])

    def wrong_landscape(rasters, size):
        return Landscape(shape, cell_size, {name: rasters["depth"].reshape(shape)})

    with pytest.raises(ValueError, match=message):
        load_case(case, ("depth",), wrong_landscape)


@pytest.mark.parametrize(
    "name, dtype, value",
    [
        ("zone", "int16", 1),
        ("depth", "uint16", 1),
        ("depth", "int16", 2),
    ],
    ids=["changed-name", "changed-dtype", "changed-value"],
)
def test_case_identity_recognizes_changes_to_named_layers(case, name, dtype, value):
    identity = CaseIdentity()
    _raster(case, "depth", [[0, 1, 0]])
    load_case(case, ("depth",), _as_layers, case_identity=identity)
    _raster(case, name, [[0, value, 0]], dtype=dtype)
    with pytest.raises(ValueError, match="case_folder inputs differ"):
        load_case(case, (name,), _as_layers, case_identity=identity)
