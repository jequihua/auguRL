"""Case loading, spatial refusals and exact restoration through the shared core."""

from dataclasses import replace

import numpy as np
import pytest
import rasterio
import shapefile
from rasterio import Affine
from rasterio.crs import CRS

from augurl.core import Budget, Plan, Protect, Units, render
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.families.connectivity.recipe import training_recipe
from augurl.io import load, load_problem
from augurl.io.footprints import load_footprints

TRANSFORM = Affine(1, 0, 0, 0, -1, 3)
CRS_METRES = CRS.from_epsg(3035)
RECIPE = training_recipe(100, 0.01, min_probability=0.001)


def _write_case(
    case,
    *,
    habitat_crs=CRS_METRES,
    resistance_crs=CRS_METRES,
    candidate_crs=CRS_METRES,
    habitat_transform=TRANSFORM,
    resistance_transform=TRANSFORM,
    resistance_shape=(3, 4),
    empty_candidates=False,
    id_field="candidate_",
    id_decimals=0,
    ids=(91, 7),
):
    case.mkdir(exist_ok=True)
    habitat = np.zeros((3, 4), dtype="int16")
    habitat[0, 0], habitat[2, 3] = 1, -9999
    resistance = np.full(resistance_shape, 9, dtype="float64")
    if resistance_shape == habitat.shape:
        resistance[0] = [np.nan, 0, -2, np.inf]
        resistance[2, 1:3] = [-9999, np.nan]
    for layer, values, crs, transform in (
        ("habitat", habitat, habitat_crs, habitat_transform),
        ("resistance", resistance, resistance_crs, resistance_transform),
    ):
        with rasterio.open(
            case / f"{case.name}_{layer}.tif",
            "w",
            driver="GTiff",
            height=values.shape[0],
            width=values.shape[1],
            count=1,
            dtype=values.dtype,
            crs=crs,
            transform=transform,
            nodata=-9999,
        ) as target:
            target.write(values, 1)
    path = case / f"{case.name}_candidates.shp"
    with shapefile.Writer(str(path), shapeType=shapefile.POLYGON) as writer:
        writer.field(id_field, "N", size=24, decimal=id_decimals)
        writer.field("price", "N", decimal=2)
        writer.field("label", "C")
        writer.field("incomplete", "N", decimal=2)
        rows = () if empty_candidates else ((ids[0], 1, 3.5, 2), (ids[1], 2.5, 6.5, None))
        for unit_id, left, price, missing in rows:
            writer.poly([[(left, 1), (left, 2), (left + 0.5, 2), (left + 0.5, 1), (left, 1)]])
            writer.record(unit_id, price, "text", missing)
    projection = path.with_suffix(".prj")
    if candidate_crs is None:
        projection.unlink(missing_ok=True)
    else:
        projection.write_text(candidate_crs.to_wkt(), encoding="utf-8")


@pytest.mark.parametrize("id_field", ["id", "candidate_"])
def test_loader_accepts_integral_decimal_ids_without_changing_attributes(tmp_path, id_field):
    case = tmp_path / "decimal-ids"
    _write_case(case, id_field=id_field, id_decimals=15, ids=(1134.0, 16.0))
    with pytest.warns(UserWarning, match="omitted attribute columns"):
        problem = load_problem(case, 2, RECIPE, cache_dir=tmp_path / "cache")
    try:
        assert problem.units.ids == (1134, 16)
        assert all(type(value) is int for value in problem.units.ids)
        assert problem.units.attributes[id_field].dtype.kind == "f"
        np.testing.assert_array_equal(problem.units.attributes[id_field], [1134.0, 16.0])
        assert problem.apply(Plan(), ("restore", 1134)).choices == frozenset({("restore", 1134)})
        assert problem.apply(Plan(), ("restore", 16)).choices == frozenset({("restore", 16)})
    finally:
        problem.close()
    # Conversion belongs to file loading; direct core callers remain strict.
    with pytest.raises(ValueError, match="unit ID must be a nonnegative integer"):
        Units((1, 2), ids=(1134.0, 16.0))


def test_loader_refuses_invalid_numeric_candidate_ids(tmp_path, monkeypatch):
    case = tmp_path / "invalid-ids"
    _write_case(case)
    path = case / f"{case.name}_candidates.shp"
    footprints = load_footprints(path, (3, 4), TRANSFORM, cache_dir=tmp_path / "cache")

    # Substitute raw columns: DBF numeric writing would erase bool's type.
    def check_id(invalid):
        malformed = replace(footprints, attributes={**footprints.attributes, "candidate_": (invalid, 7)})
        monkeypatch.setattr(load, "load_footprints", lambda *args, **kwargs: malformed)
        with pytest.warns(UserWarning, match="omitted attribute columns"):
            with pytest.raises(ValueError, match="unit ID must be a nonnegative integer"):
                load_problem(case, 2, RECIPE, cache_dir=tmp_path / "cache")

    for invalid in (1.5, float("nan"), float("inf"), -float("inf"), -1.0, -1, True, np.bool_(True)):
        check_id(invalid)


def test_shared_edge_tolerance_retains_fractions_and_caps_rendered_coverage():
    limit = 1 + 1e-6
    for total in (1, np.nextafter(limit, 0), limit, np.nextafter(limit, np.inf)):
        fractions = np.array([0.5, total - 0.5])
        kwargs = dict(ids=(91, 7), cells=[0, 0], fractions=fractions, starts=[0, 1, 2])
        if total > limit:
            with pytest.raises(ValueError, match=r"sum to more than 1 \+ 1e-6"):
                Units((1, 1), **kwargs)
            continue
        units = Units((1, 1), **kwargs)
        np.testing.assert_array_equal(units.fractions, fractions)
        np.testing.assert_array_equal(units.coverage((91, 7)), [[1]])
        state = render(
            connectivity_landscape([[0]], [[9]], 1),
            units,
            {"protect": Protect({91, 7})},
            Budget({"selections": 2}),
            Plan({("protect", 91), ("protect", 7)}),
        )
        np.testing.assert_array_equal(state.designation_coverage, [[1]])
        np.testing.assert_array_equal(Restore({91, 7}, 1).restored_cells(units, 91), [0])
    # The tolerance never broadens the inclusive per-polygon half-coverage rule.
    units = Units((1, 2), ids=(91, 7), cells=[0, 1], fractions=[np.nextafter(0.5, 0), 0.5], starts=[0, 1, 2])
    restore = Restore({91, 7}, 1)
    assert restore.restored_cells(units, 91).size == 0
    np.testing.assert_array_equal(restore.restored_cells(units, 7), [1])


def test_loader_outside_cells_numeric_columns_and_half_coverage(tmp_path):
    case = tmp_path / "prepared"
    _write_case(case)
    # Equal projection parameters, with a deliberately different system name.
    prj = case / f"{case.name}_candidates.prj"
    wkt = CRS_METRES.to_wkt()
    renamed = wkt.replace(wkt.split('"')[1], "Different name", 1)
    assert renamed != wkt
    prj.write_text(renamed, encoding="utf-8")
    with pytest.warns(UserWarning) as omitted:
        problem = load_problem(case, 2, RECIPE, cache_dir=tmp_path / "cache")
    try:
        assert len(omitted) == 1
        assert str(omitted[0].message) == (
            "candidates: omitted attribute columns: 'label' (non-numeric values), 'incomplete' (missing values)"
        )
        assert set(problem.units.attributes) == {"candidate_", "price"}
        np.testing.assert_array_equal(problem.units.attributes["price"], [3.5, 6.5])
        np.testing.assert_array_equal(problem.units.fractions, [0.5, 0.5])
        np.testing.assert_array_equal(
            np.flatnonzero(np.isnan(problem.landscape.layers["resistance"])), [1, 2, 3, 9, 10, 11]
        )
        assert problem.landscape.layers["resistance"][0, 0] == 1
        plan = problem.apply(Plan(), ("restore", 91))
        state = problem.render(plan)
        np.testing.assert_array_equal(
            np.flatnonzero(state.layers["habitat"] & ~problem.landscape.layers["habitat"]), [5]
        )
        assert state.layers["resistance"].flat[5] == 1
        assert state.balances == {"selections": 1}
        np.testing.assert_array_equal(
            np.isnan(state.layers["resistance"]), np.isnan(problem.landscape.layers["resistance"])
        )
    finally:
        problem.close()
    # Some documented crop folders contain no candidates. Their DBF schema,
    # including empty text columns, must not become invented numeric columns.
    _write_case(case, empty_candidates=True)
    with pytest.warns(UserWarning, match="'label' \\(non-numeric values\\)"):
        empty = load_problem(case, 2, RECIPE, cache_dir=tmp_path / "cache")
    try:
        assert empty.units.ids == ()
        assert set(empty.units.attributes) == {"candidate_", "price", "incomplete"}
        assert empty.available_actions(Plan()) == ()
        assert empty.initial_score.indicators.values["PC"] > 0
    finally:
        empty.close()


def test_loader_requires_recipe_without_a_producer(tmp_path):
    with pytest.raises(ValueError) as error:
        load_problem(tmp_path / "missing-case", 2)
    assert str(error.value) == "recipe is required unless a producer is supplied"


def test_loader_refuses_bad_crs_grid_and_budget_with_layer_names(tmp_path):
    case = tmp_path / "prepared"
    cases = []
    for layer in ("habitat", "resistance", "candidate"):
        label = "candidates" if layer == "candidate" else layer
        for crs, reason in (
            (None, "missing CRS"),
            (CRS.from_epsg(4326), "projected in metres"),
            (CRS.from_epsg(2263), "projected in metres"),
        ):
            cases.append(({f"{layer}_crs": crs}, f"{label}:.*{reason}"))
    cases.extend(
        [
            ({"habitat_transform": Affine(1, 0, 0, 0, -2, 3)}, "habitat:.*square"),
            ({"resistance_transform": Affine(1, 0, 0, 0, -2, 3)}, "resistance:.*square"),
            ({"resistance_transform": Affine(1, 0, 0.5, 0, -1, 3)}, "resistance:.*grid"),
            ({"resistance_shape": (2, 4)}, "resistance:.*grid"),
            ({"resistance_crs": CRS.from_epsg(32632)}, "resistance:.*CRS"),
            ({"candidate_crs": CRS.from_epsg(32632)}, "candidates:.*CRS"),
        ]
    )
    for overrides, message in cases:
        _write_case(case, **overrides)
        with pytest.raises(ValueError, match=message):
            load_problem(case, 2, RECIPE, cache_dir=tmp_path / "cache")
    for budget in (-1, 0.5, True):
        with pytest.raises(ValueError, match="budget.*nonnegative integer"):
            load_problem(case, budget, RECIPE, cache_dir=tmp_path / "cache")
