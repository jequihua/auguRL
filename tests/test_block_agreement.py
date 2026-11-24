"""Compare block-patch PC and single-cell restoration gains with Graphab."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from augurl.core import Budget, Plan, Units, render
from augurl.families.connectivity import ConnectivityRecipe
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.graphab import Graphab
from augurl.families.connectivity.landscape import connectivity_landscape
from augurl.families.connectivity.reference import block_patches
from test_graphab_binding import HAVE_GRAPHAB, JAR, JAVA


def block_raster(seed, *, restore=None, outside_row=None):
    shape = (24, 30)
    rng = np.random.default_rng(seed)
    habitat = rng.random(shape) < 0.3
    resistance = rng.integers(1, 11, shape).astype(float)
    if restore is not None:
        assert not habitat[restore]
        habitat[restore] = True
    resistance[habitat] = 1
    if outside_row is not None:
        habitat[outside_row] = False
        resistance[outside_row] = np.nan
    land = connectivity_landscape(habitat, resistance, cell_size=10)
    return render(land, Units(shape), {}, Budget({}), Plan())


def block_recipe(size):
    return ConnectivityRecipe(10, 0.5, patches="block", block_size=size)


def graphab_pc(recipe, state):
    with Graphab(JAR, JAVA, recipe=recipe, threads=1) as binding:
        resistance = state.layers["resistance"]
        result = binding.score(
            state.layers["habitat"], resistance, cell_size=state.cell_size, outside=np.isnan(resistance)
        )
        assert result.route == "graphab" and len(result.commands) == 1
        return result.value


def test_block_scores_and_gains_match_stored_graphab_pc():
    fixture = json.loads((Path(__file__).parent / "fixtures" / "block_pc.json").read_text(encoding="utf-8"))
    errors, gain_errors = [], []
    baseline = {}
    for seed in (1, 2, 3):
        state = block_raster(seed)
        for size in (1, 2, 3, 5, 30):
            measured = ReferenceEvaluator(block_recipe(size)).evaluate(state).values["PC"]
            expected = fixture["pc"][str(seed)][str(size)]
            assert measured == pytest.approx(expected, rel=1e-9, abs=0), (seed, size)
            errors.append(abs(measured - expected) / expected)
            baseline[seed, size] = measured

    restored = fixture["restorations"]
    assert len(restored) == len({tuple(item["cell"]) for item in restored}) == 3
    for item in restored:
        cell = tuple(item["cell"])
        state = block_raster(1, restore=cell)
        for size in (3, 5):
            measured = ReferenceEvaluator(block_recipe(size)).evaluate(state).values["PC"]
            expected = item["pc"][str(size)]
            assert measured == pytest.approx(expected, rel=1e-9, abs=0), (cell, size)
            errors.append(abs(measured - expected) / expected)
            gain = measured - baseline[1, size]
            graphab_gain = expected - fixture["pc"]["1"][str(size)]
            assert gain == pytest.approx(graphab_gain, rel=1e-9, abs=0), (cell, size)
            gain_errors.append(abs(gain - graphab_gain) / graphab_gain)
    print(f"Largest relative differences from stored Graphab: PC {max(errors):.6g}, gain {max(gain_errors):.6g}")


@pytest.mark.skipif(not HAVE_GRAPHAB, reason="Graphab JAR or Java not found")
@pytest.mark.parametrize(("size", "outside_row"), [(5, None), (3, 11)])
def test_block_scores_match_live_graphab(size, outside_row):
    state = block_raster(1, outside_row=outside_row)
    recipe = block_recipe(size)
    expected = graphab_pc(recipe, state)
    measured = ReferenceEvaluator(recipe).evaluate(state).values["PC"]
    assert measured == pytest.approx(expected, rel=1e-9, abs=0)
    print(f"Live relative PC difference for block size {size}: {abs(measured - expected) / expected:.6g}")


@pytest.mark.skipif(not HAVE_GRAPHAB, reason="Graphab JAR or Java not found")
def test_whole_raster_block_matches_merged_patches_in_graphab():
    state = block_raster(1)
    recipe = block_recipe(30)
    measured = graphab_pc(recipe, state)
    expected = graphab_pc(replace(recipe, patches="merged", block_size=None), state)
    assert measured == pytest.approx(expected, rel=1e-9, abs=0)
    print(f"Live relative PC difference for merged patches: {abs(measured - expected) / expected:.6g}")


def test_minimum_patch_area_matches_stored_graphab_pc():
    fixture = json.loads((Path(__file__).parent / "fixtures" / "block_minarea_pc.json").read_text(encoding="utf-8"))
    state = block_raster(fixture["seed"])
    habitat = state.layers["habitat"]
    errors = []
    for size in (2, 3, 5, 30):
        expected = fixture["blocks"][str(size)]
        recipe = replace(block_recipe(size), minarea=fixture["minarea"])
        assert block_patches(habitat, size).max() == expected["unfiltered"]
        retained = block_patches(habitat, size, cell_size=state.cell_size, minarea=recipe.minarea)
        assert retained.max() == expected["retained"]
        assert 2 <= expected["retained"] < expected["unfiltered"]
        measured = ReferenceEvaluator(recipe).evaluate(state).values["PC"]
        assert measured == pytest.approx(expected["pc"], rel=1e-9, abs=0), size
        errors.append(abs(measured - expected["pc"]) / expected["pc"])
    print(f"Largest relative PC difference for a minimum area: {max(errors):.6g}")


@pytest.mark.skipif(not HAVE_GRAPHAB, reason="Graphab JAR or Java not found")
def test_minimum_patch_area_matches_live_graphab():
    state = block_raster(1)
    recipe = replace(block_recipe(3), minarea=0.015)
    expected = graphab_pc(recipe, state)
    measured = ReferenceEvaluator(recipe).evaluate(state).values["PC"]
    assert measured == pytest.approx(expected, rel=1e-9, abs=0)
    print(f"Live relative PC difference for a minimum area: {abs(measured - expected) / expected:.6g}")
