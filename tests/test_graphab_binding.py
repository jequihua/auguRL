"""Graphab binding and evaluator tests, including formula-only lifecycle checks.
Tests that run the real JAR are skipped when the JAR or Java is missing.

Where the JAR and Java are looked for: environment variables AUGURL_GRAPHAB_JAR and AUGURL_JAVA, then
the project's `tools/graphab/graphab-2.8.8.jar` and `tools/jre/*/bin/java(.exe)`, then `java`.

Run with pytest, or directly:  python tests/test_graphab_binding.py
"""

import glob
import json
import os
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from augurl.core import Budget, Plan, Units, render
from augurl.evaluate import EVALUATORS, check_evaluator
from augurl.families.connectivity import agreement_recipe, study_recipe
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.graphab import (
    Graphab,
    GraphabError,
    GraphabEvaluator,
    GraphabResult,
    GraphabSettings,
)
from augurl.families.connectivity.landscape import Restore, cell_capacity, connectivity_landscape
from augurl.families.connectivity.reference import block_patches
from augurl.problem import Problem

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = {c["name"]: c for c in json.loads((ROOT / "tests/fixtures/graphab_2_8_8.json").read_text())["cases"]}
JAR = os.environ.get("AUGURL_GRAPHAB_JAR") or str(ROOT / "tools/graphab/graphab-2.8.8.jar")
_LOCAL = sorted(glob.glob(str(ROOT / "tools/jre/*/bin" / ("java.exe" if os.name == "nt" else "java"))))
JAVA = os.environ.get("AUGURL_JAVA") or (_LOCAL[0] if _LOCAL else shutil.which("java"))
HAVE_GRAPHAB = bool(JAVA) and Path(JAR).is_file()
# The pixel-agreement settings: pixel patches, all pairs linked, no link limit, no threshold, raw cost distances.
# The binding adds `nopathsaved` and `con8` (its defaults); the stored runs saved paths and used four-neighbour
# patch extraction. With four codes and `nomerge` either extraction gives one patch per cell. This is not the complete
# small-fixture profile, which also asks for saved paths and within-patch travel on and off.
EXACT = dict(complete=True, max_cost=None, graph_threshold=None)


def arr(rows):
    return np.array([[np.nan if v is None else v for v in row] for row in rows], float)


def close(a, b, rel=1e-9):
    return abs(a - b) <= rel * max(abs(a), abs(b))


def landscape(seed, shape=(30, 30), share=0.08):
    rng = np.random.default_rng(seed)
    habitat = rng.random(shape) < share
    return habitat, np.where(habitat, 1.0, rng.choice([2.0, 5.0, 20.0], shape))


def unavailable(ok):
    """True when a test cannot run. Under pytest it is then reported as skipped, not as passed."""
    if ok:
        return False
    if "pytest" in sys.modules:
        import pytest

        pytest.skip("Graphab JAR or Java not found")
    return True


def graphab(**settings):
    return Graphab(JAR, JAVA, recipe=GraphabSettings(**settings).to_recipe(), threads=1)


def problem(habitat, resistance, cell_size, evaluator):
    land = connectivity_landscape(habitat, resistance, cell_size)
    return Problem(land, Units(land.shape), {}, Budget({}), evaluator)


# ------------------------------------------------------------------------------------------ no Java
def test_default_command_is_ghabx_with_pixel_patches_and_without_distance_conversion():
    args = GraphabSettings().graphab_arguments()
    ghabx = [
        "--create",
        "p",
        "land.tif",
        "habitat=1",
        "nodata=-32768",
        "maxsize=10.0",
        "con8",
        "dir=.",
        "--linkset",
        "distance=cost",
        "name=linkset_main",
        "maxcost=300.0",
        "nopathsaved",
        "extcost=cost.tif",
        "--graph",
        "name=graph_main",
        "threshold={130.0}",
        "--gmetric",
        "PC",
        "resfile=result.txt",
        "d={130.0}",
        "p=0.01",
    ]
    ghabx = [a.replace("{", "").replace("}", "") for a in ghabx]  # distances are never converted here
    assert not any("{" in a for a in GraphabSettings(patches="maxsize", maxsize=10.0).graphab_arguments())
    expected = [a for a in ghabx if a != "maxsize=10.0"]
    expected[expected.index("habitat=1")] = "habitat=1,2,3,4"
    expected.insert(expected.index("habitat=1,2,3,4") + 1, "nomerge")
    assert args == expected, args
    legacy = GraphabSettings(patches="maxsize", maxsize=10.0).graphab_arguments()
    assert legacy == ghabx, legacy


def test_settings_refuse_contradictions():
    for bad in (dict(patches="pixel", maxsize=10.0), dict(patches="maxsize"), dict(patches="cells"), dict(p=1.0)):
        try:
            GraphabSettings(**bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


@pytest.mark.parametrize(("neighbours", "count"), [(4, 6), (8, 5)])
def test_block_patch_count_raster_and_command(tmp_path, monkeypatch, neighbours, count):
    import rasterio

    habitat = np.array([[1, 0, 1, 0, 1], [0, 1, 0, 0, 0], [1, 1, 1, 1, 0]], dtype=bool)
    labels = block_patches(habitat, 2, neighbours)
    assert len(np.unique(labels[habitat])) == count
    expected_land = [[1, 0, 2, 0, 1], [0, 1, 0, 0, 0], [3, 3, 4, 4, 0]]

    def read_inputs(command, run):
        assert "habitat=1,2,3,4" in command
        assert "nomerge" in command
        assert ("con8" in command) == (neighbours == 8)
        with rasterio.open(run / "land.tif") as raster:
            np.testing.assert_array_equal(raster.read(1), expected_land)
        (run / "result.txt").write_text("PC\td\n0.1\t10\n", encoding="utf-8")

    jar = tmp_path / "unused.jar"
    jar.touch()
    recipe = replace(agreement_recipe(10, 0.5), patches="block", block_size=2, patch_neighbourhood=neighbours)
    with Graphab(jar, recipe=recipe, work_dir=tmp_path) as binding:
        monkeypatch.setattr(binding, "_call", read_inputs)
        result = binding.score(habitat, np.ones(habitat.shape))
    assert result.patches == count
    assert result.recipe == recipe.to_mapping()


def test_fewer_than_two_patches_is_answered_without_graphab(tmp_path, monkeypatch):
    jar = tmp_path / "unused.jar"
    jar.touch()
    monkeypatch.setattr(Graphab, "_call", lambda *args: pytest.fail("Graphab must not be called"))
    empty = np.zeros((6, 8), bool)
    one = np.zeros((6, 8), bool)
    one[2, 3] = True
    block = np.zeros((6, 8), bool)
    block[2:4, 3:6] = True  # merged mode: one clump of six cells
    mixed = block.copy()
    mixed[5, 0] = True
    cases = (
        (GraphabSettings(), empty, 0.0, 0),
        (GraphabSettings(), one, 100.0, 1),
        (GraphabSettings(minarea=1.0), empty, 0.0, 0),
        (GraphabSettings(patches="block", block_size=8, minarea=1.0), empty, 0.0, 0),
        (GraphabSettings(patches="block", block_size=8), block, 600.0, 1),
        (GraphabSettings(patches="block", block_size=8, minarea=0.015), mixed, 600.0, 1),
        (GraphabSettings(patches="block", block_size=8, minarea=0.07), mixed, 0.0, 0),
        (GraphabSettings(patches="merged"), empty, 0.0, 0),
        (GraphabSettings(patches="merged"), block, 600.0, 1),
        (GraphabSettings(patches="merged", minarea=1.0), empty, 0.0, 0),
        (GraphabSettings(patches="maxsize", maxsize=10.0), empty, 0.0, 0),
        (GraphabSettings(patches="maxsize", maxsize=10.0, minarea=1.0), empty, 0.0, 0),
    )
    for settings, habitat, area, count in cases:
        for metric in ("PC", "EC"):
            recipe = replace(settings, metric=metric).to_recipe()
            evaluator = GraphabEvaluator(recipe, jar=jar, java="no-such-java")
            try:
                instance = problem(habitat, np.ones((6, 8)), 10.0, evaluator)
                indicators = instance.initial_score.indicators
                binding = evaluator.binding
                direct = binding.score(habitat, np.ones((6, 8)), outside=~habitat)
                assert direct.value == pytest.approx(area**2 / 4800.0**2 if metric == "PC" else area)
                assert direct.patches == count
                assert direct.commands == ()
                assert direct.route == indicators.route == "formula"
                assert indicators.values["PC"] == pytest.approx(area**2 / 4800.0**2)
                assert indicators.values["EC"] == pytest.approx(area)
                assert indicators.values["N"] == pytest.approx(area**2)
                assert indicators.domain_area == 4800.0
                assert indicators.recipe == direct.recipe == recipe.to_mapping()
                if habitat.any():
                    with pytest.raises(ValueError, match="outside the study area"):
                        binding.score(habitat, np.ones((6, 8)), outside=np.ones((6, 8), bool))
                assert binding.run_count == 0
            finally:
                evaluator.close()


def test_minimum_area_formula_counts_only_retained_capacity(tmp_path):
    jar = tmp_path / "unused.jar"
    jar.touch()
    habitat = np.array([[1, 1, 0, 1]], dtype=bool)
    resistance = np.ones(habitat.shape)
    settings = GraphabSettings(patches="block", block_size=4, minarea=0.015)
    with Graphab(jar, settings=settings) as binding:
        score = binding.score(habitat, resistance, capacity=[[2, 3, 0, 50]], cell_size=10.0)
        assert score.patches == 1
        assert score.commands == ()
        assert score.value == 5**2 / 400**2
    with Graphab(jar, settings=GraphabSettings(minarea=0.015)) as binding:
        with pytest.raises(ValueError, match="larger than one cell"):
            binding.score(habitat, resistance, cell_size=10.0)
        assert binding.run_count == 0


@pytest.mark.parametrize("cell_size, minimum", [(10.0, 0.02), (20.0, 0.08)])
def test_equal_area_patches_are_retained_on_the_three_patch_strip(cell_size, minimum):
    habitat = np.zeros((3, 10), bool)
    habitat[1] = [1, 1, 1, 0, 1, 1, 0, 1, 1, 1]
    labels = block_patches(habitat, 10, cell_size=cell_size, minarea=minimum)
    assert sorted(np.bincount(labels.ravel())[1:]) == [2, 3, 3]


def test_uncertain_patch_counts_are_refused_before_graphab(tmp_path, monkeypatch):
    jar = tmp_path / "unused.jar"
    jar.touch()
    monkeypatch.setattr(Graphab, "_call", lambda *args: pytest.fail("Graphab must not be called"))
    cases = (
        (GraphabSettings(patches="merged", minarea=0.01), [[1, 0, 1]], "merged patches with minarea"),
        (GraphabSettings(patches="merged", minarea=0.01), [[1, 0, 0]], "merged patches with minarea"),
        (GraphabSettings(patches="maxsize", maxsize=10.0), [[1, 0, 0]], "legacy maxsize"),
        (GraphabSettings(patches="maxsize", maxsize=10.0), [[1, 1, 1]], "legacy maxsize"),
        (GraphabSettings(patches="maxsize", maxsize=10.0, minarea=0.01), [[1, 0, 1]], "maxsize patches with minarea"),
    )
    for settings, habitat, message in cases:
        land = connectivity_landscape(habitat, np.ones(np.shape(habitat)), 10.0)
        state = render(land, Units(land.shape), {}, Budget({}), Plan())
        evaluator = GraphabEvaluator(settings.to_recipe(), jar=jar, java="no-such-java")
        evaluator.prepare(None)
        try:
            binding = evaluator.binding
            with pytest.raises(ValueError, match=message + ".*unsupported"):
                binding.score(state.layers["habitat"], state.layers["resistance"], cell_size=state.cell_size)
            with pytest.raises(ValueError, match=message + ".*unsupported"):
                evaluator.evaluate(state)
            assert binding.run_count == 0
        finally:
            evaluator.close()


def test_restoration_joining_last_two_patches_uses_formula(tmp_path, monkeypatch):
    jar = tmp_path / "unused.jar"
    jar.touch()
    monkeypatch.setattr(Graphab, "_call", lambda *args: pytest.fail("Graphab must not be called"))
    land = connectivity_landscape([[1, 0, 1], [0, 0, 0]], [[1, 20, 1], [20, 20, 20]], 2.0)
    state = render(
        land, Units(land.shape), {"restore": Restore({1}, 1)}, Budget({"selections": 1}), Plan({("restore", 1)})
    )
    assert state.layers["habitat"].tolist() == [[True, True, True], [False, False, False]]
    for metric in ("PC", "EC"):
        settings = GraphabSettings(patches="merged", metric=metric)
        evaluator = GraphabEvaluator(settings.to_recipe(), jar=jar, java="no-such-java")
        evaluator.prepare(None)
        try:
            binding = evaluator.binding
            direct = binding.score(state.layers["habitat"], state.layers["resistance"], cell_size=state.cell_size)
            indicators = evaluator.evaluate(state)
            # Three joined 4-unit cells: N=12^2, full rectangle A=24, PC=144/576.
            assert direct.value == (0.25 if metric == "PC" else 12.0)
            assert direct.patches == 1
            assert direct.route == indicators.route == "formula"
            assert indicators.values["PC"] == 0.25
            assert indicators.values["EC"] == 12.0
            assert indicators.values["N"] == 144.0
            assert indicators.domain_area == 24.0
            assert direct.commands == ()
            assert binding.run_count == 0
        finally:
            evaluator.close()


def test_evaluator_formula_lifecycle_and_environment_discovery(tmp_path, monkeypatch):
    jar = tmp_path / "unused.jar"
    jar.touch()
    monkeypatch.setenv("AUGURL_GRAPHAB_JAR", str(jar))
    monkeypatch.setenv("AUGURL_JAVA", "no-such-java")
    assert EVALUATORS["graphab"] is GraphabEvaluator
    for metric, habitat in (("PC", [[1, 0]]), ("EC", [[0, 0]])):
        recipe = study_recipe(80, metric=metric)
        evaluator = GraphabEvaluator(recipe, work_dir=tmp_path)
        with pytest.raises(RuntimeError, match="prepare"):
            evaluator.evaluate(None)
        instance = problem(habitat, [[1, 1]], 2, evaluator)
        binding = evaluator.binding
        root = binding.root
        try:
            evaluator.prepare(instance)
            assert evaluator.binding is binding
            assert binding.jar == jar
            assert binding.java == "no-such-java"
            assert binding.run_count == 0
            result = instance.initial_score.indicators
            assert result.route == "formula"
            assert result.domain_area == 8.0
            assert result.recipe == recipe.to_mapping()
            assert result.recipe["metric"] == metric
            assert result.values["PC"] == (0.25 if metric == "PC" else 0.0)
            assert result.values["EC"] == (4.0 if metric == "PC" else 0.0)
            assert result.values["N"] == (16.0 if metric == "PC" else 0.0)
            assert result.seconds >= 0
            assert evaluator.settings == recipe.to_mapping()
            state = instance.initial_score.state
            with pytest.raises(ValueError, match="capacity"):
                evaluator.evaluate(
                    SimpleNamespace(
                        layers={"habitat": state.layers["habitat"], "capacity": cell_capacity(state) + 1},
                        cell_size=state.cell_size,
                    )
                )
        finally:
            instance.close()
        evaluator.close()
        assert not root.exists()
        with pytest.raises(RuntimeError, match="prepare"):
            evaluator.evaluate(None)


def test_public_binding_exposes_prepared_tools_and_run_controls(tmp_path):
    jar = tmp_path / "unused.jar"
    jar.touch()
    evaluator = GraphabEvaluator(study_recipe(80), jar=jar, java="no-such-java", work_dir=tmp_path)
    assert evaluator.binding is None
    evaluator.prepare(None)
    binding = evaluator.binding
    root = binding.root
    try:
        assert binding.jar == jar
        assert binding.java == "no-such-java"
        assert binding.java_command[0] == binding.java
        assert binding.java_command[binding.java_command.index("-jar") + 1] == str(jar)
        assert binding.run_count == 0
        assert binding.keep_runs is False
        assert binding.timeout == 600.0
        binding.keep_runs = True
        binding.timeout = 2.0
        assert evaluator.binding.keep_runs is True
        assert evaluator.binding.timeout == 2.0
        assert evaluator.timeout == 600.0
    finally:
        evaluator.close()
    assert evaluator.binding is None
    assert root.is_dir()


def test_evaluator_forwards_supplied_capacities_without_changing_area_route(tmp_path, monkeypatch):
    jar = tmp_path / "unused.jar"
    jar.touch()
    land = connectivity_landscape([[1, 0, 1]], [[1, 2, 1]], 10)
    state = render(land, Units(land.shape), {}, Budget({}), Plan())
    calls = []

    def score(binding, habitat, resistance, **kwargs):
        calls.append((habitat, kwargs["capacity"]))
        return GraphabResult("PC", 0.25, "graphab", 2, 0.0, (), binding.settings)

    evaluator = GraphabEvaluator(agreement_recipe(10, 0.5), jar=jar, java="no-such-java")
    evaluator.prepare(None)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(Graphab, "score", score)
            evaluator.evaluate(state)
            supplied = np.array([[0.0, 0.0, 25.0]])
            evaluator.evaluate(replace(state, layers={**state.layers, "capacity": supplied}))
            assert calls[0][1] is None
            assert calls[1][0] is state.layers["habitat"]  # Zero capacity does not remove graph nodes.
            np.testing.assert_array_equal(calls[1][1], supplied)
            for bad in (np.array([1, 0, 1]), np.array([[1, 1, 1]]), np.array([[-1, 0, 1]]), np.array([[np.nan, 0, 1]])):
                with pytest.raises(ValueError, match="capacity"):
                    evaluator.evaluate(replace(state, layers={**state.layers, "capacity": bad}))
            assert len(calls) == 2
        single = replace(
            state,
            layers={
                **state.layers,
                "habitat": np.array([[True, False, False]]),
                "capacity": np.array([[25.0, 0.0, 0.0]]),
            },
        )
        result = evaluator.evaluate(single)
        assert result.route == "formula"
        assert result.values["PC"] == pytest.approx(625.0 / 90000.0)
        assert result.values["EC"] == pytest.approx(25.0)
        assert result.values["N"] == pytest.approx(625.0)
        assert evaluator.binding.run_count == 0
    finally:
        evaluator.close()


# ------------------------------------------------------------------------------------------ real JAR
def test_graphab_evaluator_contract(tmp_path):
    if unavailable(HAVE_GRAPHAB):
        return
    habitat = np.zeros((6, 8), dtype=bool)
    habitat[2, 2] = True
    land = connectivity_landscape(habitat, np.ones(habitat.shape), 1)
    evaluator = GraphabEvaluator(agreement_recipe(8, 0.5), jar=JAR, java=JAVA, threads=1, work_dir=tmp_path)
    try:
        instance = Problem(land, Units(land.shape), {"restore": Restore({29}, 1)}, Budget({"selections": 1}), evaluator)
        # The second patch takes the real JAR route on both full evaluations.
        plan = instance.apply(Plan(), ("restore", 29))
        check_evaluator(instance, [plan], full_rel_tol=1e-12, full_abs_tol=0, update_rel_tol=1e-9, update_abs_tol=0)
        assert evaluator.binding.run_count >= 2
    finally:
        evaluator.close()


def test_evaluator_reproduces_stored_graphab_scores():
    if unavailable(HAVE_GRAPHAB):
        return
    for name in (
        "block and cell, uniform resistance, d=5",
        "50 scattered cells, mixed resistance",
        "wall of NaN in the cost raster",
    ):
        case = FIXTURES[name]
        recipe = agreement_recipe(case["d"], case["p"])
        evaluator = GraphabEvaluator(recipe, jar=JAR, java=JAVA, threads=1)
        try:
            instance = problem(arr(case["capacity"]) > 0, arr(case["resistance"]), case["cell_size"], evaluator)
            r = instance.initial_score.indicators
            assert r.route == "graphab"
            assert close(r.values["PC"], case["pc"]), (name, r.values["PC"], case["pc"])
            assert r.recipe == recipe.to_mapping()
            assert r.domain_area == instance.landscape.domain_area
            assert r.seconds > 0
        finally:
            evaluator.close()


def test_evaluator_binding_and_python_agree_on_a_new_landscape():
    if unavailable(HAVE_GRAPHAB):
        return
    habitat, res = landscape(1)
    for metric in ("PC", "EC"):
        recipe = agreement_recipe(8, 0.5, metric=metric)
        evaluator = GraphabEvaluator(recipe, jar=JAR, java=JAVA, threads=1)
        try:
            instance = problem(habitat, res, 10.0, evaluator)
            r = instance.initial_score.indicators
            if metric == "PC":  # One extra Graphab call for direct adapter/binding comparison.
                with Graphab(JAR, JAVA, recipe=recipe, threads=1) as g:
                    direct = g.score(habitat, res, cell_size=10.0)
                print(f"Additional Graphab comparison call: {direct.seconds:.3f} s")
                assert close(r.values[metric], direct.value)
                assert direct.patches == int(habitat.sum())
        finally:
            evaluator.close()
        ref = ReferenceEvaluator(recipe).evaluate(
            SimpleNamespace(
                layers={"capacity": habitat * 100.0, "resistance": res},
                cell_size=10.0,
            )
        )
        assert close(r.values[metric], ref.values[metric]), (metric, r.values[metric])
        assert r.recipe == ref.recipe == recipe.to_mapping()
        assert r.units == ref.units


def test_supplied_capacities():
    if unavailable(HAVE_GRAPHAB):
        return
    case = FIXTURES["supplied capacities, plan 3"]
    with graphab(d=case["d"], p=case["p"], **EXACT) as g:
        r = g.score(
            arr(case["nodes"]) > 0, arr(case["resistance"]), cell_size=case["cell_size"], capacity=arr(case["capacity"])
        )
    assert close(r.value, case["pc"]), (r.value, case["pc"])


def test_ghabx_defaults_run_and_patch_modes_differ_as_documented():
    if unavailable(HAVE_GRAPHAB):
        return
    habitat, res = landscape(2, share=0.10)
    habitat[10:12, 10:12] = True  # a 2 x 2 block: one patch under maxsize=10, four in pixel mode
    res[10:12, 10:12] = 1.0
    with graphab() as g:
        pixel = g.score(habitat, res, cell_size=10.0)
    with graphab(patches="maxsize", maxsize=10.0) as g:
        legacy = g.score(habitat, res, cell_size=10.0)
    with graphab(patches="merged") as g:
        merged = g.score(habitat, res, cell_size=10.0)
    assert 0 < pixel.value < 1 and pixel.patches == int(habitat.sum()) and pixel.d_in_cost_units == 130.0
    assert merged.patches < pixel.patches and legacy.value != pixel.value


def test_failures_are_reported_with_graphab_output():
    if unavailable(HAVE_GRAPHAB):
        return
    two = np.zeros((6, 12), bool)
    two[2, 2] = two[2, 7] = True
    with Graphab(JAR, JAVA, threads=1, java_options=("-Dno.such.option", "-XX:NoSuchFlag")) as g:
        try:
            g.score(two, np.ones((6, 12)), cell_size=10.0)
        except GraphabError as e:
            assert "exit" in str(e)
        else:
            raise AssertionError("expected a failure from an invalid Java option")
        root = g.root
    assert not root.exists()  # everything cleaned up


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
