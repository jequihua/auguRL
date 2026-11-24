"""Recipe identities, unsupported settings and exact binding translation; no Java."""

import json
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import numpy as np
import pytest

from augurl.core import Budget, Plan, Units, render
from augurl.families.connectivity import (
    ConnectivityRecipe,
    Kernel,
    agreement_recipe,
    study_recipe,
    training_recipe,
)
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.fixed_graph import FixedGraphEvaluator
from augurl.families.connectivity.graphab import Graphab, GraphabEvaluator, GraphabSettings, graphab_settings
from augurl.families.connectivity.landscape import connectivity_landscape


def test_named_recipes_roundtrip_and_supported_evaluators(tmp_path):
    jar = tmp_path / "unused.jar"
    jar.touch()  # Construction and formula scoring do not start Java.
    cases = (
        (agreement_recipe(8, 0.5), None, None),
        (study_recipe(), "link_set", None),
        (training_recipe(80, min_probability=0.01), None, "min_probability"),
    )

    def check_recipe(recipe, reference_refusal, graphab_refusal):
        assert ConnectivityRecipe.from_mapping(json.loads(json.dumps(recipe.to_mapping()))) == recipe
        assert hash(ConnectivityRecipe.from_mapping(recipe.to_mapping())) == hash(recipe)
        with pytest.raises(FrozenInstanceError):
            recipe.kernel_distance = 99
        for evaluator, refusal in (
            (lambda: ReferenceEvaluator(recipe), reference_refusal),
            (lambda: Graphab(jar, "no-java", recipe=recipe), graphab_refusal),
            (lambda: GraphabEvaluator(recipe, jar=jar, java="no-java"), graphab_refusal),
        ):
            if refusal:
                with pytest.raises(ValueError, match=refusal):
                    evaluator()
            else:
                instance = evaluator()
                assert instance.recipe == recipe
                instance.close()

    for recipe, reference_refusal, graphab_refusal in cases:
        check_recipe(recipe, reference_refusal, graphab_refusal)
    agreement, study, training = (row[0] for row in cases)
    assert agreement.link_set == "complete"
    assert agreement.max_cost is None
    assert agreement.graph_threshold is None
    assert agreement.min_probability == 0
    assert study.patches == training.patches == "pixel"
    assert study.kernel_distance == 130
    assert study.kernel_probability == 0.01
    assert study.link_set == "planar"
    assert study.max_cost == 300
    assert study.graph_threshold == 130
    assert study.save_paths is False
    assert study.within_patch_travel is False
    assert training.link_set == "complete"
    assert training.max_cost is None
    assert training.graph_threshold is None
    assert training.min_probability == 0.01
    assert study_recipe(80).kernel_distance == training.kernel_distance
    assert study_recipe(80).kernel_probability == training.kernel_probability
    assert study_recipe(80).graph_threshold == 80
    assert agreement_recipe(80, 0.01) == training_recipe(80)
    assert ReferenceEvaluator(Kernel(80, 0.01), min_probability=0.01).recipe == training
    assert ReferenceEvaluator(kernel=Kernel(80, 0.01)).recipe == training_recipe(80)
    numpy_values = replace(
        agreement, kernel_distance=np.float32(8), patch_neighbourhood=np.int64(8), nodata_value=np.int16(-32768)
    )
    assert ConnectivityRecipe.from_mapping(json.loads(json.dumps(numpy_values.to_mapping()))) == agreement


def test_block_size_and_pixel_recipe_mapping():
    pixel = training_recipe(100, 0.01, min_probability=0.001)
    expected = {
        "kernel_distance": 100.0,
        "kernel_probability": 0.01,
        "patches": "pixel",
        "patch_neighbourhood": 8,
        "maxsize": None,
        "minarea": None,
        "movement_neighbourhood": 8,
        "metric": "PC",
        "link_set": "complete",
        "max_cost": None,
        "graph_threshold": None,
        "save_paths": False,
        "within_patch_travel": False,
        "min_probability": 0.001,
        "nodata_value": -32768,
    }
    assert pixel.to_mapping() == expected
    assert ConnectivityRecipe.from_mapping(expected) == pixel
    block = replace(pixel, patches="block", block_size=np.int64(1))
    block_mapping = {**expected, "patches": "block", "block_size": 1}
    assert block.to_mapping() == block_mapping
    assert ConnectivityRecipe.from_mapping(json.loads(json.dumps(block.to_mapping()))) == block
    for size in (None, False, True, 0, -1, 1.0, 2.5, "2"):
        with pytest.raises(ValueError, match="block_size"):
            replace(block, block_size=size)
    for patches, maxsize in (("pixel", None), ("merged", None), ("maxsize", 10)):
        with pytest.raises(ValueError, match="block_size"):
            replace(block, patches=patches, maxsize=maxsize)
    with pytest.raises(ValueError, match="maxsize"):
        replace(block, maxsize=10)


def test_invalid_recipe_values_and_unsupported_fields_are_named():
    recipe = agreement_recipe(8, 0.5)
    bad_values = (
        ("patches", "unknown"),
        ("patches", "maxsize"),
        ("maxsize", 10),
        ("patch_neighbourhood", 6),
        ("movement_neighbourhood", True),
        ("kernel_distance", "{8}"),
        ("kernel_distance", float("inf")),
        ("kernel_distance", 0),
        ("kernel_probability", 0),
        ("kernel_probability", 1),
        ("metric", "other"),
        ("link_set", "other"),
        ("max_cost", "{300}"),
        ("graph_threshold", "{130}"),
        ("minarea", -1),
        ("save_paths", 1),
        ("within_patch_travel", "false"),
        ("min_probability", float("nan")),
        ("min_probability", 1),
        ("nodata_value", 1),
        ("nodata_value", 32768),
    )
    for name, value in bad_values:
        # A missing legacy maxsize is reported as the required option.
        field = "maxsize" if name == "patches" and value == "maxsize" else name
        with pytest.raises(ValueError, match=field):
            replace(recipe, **{name: value})
    with pytest.raises(TypeError, match="convert_distance"):
        ConnectivityRecipe.from_mapping({**recipe.to_mapping(), "convert_distance": True})
    for name, value in (
        ("patches", "merged"),
        ("minarea", 1),
        ("movement_neighbourhood", 4),
        ("link_set", "planar"),
        ("max_cost", 300),
        ("graph_threshold", 130),
    ):
        with pytest.raises(ValueError, match=name):
            ReferenceEvaluator(replace(recipe, **{name: value}))
    for name, value in (("movement_neighbourhood", 4), ("min_probability", 0.01), ("within_patch_travel", True)):
        with pytest.raises(ValueError, match=name):
            Graphab("unused.jar", recipe=replace(recipe, **{name: value}))
        with pytest.raises(ValueError, match=name):
            GraphabEvaluator(replace(recipe, **{name: value}))
    with pytest.raises(ValueError, match="min_probability"):
        ReferenceEvaluator(recipe, min_probability=0.1)
    with pytest.raises(ValueError, match="recipe and settings"):
        Graphab("unused.jar", recipe=recipe, settings=GraphabSettings())


def test_graphab_recipe_translation_keeps_existing_command_tokens():
    for recipe, settings in (
        (study_recipe(), GraphabSettings()),
        (agreement_recipe(8, 0.5), GraphabSettings(d=8, p=0.5, complete=True, max_cost=None, graph_threshold=None)),
        (replace(study_recipe(), patches="maxsize", maxsize=10), GraphabSettings(patches="maxsize", maxsize=10.0)),
        (
            replace(
                study_recipe(),
                patches="merged",
                minarea=0.5,
                patch_neighbourhood=4,
                save_paths=True,
                within_patch_travel=True,
            ),
            GraphabSettings(patches="merged", minarea=0.5, con8=False, save_paths=True),
        ),
        (replace(study_recipe(), save_paths=True), GraphabSettings(save_paths=True, nointra=True)),
    ):
        translated = graphab_settings(recipe)
        assert translated.to_recipe() == recipe
        for capacity_file in (None, "capa.csv"):
            arguments = translated.graphab_arguments(capacity_file)
            assert arguments == settings.graphab_arguments(capacity_file)
            assert all("{" not in value and "}" not in value for value in arguments)


def test_formula_results_keep_recipe_without_java(tmp_path):
    jar = tmp_path / "unused.jar"
    jar.touch()
    recipe = study_recipe(80)
    with Graphab(jar, "no-java", recipe=recipe) as graphab:
        for habitat in ([[False, False]], [[True, False]]):
            result = graphab.score(habitat, [[1, 1]])
            assert result.route == "formula"
            assert result.recipe == recipe.to_mapping()


def test_pixel_paths_and_internal_travel_keep_values_and_recipe_without_java():
    landscape = connectivity_landscape([[True, True, False, True]], [[1, 2, 4, 1]], 10)
    state = render(landscape, Units(landscape.shape), {}, Budget({}), Plan())
    problem = SimpleNamespace(landscape=landscape, interventions={})
    base_recipe = agreement_recipe(8, 0.5)
    for evaluator_type in (ReferenceEvaluator, FixedGraphEvaluator):
        baseline = evaluator_type(base_recipe)
        baseline.prepare(problem)
        expected = baseline.evaluate(state)
        baseline.close()
        for save_paths, within_patch_travel in ((False, False), (False, True), (True, False), (True, True)):
            recipe = replace(base_recipe, save_paths=save_paths, within_patch_travel=within_patch_travel)
            evaluator = evaluator_type(recipe)
            evaluator.prepare(problem)
            result = evaluator.evaluate(state)
            assert evaluator.recipe is recipe
            assert result.recipe == recipe.to_mapping()
            assert result.values["PC"] == expected.values["PC"]
            assert result.values["EC"] == expected.values["EC"]
            assert result.values["N"] == expected.values["N"]
            evaluator.close()


def test_nonpixel_paths_and_internal_travel_remain_refused_without_java():
    for patches, maxsize in (("merged", None), ("maxsize", 10)):
        for save_paths, within_patch_travel in ((False, False), (False, True), (True, False), (True, True)):
            recipe = replace(
                agreement_recipe(8, 0.5),
                patches=patches,
                maxsize=maxsize,
                save_paths=save_paths,
                within_patch_travel=within_patch_travel,
            )
            for evaluator_type in (ReferenceEvaluator, FixedGraphEvaluator):
                with pytest.raises(ValueError, match="patches"):
                    evaluator_type(recipe)
