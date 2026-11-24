import json
from contextlib import closing
from copy import deepcopy

import numpy as np
import pytest
import rasterio
import shapefile
from ray import cloudpickle

from augurl.families.connectivity import training_recipe
from augurl.io import load_problem
from augurl.io.synthetic import write_synthetic_case
from augurl.problem import Problem
from augurl.rl.case_features import case_problem_factory, load_case_features, prepare_case
from augurl.rl.case_settings import CaseTrainingSettings
from augurl.rl.train import ProblemEnv, build_ppo_config


def test_first_gain_count_excludes_unavailable_polygons(tmp_path, monkeypatch):
    case = write_synthetic_case(tmp_path / "case", size=5, seed=17)
    settings = CaseTrainingSettings(
        case_folder=case, run_folder=tmp_path / "run", distance=10, budget=2, iterations=1, hours=1
    )
    available = Problem.available_actions
    monkeypatch.setattr(Problem, "available_actions", lambda problem, plan: available(problem, plan)[:2])
    prepare_case(settings)
    saved = json.loads((settings.run_folder / "first_gains.json").read_bytes())
    assert saved["unit_ids"] == [0, 1, 2, 3]
    assert saved["scores"] == 2
    assert saved["gains"][2:] == [0.0, 0.0]


@pytest.mark.parametrize("relative", ["river-holdout", "ghabx-case-study-datasets/river"])
def test_package_accepts_study_folder_names(tmp_path, relative):
    case = write_synthetic_case(tmp_path / relative, size=5, seed=17)
    with closing(load_problem(case, 2, training_recipe(), cache_dir=tmp_path / "cache")) as problem:
        assert problem.units.ids == (0, 1, 2, 3)
    settings = CaseTrainingSettings(
        case_folder=case, run_folder=tmp_path / "run", distance=10, budget=2, iterations=1, hours=1
    )
    factory, _ = prepare_case(settings)
    with closing(factory()) as problem:
        assert problem.units.ids == (0, 1, 2, 3)


@pytest.mark.parametrize("groups", [("first_gain",), ()])
def test_only_the_caller_scores_singletons_for_features(tmp_path, monkeypatch, groups):
    case = write_synthetic_case(tmp_path / "case", size=5, seed=17)
    settings = CaseTrainingSettings(
        case_folder=case,
        run_folder=tmp_path / "run",
        distance=10,
        probability=0.2,
        cutoff=0.01,
        budget=2,
        iterations=1,
        hours=1,
        feature_groups=groups,
    )
    calls = []
    score_plan = Problem.score

    def counted(problem, plan, **kwargs):
        score = score_plan(problem, plan, **kwargs)
        if len(plan.choices) == 1:
            (action,) = plan.choices
            empty = problem.initial_score.objective
            calls.append((action[1], (score.objective - empty) / empty))
        return score

    monkeypatch.setattr(Problem, "score", counted)
    factory, features = prepare_case(settings)
    assert sorted(unit for unit, _ in calls) == [0, 1, 2, 3]
    record = json.loads((settings.run_folder / "first_gains.json").read_text(encoding="utf-8"))
    assert record["unit_ids"] == [0, 1, 2, 3]
    assert record["scores"] == len(calls)
    assert record["gain_scale"] == "relative_to_empty"
    assert record["gains"] == [dict(calls)[unit] for unit in record["unit_ids"]]
    assert len(list((settings.run_folder / "footprints").glob("*.npz"))) == 1

    # Both the continued driver and its new workers receive the original values.
    resumed_factory, resumed_features = prepare_case(settings, reuse_gains=True)
    assert resumed_features.gains == tuple(record["gains"])
    assert resumed_features.unit_ids == tuple(record["unit_ids"])
    assert resumed_features.initial_objective == record["empty_objective"]
    assert len(calls) == 4

    config = build_ppo_config(factory, feature_function=features).env_config
    # The local environment receives a config copy; remote workers receive a
    # serialized configuration. Even a copy after first use must travel cleanly.
    for transfer in (deepcopy, lambda values: cloudpickle.loads(cloudpickle.dumps(values))):
        config = transfer(config)
        with closing(ProblemEnv(config)) as env:
            observation, _ = env.reset(seed=42)
            if groups:
                np.testing.assert_array_equal(observation["units"][:, -1], record["gains"])
            else:
                assert observation["units"].shape == (4, 2)
            env.reset(seed=42)
    resumed_config = build_ppo_config(resumed_factory, feature_function=resumed_features).env_config
    with closing(ProblemEnv(resumed_config)) as env:
        env.reset(seed=42)
    assert len(calls) == 4


@pytest.mark.parametrize("changed", ["geometry", "attributes", "resistance", "grid"])
def test_continuation_refuses_replaced_case_inputs(tmp_path, changed):
    case = write_synthetic_case(tmp_path / "case", size=5, seed=17)
    settings = CaseTrainingSettings(
        case_folder=case, run_folder=tmp_path / "run", budget=2, distance=10, iterations=2, hours=1
    )
    factory, _ = prepare_case(settings)
    saved = (settings.run_folder / "first_gains.json").read_bytes()
    if changed == "grid":
        for layer in ("habitat", "resistance"):
            with rasterio.open(case / f"case_{layer}.tif", "r+") as raster:
                raster.transform = rasterio.Affine(1, 0, 0.1, 0, -1, 5)
    elif changed == "resistance":
        with rasterio.open(case / "case_resistance.tif", "r+") as raster:
            values = raster.read(1)
            values[values > 1] += 1
            raster.write(values, 1)
    else:
        path = case / "case_candidates.shp"
        with shapefile.Reader(str(path)) as reader:
            shapes = reader.shapes()
            ids = [record["id"] for record in reader.records()]
        if changed == "geometry":
            shapes = shapes[1:] + shapes[:1]
        with shapefile.Writer(str(path), shapeType=shapefile.POLYGON) as writer:
            writer.field("id", "N", decimal=0)
            if changed == "attributes":
                writer.field("value", "N", decimal=0)
            for polygon, unit_id in zip(shapes, ids, strict=False):
                writer.shape(polygon)
                writer.record(*([unit_id, 5] if changed == "attributes" else [unit_id]))

    with pytest.raises(ValueError, match="case_folder inputs differ"):
        prepare_case(settings, reuse_gains=True)
    # A worker loading after the driver's validation sees the same guard.
    with pytest.raises(ValueError, match="case_folder inputs differ"):
        factory()
    assert (settings.run_folder / "first_gains.json").read_bytes() == saved


def test_old_first_gains_can_be_used_for_judging(tmp_path):
    case = write_synthetic_case(tmp_path / "case", size=5, seed=17)
    settings = CaseTrainingSettings(
        case_folder=case, run_folder=tmp_path / "run", budget=2, distance=10, iterations=2, hours=1
    )
    prepare_case(settings)
    path = settings.run_folder / "first_gains.json"
    saved = json.loads(path.read_bytes())
    del saved["case_sha256"]
    path.write_text(json.dumps(saved), encoding="utf-8")
    features = load_case_features(settings.run_folder, settings.feature_groups)
    with closing(case_problem_factory(settings, settings.run_folder, features.identity)()) as problem:
        rows, _ = features(problem, problem.initial_score)
        np.testing.assert_array_equal(rows[:, -1], saved["gains"])
    with pytest.raises(ValueError, match="lacks the case identity"):
        prepare_case(settings, reuse_gains=True)
