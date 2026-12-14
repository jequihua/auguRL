import json
from dataclasses import replace

import pytest
import yaml

from augurl.families.connectivity import study_recipe, training_recipe
from augurl.io import TrainingSettings
from augurl.rl.case_settings import CaseTrainingSettings, build_case_producer, case_study_recipe
from augurl.rl.case_training import train_case


@pytest.fixture
def required(tmp_path):
    return dict(
        case_folder=tmp_path / "case", run_folder=tmp_path / "run", budget=2, distance=4.0, iterations=3, hours=0.5
    )


def test_case_training_defaults(required):
    settings = CaseTrainingSettings(**required)
    ppo = TrainingSettings().model_dump()
    ppo.update(reward_scale="initial_objective", sample_timeout_s="auto")
    assert settings.model_dump(include=set(ppo)) == ppo
    assert settings.start_timeout_s == "auto"
    assert settings.seed == 42
    assert settings.best_policy_every is None
    assert CaseTrainingSettings(**required, best_policy_every=None).best_policy_every is None
    assert settings.probability == 0.01
    assert settings.cutoff == 0.001
    assert settings.patches == "pixel"
    assert settings.block_size is None
    assert settings.min_patch_area is None
    assert "neighborhood_metric" not in TrainingSettings.model_fields
    assert settings.neighborhood_metric == "starting_cost"
    assert settings.feature_groups == ("geometry", "surroundings", "plan_surroundings", "first_gain")


@pytest.mark.parametrize("producer", ["reference", "graphab"])
@pytest.mark.parametrize(
    "patches, size, options, expected_links",
    [
        ("pixel", None, {}, {}),
        ("block", 1, {}, {}),
        ("block", 3, {}, {}),
        (
            "block",
            3,
            dict(graphab_link_set="complete", graphab_max_cost="none", graphab_threshold="none"),
            dict(link_set="complete", max_cost=None, graph_threshold=None),
        ),
        ("pixel", None, dict(graphab_max_cost=12, graphab_threshold=2.5), dict(max_cost=12.0, graph_threshold=2.5)),
    ],
)
def test_patch_settings_reach_builtin_recipes(required, producer, patches, size, options, expected_links):
    settings = CaseTrainingSettings(**required, producer=producer, patches=patches, block_size=size, **options)
    study = replace(
        study_recipe(settings.distance, settings.probability), patches=patches, block_size=size, **expected_links
    )
    training = training_recipe(settings.distance, settings.probability, min_probability=settings.cutoff)
    reference = replace(training, patches=patches, block_size=size)
    assert case_study_recipe(settings).to_mapping() == study.to_mapping()
    scorer = build_case_producer(settings)
    try:
        assert scorer.recipe.patches == patches
        assert scorer.recipe.block_size == size
        expected = study if producer == "graphab" else reference
        assert scorer.recipe.to_mapping() == expected.to_mapping()
    finally:
        scorer.close()


@pytest.mark.parametrize(
    "options, field",
    [
        (dict(patches="merged"), "patches"),
        (dict(patches="block"), "block_size"),
        (dict(patches="block", block_size=None), "block_size"),
        (dict(block_size=3), "block_size"),
        (dict(patches="block", block_size=0), "block_size"),
        (dict(patches="block", block_size=True), "block_size"),
        (dict(patches="block", block_size=1.5), "block_size"),
    ],
)
def test_invalid_patch_settings(required, options, field):
    with pytest.raises(ValueError, match=field):
        CaseTrainingSettings(**required, **options)


@pytest.mark.parametrize("minimum", [None, 0.02])
def test_block_minimum_area_reaches_training_and_judging_recipes(required, minimum):
    for name in ("reference", "graphab"):
        settings = CaseTrainingSettings(
            **required, producer=name, patches="block", block_size=3, min_patch_area=minimum
        )
        assert case_study_recipe(settings).minarea == minimum
        scorer = build_case_producer(settings)
        try:
            assert scorer.recipe.minarea == minimum
        finally:
            scorer.close()


@pytest.mark.parametrize("value", [0, -0.1, float("nan"), float("inf"), True, "0.02"])
def test_block_minimum_area_must_be_positive_and_finite(required, value):
    with pytest.raises(ValueError, match="min_patch_area"):
        CaseTrainingSettings(**required, patches="block", block_size=3, min_patch_area=value)


def test_settings_file_accepts_whole_number_discount(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text("case_folder: case\nrun_folder: run\nbudget: 2\ndistance: 4\niterations: 1\nhours: 1\ngamma: 1\n")
    assert CaseTrainingSettings.from_yaml(path).gamma == 1.0


@pytest.mark.parametrize("minibatch", [None, 120])
def test_settings_file_selects_impala(tmp_path, minibatch):
    path = tmp_path / "settings.yaml"
    values = dict(case_folder="case", run_folder="run", budget=2, distance=4, iterations=1, hours=1, algorithm="impala")
    if minibatch is not None:
        values["minibatch_size"] = minibatch
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    if minibatch is None:
        assert CaseTrainingSettings.from_yaml(path).algorithm == "impala"
    else:
        with pytest.raises(ValueError, match="with algorithm impala, minibatch_size must be a multiple of 50"):
            CaseTrainingSettings.from_yaml(path)


@pytest.fixture
def settings_file(tmp_path):
    path = tmp_path / "settings.yaml"

    def write(field):
        path.write_text(
            "case_folder: case\nrun_folder: run\nbudget: 2\ndistance: 4\niterations: 1\nhours: 1\n" + field + "\n",
            encoding="utf-8",
        )
        return path

    return write


@pytest.mark.parametrize("algorithm", ["ppo", "impala"])
@pytest.mark.parametrize("metric", [None, "starting_cost", "grid"])
def test_case_neighborhood_metric_in_yaml_and_json(settings_file, algorithm, metric):
    fields = f"algorithm: {algorithm}"
    if metric is not None:
        fields += f"\nneighborhood_metric: {metric}"
    settings = CaseTrainingSettings.from_yaml(settings_file(fields))
    expected = metric or "starting_cost"
    assert settings.algorithm == algorithm
    assert settings.neighborhood_metric == expected
    assert json.loads(settings.model_dump_json())["neighborhood_metric"] == expected


@pytest.mark.parametrize("value", ["auto", "Grid", "null", "true", "1"])
def test_settings_file_refuses_invalid_neighborhood_metric(settings_file, value):
    with pytest.raises(ValueError, match="neighborhood_metric"):
        CaseTrainingSettings.from_yaml(settings_file(f"neighborhood_metric: {value}"))


@pytest.mark.parametrize("value, expected", [("1e-3", 0.001), ("5E-4", 0.0005), ("1.0e-3", 0.001), ("0.001", 0.001)])
def test_settings_file_reads_numeric_learning_rate(settings_file, value, expected):
    assert CaseTrainingSettings.from_yaml(settings_file(f"lr: {value}")).lr == expected


@pytest.mark.parametrize("value", ["'1e-3'", "1e", "1e-3x"])
def test_settings_file_refuses_text_learning_rate(settings_file, value):
    with pytest.raises(ValueError, match="lr"):
        CaseTrainingSettings.from_yaml(settings_file(f"lr: {value}"))


def test_settings_file_requires_finite_algorithm_options(settings_file):
    with pytest.raises(ValueError, match="algorithm_options"):
        CaseTrainingSettings.from_yaml(settings_file("algorithm_options: {clip_param: .nan}"))


@pytest.mark.parametrize("value", ["0.2", "2e-1", "2E-1", "+2e-1"])
def test_settings_file_reads_numeric_algorithm_options(settings_file, value):
    path = settings_file(f"algorithm_options: {{clip_param: {value}}}")
    assert CaseTrainingSettings.from_yaml(path).algorithm_options == {"clip_param": 0.2}


def test_yaml_anchors_relative_paths_and_preserves_absolute_paths(required, tmp_path):
    path = tmp_path / "configuration" / "settings.yaml"
    path.parent.mkdir()
    values = dict(
        required,
        case_folder="case",
        run_folder=str(required["run_folder"]),
        feature_groups=["plan", "geometry"],
        cutoff=0,
        log_level="WARN",
        graphab_jar="tools/graphab.jar",
        java="./tools/java",
    )
    content = yaml.safe_dump(values).encode()
    path.write_bytes(content)
    settings = CaseTrainingSettings.from_yaml(path)
    assert settings.case_folder == path.parent / "case"
    assert settings.run_folder == required["run_folder"]
    assert settings.feature_groups == ("plan", "geometry")
    assert settings.cutoff == 0
    assert settings.log_level == "WARN"
    assert settings.graphab_jar == path.parent / "tools" / "graphab.jar"
    assert settings.java == str(path.parent / "tools" / "java")
    path.unlink()
    assert CaseTrainingSettings.from_yaml(path, content=content) == settings


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("unknown", 1),
        ("case_folder", ""),
        ("run_folder", 0),
        ("budget", 0),
        ("budget", True),
        ("distance", float("inf")),
        ("probability", 0),
        ("probability", 1),
        ("cutoff", -0.1),
        ("cutoff", 1),
        ("min_patch_area", 0.01),
        ("graphab_link_set", "other"),
        ("graphab_max_cost", "distance"),
        ("graphab_threshold", "other"),
        ("iterations", 0),
        ("best_policy_every", 0),
        ("best_policy_every", 1.5),
        ("best_policy_every", True),
        ("hours", 0),
        ("hours", float("nan")),
        ("seed", -1),
        ("seed", 2**32),
        ("feature_groups", ["typo"]),
        ("feature_groups", "geometry"),
        ("num_env_runners", 4097),
        ("reward_scale", "raw"),
        ("sample_timeout_s", False),
        ("sample_timeout_s", 0.999),
        ("sample_timeout_s", 604800.001),
        ("max_drop_fraction", 0.051),
        ("minibatch_size", 4001),
    ],
)
def test_invalid_setting_is_named(required, field, value):
    with pytest.raises(ValueError, match=field):
        CaseTrainingSettings(**dict(required, **{field: value}))


@pytest.mark.parametrize("field", ["graphab_max_cost", "graphab_threshold"])
@pytest.mark.parametrize("value", [True, False, None, 0, -1, float("nan"), float("inf"), "2.5"])
def test_graphab_link_limits_refuse_invalid_values(required, field, value):
    with pytest.raises(ValueError, match=field):
        CaseTrainingSettings(**required, **{field: value})


def test_fresh_run_rejects_worker_seed_overflow_before_creating_folder(required, monkeypatch):
    monkeypatch.setattr("augurl.io.config.available_processors", lambda: 2)
    settings = CaseTrainingSettings(**required, seed=2**32 - 1, num_env_runners=1)
    with pytest.raises(ValueError, match="seed.*num_env_runners"):
        train_case(settings)
    assert not settings.run_folder.exists()
