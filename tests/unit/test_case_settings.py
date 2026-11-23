import pytest
import yaml

from augurl.io import PPOSettings
from augurl.rl.case_settings import CaseTrainingSettings
from augurl.rl.case_training import train_case


@pytest.fixture
def required(tmp_path):
    return dict(
        case_folder=tmp_path / "case", run_folder=tmp_path / "run", budget=2, distance=4.0, iterations=3, hours=0.5
    )


def test_case_training_defaults(required):
    settings = CaseTrainingSettings(**required)
    ppo = PPOSettings().model_dump()
    ppo.update(reward_scale="initial_objective", sample_timeout_s=1800.0)
    assert settings.model_dump(include=set(ppo)) == ppo
    assert settings.seed == 42
    assert settings.probability == 0.01
    assert settings.cutoff == 0.001
    assert settings.feature_groups == ("geometry", "surroundings", "plan_surroundings", "first_gain")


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
        ("iterations", 0),
        ("hours", 0),
        ("hours", float("nan")),
        ("seed", -1),
        ("seed", 2**32),
        ("feature_groups", ["typo"]),
        ("feature_groups", "geometry"),
        ("num_env_runners", 17),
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


def test_fresh_run_rejects_worker_seed_overflow_before_creating_folder(required):
    settings = CaseTrainingSettings(**required, seed=2**32 - 1, num_env_runners=1)
    with pytest.raises(ValueError, match="seed.*num_env_runners"):
        train_case(settings)
    assert not settings.run_folder.exists()
