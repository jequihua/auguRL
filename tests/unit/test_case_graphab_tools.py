"""Graphab tool options for case settings, training and judging."""

import sys
from unittest.mock import Mock

import pytest
import yaml

from augurl.__main__ import main
from augurl.rl import case_features, case_judging, case_training
from augurl.rl.case_settings import CaseTrainingSettings


def _write_settings(tmp_path, **options):
    path = tmp_path / "config" / "settings.yaml"
    path.parent.mkdir()
    values = dict(case_folder="case", run_folder="run", budget=2, distance=6, iterations=1, hours=1, **options)
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    return path


@pytest.mark.parametrize("java", ["other-java", "bin/other-java"])
def test_yaml_tool_options_resolve_from_working_directory(tmp_path, monkeypatch, java):
    config = _write_settings(tmp_path, graphab_jar="saved.jar", java="saved-java")
    monkeypatch.chdir(tmp_path)
    settings = CaseTrainingSettings.from_yaml(config, graphab_jar="other.jar", java=java)
    assert settings.graphab_jar == tmp_path / "other.jar"
    assert settings.java == ("other-java" if java == "other-java" else str(tmp_path / "bin" / "other-java"))


@pytest.mark.parametrize(
    "file_settings, flags, expected_jar, expected_java",
    [
        pytest.param(
            {"graphab_jar": "saved.jar", "java": "saved-java"},
            ["--graphab-jar", "other.jar", "--java", "other-java"],
            "other.jar",
            "other-java",
            id="options",
        ),
        pytest.param({"graphab_jar": "saved.jar"}, ["--continue"], "config/saved.jar", None, id="continue-with-jar"),
        pytest.param({}, ["--continue"], None, None, id="continue-without-jar"),
    ],
)
def test_train_passes_launch_tools_to_final_judgment(
    tmp_path, monkeypatch, file_settings, flags, expected_jar, expected_java
):
    config = _write_settings(tmp_path, **file_settings)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AUGURL_GRAPHAB_JAR", raising=False)
    train = Mock(return_value={"iterations": 1})
    judge = Mock()
    monkeypatch.setattr(case_training, "_train_case", train)
    monkeypatch.setattr(case_judging, "judge_case", judge)
    assert main(["train", str(config), *flags]) == 0
    train.assert_called_once()
    judge.assert_called_once()
    settings = train.call_args.args[0]
    options = judge.call_args.kwargs
    jar = tmp_path / expected_jar if expected_jar is not None else None
    assert settings.graphab_jar == jar
    assert options["graphab_jar"] == jar
    if expected_java is not None:
        assert settings.java == expected_java
        assert options["java"] == expected_java


@pytest.mark.parametrize("required, flags", [(False, ["--require-graphab"]), (True, [])])
def test_train_refuses_missing_required_comparison_jar(tmp_path, monkeypatch, capsys, required, flags):
    config = _write_settings(tmp_path, require_graphab=required, java=sys.executable)
    train = Mock()
    monkeypatch.setattr(case_training, "_train_case", train)
    assert main(["train", str(config), "--graphab-jar", str(tmp_path / "missing.jar"), *flags]) == 1
    assert (
        capsys.readouterr().err == "augurl: Graphab is required: supply its JAR and Java executable before training\n"
    )
    train.assert_not_called()


def test_train_from_yaml_skips_required_comparison_check_by_default(tmp_path, monkeypatch):
    config = _write_settings(tmp_path, require_graphab=True, java=sys.executable)
    train = Mock(return_value={})
    monkeypatch.setattr(case_training, "_train_case", train)
    case_training.train_from_yaml(config, graphab_jar=tmp_path / "missing.jar")
    train.assert_called_once()


@pytest.mark.parametrize(
    "jar_name, java, missing",
    [
        (None, "named-java", "Graphab JAR missing"),
        ("absent.jar", "named-java", "Graphab JAR not found: {jar}"),
        ("existing.jar", None, "Java missing"),
        (None, None, "Graphab JAR missing, Java missing"),
    ],
)
def test_graphab_training_scorer_names_missing_tools_before_construction(
    tmp_path, monkeypatch, jar_name, java, missing
):
    monkeypatch.delenv("AUGURL_GRAPHAB_JAR", raising=False)
    monkeypatch.delenv("AUGURL_JAVA", raising=False)
    monkeypatch.setattr("augurl.families.connectivity.graphab.shutil.which", lambda command: None)
    (tmp_path / "existing.jar").touch()
    jar = tmp_path / jar_name if jar_name is not None else None
    config = _write_settings(tmp_path, producer="graphab", graphab_jar=str(jar) if jar else None, java=java)
    settings = CaseTrainingSettings.from_yaml(config)
    build = Mock()
    monkeypatch.setattr(case_features, "build_case_producer", build)
    with pytest.raises(ValueError) as error:
        case_features._load_training_problem(settings)
    assert str(error.value) == "the Graphab training scorer needs its tools: " + missing.format(jar=jar)
    build.assert_not_called()
