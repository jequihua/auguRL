import os
import shutil
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path

import pytest

import augurl
from augurl.__main__ import main
from augurl.rl import case_judging, case_training


def _isolated_cli(tmp_path, *args):
    # Keep just the installed package importable, even when it lives alongside
    # optional dependencies in site-packages and the tests were copied elsewhere.
    shutil.copytree(Path(augurl.__file__).parent, tmp_path / "augurl", ignore=shutil.ignore_patterns("__pycache__"))
    info = tmp_path / f"augurl-{augurl.__version__}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(distribution("augurl").read_text("METADATA"), encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-S", "-m", "augurl", *args],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": ""},
        capture_output=True,
        text=True,
        timeout=10,
    )


@pytest.mark.parametrize("command", [[], ["train"], ["judge"], ["agree"], ["check"]])
def test_cli_help_without_optional_dependencies(command, tmp_path):
    result = _isolated_cli(tmp_path, *command, "--help")
    assert result.returncode == 0, result.stderr
    assert "usage: python -m augurl" in result.stdout


def test_cli_version_without_optional_dependencies(tmp_path):
    result = _isolated_cli(tmp_path, "--version")
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"augurl {augurl.__version__}\n"


@pytest.mark.parametrize("extra, resume", [([], False), (["--continue"], True)])
def test_train_cli_judges_effective_run_and_preserves_submitted_yaml(tmp_path, monkeypatch, extra, resume):
    config = tmp_path / "settings.yaml"
    content = b"case_folder: case\nbudget: 2\ndistance: 5\nhours: 1\niterations: 1\n"
    config.write_bytes(content)
    folder = tmp_path / "chosen"
    operations = []

    def train(settings, submitted, *, continue_run):
        operations.append(("train", settings.case_folder, settings.run_folder, submitted, continue_run))
        return {"iterations": 1}

    def judge(run_folder, checkpoint, **options):
        operations.append(("judge", run_folder, checkpoint, options["draws"], options["random_plans"]))

    monkeypatch.setattr(case_training, "_train_case", train)
    monkeypatch.setattr(case_judging, "judge_case", judge)
    assert main(["train", str(config), "--run-folder", str(folder), "--random-plans", "0", *extra]) == 0
    assert operations == [("train", tmp_path / "case", folder, content, resume), ("judge", folder, None, 10, 0)]


def test_judge_cli_reports_failure_on_one_line(tmp_path, monkeypatch, capsys):
    def judge(folder, checkpoint, **options):
        assert folder == tmp_path
        assert checkpoint == "checkpoints/iteration_0001"
        raise ValueError("invalid checkpoint\nmissing policy")

    monkeypatch.setattr(case_judging, "judge_case", judge)
    assert main(["judge", str(tmp_path), "--checkpoint", "checkpoints/iteration_0001"]) == 1
    assert capsys.readouterr().err.splitlines() == ["augurl: invalid checkpoint missing policy"]


@pytest.mark.parametrize("name_missing_tools", [False, True])
def test_agree_refuses_graphab_training_scorer(tmp_path, capsys, name_missing_tools):
    config = tmp_path / "settings.yaml"
    config.write_text(
        "case_folder: case\nrun_folder: run\nbudget: 2\ndistance: 5\nhours: 1\niterations: 1\nproducer: graphab\n"
    )
    output = tmp_path / "result.json"
    args = ["agree", str(config), "--output", str(output)]
    if name_missing_tools:
        args.extend(["--graphab-jar", str(tmp_path / "missing.jar"), "--java", str(tmp_path / "missing-java")])
    assert main(args) == 1
    assert (
        capsys.readouterr().err
        == "augurl: producer graphab would compare Graphab with itself: choose another training scorer\n"
    )
    assert not output.exists()


@pytest.mark.parametrize(
    "have_jar, have_java, message",
    [
        (True, False, "Java missing"),
        (False, True, "Graphab JAR missing"),
        (False, False, "Graphab JAR missing, Java missing"),
    ],
)
def test_agree_reports_missing_tools_before_loading_case(tmp_path, capsys, have_jar, have_java, message):
    config = tmp_path / "settings.yaml"
    config.write_text("case_folder: case\nrun_folder: run\nbudget: 2\ndistance: 5\nhours: 1\niterations: 1\n")
    jar = tmp_path / "comparison.jar"
    if have_jar:
        jar.touch()
    java = sys.executable if have_java else str(tmp_path / "missing-java")
    output = tmp_path / "result.json"
    assert main(["agree", str(config), "--output", str(output), "--graphab-jar", str(jar), "--java", java]) == 1
    assert capsys.readouterr().err.splitlines() == [f"augurl: {message}"]
    assert not output.exists()


def test_agree_default_plan_count(tmp_path, capsys, monkeypatch):
    from augurl.rl import case_agreement

    def agree(settings, output, *, plans, graphab_jar, java):
        assert (settings, output, plans, graphab_jar, java) == (
            tmp_path / "case.yaml",
            tmp_path / "out.json",
            30,
            None,
            None,
        )
        return {"spearman": 1, "same_best_plan": True, "one_exchange": 12 / (30 * 899)}

    monkeypatch.setattr(case_agreement, "agree_case", agree)
    assert main(["agree", str(tmp_path / "case.yaml"), "--output", str(tmp_path / "out.json")]) == 0
    assert "spearman" in capsys.readouterr().out


def test_agree_refuses_short_sample_and_preserves_existing_file(tmp_path, capsys):
    output = tmp_path / "result.json"
    args = ["agree", str(tmp_path / "settings.yaml"), "--output", str(output)]
    assert main([*args, "--plans", "2"]) == 1
    assert "at least 3" in capsys.readouterr().err
    assert not output.exists()
    output.write_bytes(b"original result")
    assert main(args) == 1
    assert "already exists" in capsys.readouterr().err
    assert output.read_bytes() == b"original result"
