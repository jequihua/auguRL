"""Run the examples shown in the manual and check their saved output."""

import ast
import importlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from augurl.rl.case_settings import CaseTrainingSettings

PACKAGE = Path(__file__).resolve().parents[2]
EXAMPLES = PACKAGE / "examples"
MANUAL = PACKAGE / "docs" / "manual"
SCRIPTS = sorted(EXAMPLES.glob("*.py"))
PAGES = sorted(MANUAL.rglob("*.md"))
INCLUDE = re.compile(r'^[ \t]*--8<--[ \t]+"examples/([^":\n]+)(?::[^"\n]+)?"[ \t]*$', re.MULTILINE)


def _includes(page):
    return {EXAMPLES / name for name in INCLUDE.findall(page.read_text(encoding="utf-8"))}


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.name)
def test_example_output(script, tmp_path_factory):
    expected = script.with_suffix(".out")
    assert expected.is_file(), expected.name
    # Ray adds a session name and an object-store ID under the temporary folder.
    work = tmp_path_factory.mktemp("ex")
    result = subprocess.run(
        [sys.executable, "-B", str(script)],
        cwd=work,
        env={**os.environ, **dict.fromkeys(("TMPDIR", "TEMP", "TMP"), str(work))},
        capture_output=True,
        timeout=240 if script.name in {"train_tiles.py", "train_designation.py"} else 60,
    )
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    assert result.stdout.decode("ascii").splitlines() == expected.read_text(encoding="utf-8").splitlines()


@pytest.mark.parametrize("script", sorted((EXAMPLES / "not_run").rglob("*.py")), ids=lambda path: path.name)
def test_example_compiles_and_imports(script):
    source = script.read_text(encoding="utf-8")
    compile(source, str(script), "exec")
    for statement in ast.parse(source).body:
        if not isinstance(statement, ast.ImportFrom) or statement.level or not statement.module:
            continue
        if statement.module.split(".", 1)[0] == "augurl":
            module = importlib.import_module(statement.module)
            for name in statement.names:
                assert hasattr(module, name.name), (statement.module, name.name)


def test_every_example_file_is_used():
    files = set()
    for folder, directories, names in os.walk(EXAMPLES):
        directories[:] = [name for name in directories if name != "__pycache__"]
        files.update(Path(folder) / name for name in names)
    files.discard(EXAMPLES / "README.md")

    used = set().union(*(_includes(page) for page in PAGES))
    for script in files & used:
        if script.suffix != ".py":
            continue
        for node in ast.walk(ast.parse(script.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                used.update(script.parent / f"{name.name}.py" for name in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                used.add(script.parent / f"{node.module}.py")

    used.update(script.with_suffix(".out") for script in files & used if script.suffix == ".py")
    assert not (unused := files - used), sorted(path.relative_to(EXAMPLES).as_posix() for path in unused)


@pytest.mark.parametrize("page", PAGES, ids=lambda path: path.relative_to(MANUAL).as_posix())
def test_page_includes_example_output(page):
    included = _includes(page)
    for script in included.intersection(SCRIPTS):
        assert script.with_suffix(".out") in included, script.name


@pytest.mark.parametrize("options", [("check",), ("format", "--check")], ids=["lint", "format"])
def test_examples_ruff(options):
    result = subprocess.run(
        [sys.executable, "-m", "ruff", *options, "examples", "--no-cache"],
        cwd=PACKAGE,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_home_example_length():
    lines = (EXAMPLES / "home.py").read_text(encoding="utf-8").splitlines()
    assert sum(bool(line.strip()) for line in lines) <= 20


@pytest.mark.parametrize("settings", sorted((EXAMPLES / "settings").glob("*.yaml")), ids=lambda path: path.name)
def test_settings_example(settings, tmp_path):
    copied = shutil.copyfile(settings, tmp_path / settings.name)
    CaseTrainingSettings.from_yaml(copied)
