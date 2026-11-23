"""Checks for the package source and its tests."""

import os
import subprocess
import sys
from pathlib import Path


def test_ruff_lint():
    result = subprocess.run(
        [sys.executable, "-B", "-m", "ruff", "check", "src", "tests", "--no-cache"],
        cwd=Path(__file__).resolve().parents[1],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert result.returncode == 0, result.stdout


def test_ruff_format():
    result = subprocess.run(
        [sys.executable, "-B", "-m", "ruff", "format", "--check", "src", "tests", "--no-cache"],
        cwd=Path(__file__).resolve().parents[1],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert result.returncode == 0, result.stdout


def test_pyright():
    result = subprocess.run(
        [sys.executable, "-B", "-m", "pyright", "--pythonpath", sys.executable, "src"],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "PYRIGHT_PYTHON_IGNORE_WARNINGS": "1", "npm_config_offline": "true"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert result.returncode == 0, result.stdout
