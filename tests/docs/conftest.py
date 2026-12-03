"""Run the first training lesson once for the tests that read its outputs."""

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from manual_markdown import page_blocks

PACKAGE = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def first_training(tmp_path_factory):
    work = tmp_path_factory.mktemp("first-training")
    page = PACKAGE / "docs/manual/get-started/first-training.md"
    _, blocks = page_blocks(page.read_text(encoding="utf-8"))
    commands = [
        shlex.split(line)
        for language, body in blocks
        if language == "bash"
        for line in body.splitlines()
        if line.startswith("python ")
    ]
    settings_path = work / "settings.yaml"
    shutil.copyfile(PACKAGE / "examples/settings/first_training.yaml", settings_path)
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    # Keep both launches local and small, with all paths inside the temporary folder.
    assert settings == {
        "case_folder": "my_case",
        "run_folder": "runs/first",
        "budget": 2,
        "distance": 6,
        "iterations": 1,
        "hours": 0.2,
        "num_env_runners": 0,
        "train_batch_size": 32,
        "minibatch_size": 16,
        "num_epochs": 1,
        "hidden": 8,
    }

    # Check the commands before running code taken from the lesson.
    assert commands == [
        [
            "python",
            "-c",
            "from augurl.io.synthetic import write_synthetic_case; write_synthetic_case('my_case', size=12, seed=1)",
        ],
        ["python", "-m", "augurl", "train", "settings.yaml"],
        ["python", "-m", "augurl", "train", "settings.yaml", "--continue"],
        ["python", "-m", "augurl", "judge", settings["run_folder"]],
    ]
    env = dict(
        os.environ, RAY_USAGE_STATS_ENABLED="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    env.pop("AUGURL_GRAPHAB_JAR", None)
    env.pop("AUGURL_JAVA", None)
    results = []
    for args in commands:
        if "--continue" in args:
            settings["iterations"] = 2
            settings_path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
        result = subprocess.run(
            [sys.executable, *args[1:]],
            cwd=work,
            env=env,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=120,
        )
        results.append(result)
        if result.returncode:
            break
    return work / settings["run_folder"], results
