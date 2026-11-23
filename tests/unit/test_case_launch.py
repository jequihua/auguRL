"""Ray startup and the settings archive of a case training launch."""

import os
import subprocess
import sys
from copy import deepcopy
from stat import S_IMODE
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from ray.exceptions import GetTimeoutError

from augurl.rl import case_metrics
from augurl.rl.case_resume import start_launch
from augurl.rl.case_settings import CaseTrainingSettings


@pytest.mark.parametrize(("value", "expected"), [(None, "0"), ("1", "1")])
def test_uv_runtime_setting_at_first_ray_import(tmp_path, monkeypatch, value, expected):
    key = "RAY_ENABLE_UV_RUN_RUNTIME_ENV"
    if value is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, value)
    # Stand in for Ray at the point where it would read its constants.
    (tmp_path / "ray.py").write_text(f"import os\nprint(os.environ.get({key!r}))\nraise SystemExit\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-c", "import augurl.rl.case_metrics"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert result.stdout.strip() == expected


def test_unresponsive_episode_counter_reports_startup_failure():
    algorithm = SimpleNamespace(config=SimpleNamespace(env_config={}))
    with (
        patch.object(case_metrics.ray, "remote"),
        patch.object(case_metrics.ray, "get", side_effect=GetTimeoutError()),
        pytest.raises(RuntimeError) as error,
    ):
        case_metrics.CaseTrainingCallbacks().on_algorithm_init(algorithm=algorithm)
    assert str(error.value) == (
        "Ray's helper processes did not start within 300 seconds. "
        "Starting training through uv run is a known cause. The Ray log folder is kept."
    )


@pytest.fixture
def settings(tmp_path):
    return CaseTrainingSettings(
        case_folder=tmp_path / "case", run_folder=tmp_path, budget=2, distance=6, iterations=1, hours=1
    )


@pytest.mark.parametrize("first_yaml", [b"# first launch", None], ids=["yaml", "python"])
def test_continuation_settings_have_normal_file_permissions(settings, tmp_path, first_yaml):
    summary = {"launches": []}
    mask = os.umask(0o027)
    try:
        reference = tmp_path / "reference"
        reference.touch()
        start_launch(settings, summary, first_yaml)
        assert (tmp_path / "submitted.yaml").exists() == (first_yaml is not None)
        launch = start_launch(settings, summary, b"# continuation")
    finally:
        os.umask(mask)
    archive = tmp_path / launch["submitted_yaml"]
    assert archive.match("submitted-2-*.yaml")
    assert S_IMODE(archive.stat().st_mode) == S_IMODE(reference.stat().st_mode)


def test_retry_preserves_unpublished_settings_copy(settings, tmp_path):
    summary = {"launches": []}
    start_launch(settings, summary, None)
    # Both attempts start with the last committed summary.
    abandoned = start_launch(settings, deepcopy(summary), b"# abandoned attempt")
    retry = start_launch(settings, summary, b"# retry")
    assert (tmp_path / abandoned["submitted_yaml"]).read_bytes() == b"# abandoned attempt"
    assert (tmp_path / retry["submitted_yaml"]).read_bytes() == b"# retry"
