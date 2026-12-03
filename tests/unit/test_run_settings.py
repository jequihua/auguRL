"""Validation and persistence of settings shared by training runs."""

import json
from pathlib import Path

import pytest

from augurl.io import RunSettings


@pytest.mark.parametrize("relative", ["run", Path("run")], ids=["string", "path"])
def test_run_folder_resolves_relative_to_working_directory(tmp_path, monkeypatch, relative):
    monkeypatch.chdir(tmp_path)
    settings = RunSettings(run_folder=relative, iterations=1, hours=1)
    assert settings.run_folder == tmp_path / "run"


@pytest.mark.parametrize(
    "overrides",
    [
        {"run_folder": ""},
        {"run_folder": " "},
        {"iterations": 0},
        {"hours": 0},
        {"hours": float("inf")},
        {"seed": 2**32},
        {"best_policy_every": 0},
        {"minibatch_size": 9, "train_batch_size": 8},
        {"unknown": 1},
    ],
)
def test_run_settings_refuse_invalid_values(tmp_path, overrides):
    values = {"run_folder": tmp_path / "run", "iterations": 1, "hours": 1}
    with pytest.raises(ValueError):
        RunSettings.model_validate(values | overrides)


def test_run_settings_round_trip_through_json(tmp_path):
    settings = RunSettings(run_folder=tmp_path / "run", iterations=2, hours=1, seed=0, best_policy_every=1)
    assert RunSettings.model_validate(json.loads(settings.model_dump_json())) == settings
