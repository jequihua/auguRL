import os
from decimal import Decimal
from fractions import Fraction
from inspect import signature
from unittest.mock import Mock

import pytest

from augurl.io import PPOSettings
from augurl.io.config import available_processors, resolve_env_runners
from augurl.rl.train import build_ppo_config


def test_ppo_settings_defaults_match_builder():
    parameters = signature(build_ppo_config).parameters
    for name, default in PPOSettings().model_dump().items():
        assert default == parameters[name].default, name


@pytest.mark.parametrize("value", [1.0, 0.5, 1e-9])
def test_ppo_settings_accept_discount(value):
    assert PPOSettings(gamma=value).gamma == value


@pytest.mark.parametrize("value", [0, 1.5, -1, True, float("nan"), "later"])
def test_ppo_settings_and_builder_refuse_invalid_discount(value):
    with pytest.raises(ValueError, match="gamma"):
        PPOSettings(gamma=value)
    with pytest.raises(ValueError) as error:
        build_ppo_config(lambda: None, gamma=value)
    assert str(error.value) == "gamma must be above 0 and at most 1"


@pytest.mark.parametrize("options, expected", [({}, 1.0), ({"gamma": 0.9}, 0.9)])
def test_learner_discount(options, expected):
    assert build_ppo_config(lambda: None, **options).gamma == expected


@pytest.mark.parametrize("timeout", [1, 1800, 604800])
def test_ppo_settings_reach_builder_at_worker_limit(timeout):
    settings = PPOSettings(num_env_runners=16, sample_timeout_s=timeout, log_level="WARN")
    config = build_ppo_config(lambda: None, **settings.model_dump())
    assert config.num_env_runners == 16
    assert config.sample_timeout_s == timeout
    assert config.log_level == "WARN"


@pytest.mark.parametrize("workers", ["auto", 0, 4096])
def test_ppo_settings_accept_worker_count(workers):
    assert PPOSettings(num_env_runners=workers).num_env_runners == workers


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_env_runners", 4097),
        ("num_env_runners", -1),
        ("num_env_runners", True),
        ("num_env_runners", "many"),
        ("num_env_runners", 1.5),
        ("sample_timeout_s", 0),
        ("sample_timeout_s", 0.999),
        ("sample_timeout_s", 604800.001),
        ("sample_timeout_s", float("inf")),
        ("sample_timeout_s", True),
        ("sample_timeout_s", Decimal("1.5")),
        ("sample_timeout_s", Fraction(3, 2)),
        ("log_level", "TRACE"),
    ],
)
def test_ppo_settings_and_builder_reject_invalid_value(field, value):
    with pytest.raises(ValueError, match=field):
        PPOSettings(**{field: value})
    with pytest.raises(ValueError, match=field):
        build_ppo_config(lambda: None, **{field: value})


@pytest.mark.parametrize(
    "workers, available, expected",
    [("auto", 72, 71), ("auto", 1, 0), ("auto", 5000, 4096), (71, 72, 71), (72, 72, None), (0, 1, 0)],
)
def test_resolve_env_runners(workers, available, expected):
    if expected is None:
        with pytest.raises(ValueError) as error:
            resolve_env_runners(workers, available)
        assert str(error.value) == (
            "num_env_runners is 72, but the limit here is 71: one fewer than the processors "
            "this process may use (72); lower it or set auto"
        )
    else:
        assert resolve_env_runners(workers, available) == expected


def test_available_processors_prefers_affinity(monkeypatch):
    affinity = Mock(return_value={1, 3, 5, 7, 9})
    monkeypatch.setattr(os, "sched_getaffinity", affinity, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 72)
    assert available_processors() == 5
    affinity.assert_called_once_with(0)


@pytest.mark.parametrize("count, expected", [(7, 7), (None, 1)])
def test_available_processors_without_affinity(monkeypatch, count, expected):
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: count)
    assert available_processors() == expected
