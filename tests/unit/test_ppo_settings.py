from decimal import Decimal
from fractions import Fraction
from inspect import signature

import pytest

from augurl.io import PPOSettings
from augurl.rl.train import build_ppo_config


def test_ppo_settings_defaults_match_builder():
    parameters = signature(build_ppo_config).parameters
    for name, default in PPOSettings().model_dump().items():
        assert default == parameters[name].default, name


@pytest.mark.parametrize("timeout", [1, 1800, 604800])
def test_ppo_settings_reach_builder_at_worker_limit(timeout):
    settings = PPOSettings(num_env_runners=16, sample_timeout_s=timeout, log_level="WARN")
    config = build_ppo_config(lambda: None, **settings.model_dump())
    assert config.num_env_runners == 16
    assert config.sample_timeout_s == timeout
    assert config.log_level == "WARN"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_env_runners", 17),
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
