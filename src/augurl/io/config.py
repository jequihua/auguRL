"""Closed, typed settings for the methods currently provided by augurl."""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from augurl.objective.reward import DEFAULT_REWARD_SCALE, DEFAULT_SCORING

MAX_ENV_RUNNERS = 16
LogLevel = Literal["DEBUG", "INFO", "WARN", "WARNING", "ERROR", "CRITICAL"]


def validate_sample_timeout(value: object) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 1 <= value <= 604_800:
        raise ValueError("sample_timeout_s must be between 1 and 604800 seconds inclusive")
    return value


class _ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class BaselineSettings(_ConfigModel):
    """The baselines have no settings beyond the run's random seed."""


class PPOSettings(_ConfigModel):
    """Settings of build_ppo_config, without importing the RL package."""

    num_env_runners: int = Field(default=0, ge=0, le=MAX_ENV_RUNNERS)
    train_batch_size: int = Field(default=4000, gt=0)
    lr: float = Field(default=5e-4, gt=0, allow_inf_nan=False)
    num_epochs: int = Field(default=6, gt=0)
    minibatch_size: int = Field(default=500, gt=0)
    hidden: int = Field(default=32, gt=0)
    max_drop_fraction: float = Field(default=0.05, ge=0, lt=1, allow_inf_nan=False)
    scoring: Literal["every_step", "end_only"] = DEFAULT_SCORING
    reward_scale: Literal["static", "initial_objective"] = DEFAULT_REWARD_SCALE
    sample_timeout_s: Annotated[float, BeforeValidator(validate_sample_timeout)] = 60.0
    log_level: LogLevel = "ERROR"


class BaselineMethod(_ConfigModel):
    name: Literal[
        "random",
        "greedy",
        "greedy_gain_per_cost",
        "local_search",
        "enumerate",
        "integer_programme",
    ]
    settings: BaselineSettings = Field(default_factory=BaselineSettings)


class PPOMethod(_ConfigModel):
    name: Literal["ppo"] = "ppo"
    settings: PPOSettings = Field(default_factory=PPOSettings)


MethodConfig = Annotated[BaselineMethod | PPOMethod, Field(discriminator="name")]


class RunConfig(_ConfigModel):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    seed: int = Field(default=42, ge=0)
    methods: list[MethodConfig] = Field(min_length=1)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RunConfig":
        """Load YAML as data and report validation errors with their key paths."""
        with Path(path).open(encoding="utf-8") as stream:
            return cls.model_validate(yaml.safe_load(stream))
