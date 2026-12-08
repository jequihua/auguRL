"""Closed, typed settings for the methods currently provided by augurl."""

import math
import os
import re
from pathlib import Path
from typing import Annotated, Any, Literal, NoReturn

import yaml
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    ValidationInfo,
    field_validator,
    model_validator,
)

from augurl.objective.reward import DEFAULT_REWARD_SCALE, DEFAULT_SCORING

MAX_ENV_RUNNERS = 4096
LogLevel = Literal["DEBUG", "INFO", "WARN", "WARNING", "ERROR", "CRITICAL"]


def available_processors() -> int:
    """Count the processors available to this process.

    Returns
    -------
    int
        Size of the process's affinity set where supported, otherwise the
        machine's processor count or one if that count is unknown.
    """
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))  # pyright: ignore[reportAttributeAccessIssue]  # POSIX only.
    return os.cpu_count() or 1


def resolve_env_runners(value: int | Literal["auto"], available: int | None = None) -> int:
    """Resolve the sampling worker count, reserving one processor for the main process.

    Parameters
    ----------
    value : int or Literal["auto"]
        Validated worker setting. With `auto`, use the available processors
        less one, up to 4096 workers.
    available : int or None
        Number of processors available to the process. By default, use
        `available_processors()`.

    Returns
    -------
    int
        Number of sampling workers for this launch.

    Raises
    ------
    ValueError
        The requested worker count leaves no processor for the main process.
    """
    if available is None:
        available = available_processors()
    limit = available - 1
    if value == "auto":
        return min(limit, MAX_ENV_RUNNERS)
    if value > limit:
        raise ValueError(
            f"num_env_runners is {value}, but the limit here is {limit}: "
            f"one fewer than the processors this process may use ({available}); lower it or set auto"
        )
    return value


def validate_sample_timeout(value: object) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 1 <= value <= 604_800:
        raise ValueError("sample_timeout_s must be between 1 and 604800 seconds inclusive")
    return value


def _time_limit(name: str):
    def validate(value: object) -> object:
        if isinstance(value, str) and value == "auto":
            return value
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 1 <= value <= 604_800:
            raise ValueError(f"{name} must be auto or a number of seconds from 1 to 604800 inclusive")
        return value

    return BeforeValidator(validate)


def _refuse(*args: object, **kwargs: object) -> NoReturn:
    raise TypeError("validated settings cannot be changed; build new settings instead")


class _ReadOnlyDict(dict):
    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _refuse

    def __reduce__(self):
        return type(self), (dict(self),)


class _ReadOnlyList(list):
    __setitem__ = __delitem__ = __iadd__ = __imul__ = append = clear = extend = insert = _refuse
    pop = remove = reverse = sort = _refuse

    def __reduce__(self):
        return type(self), (list(self),)


def _read_only(value: Any) -> Any:
    if isinstance(value, dict):
        return _ReadOnlyDict((key, _read_only(item)) for key, item in value.items())
    if isinstance(value, list):
        return _ReadOnlyList(_read_only(item) for item in value)
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value


class SettingsLoader(yaml.SafeLoader):
    """Read settings with exponent notation for numbers."""


class SettingsDumper(yaml.SafeDumper):
    """Quote text that a settings reader would interpret as a number."""


_EXPONENT_NUMBER = ("tag:yaml.org,2002:float", re.compile(r"[-+]?[0-9]+[eE][-+]?[0-9]+$"), list("-+0123456789"))
SettingsLoader.add_implicit_resolver(*_EXPONENT_NUMBER)
SettingsDumper.add_implicit_resolver(*_EXPONENT_NUMBER)


class _ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class BaselineSettings(_ConfigModel):
    """An empty settings model for a baseline method in a run configuration."""


class TrainingSettings(_ConfigModel):
    """Sampling, learning and scoring settings for a policy trained with PPO or IMPALA.

    Attributes
    ----------
    num_env_runners : int or Literal["auto"]
        Number of remote sampling workers, from zero to 4096, or `auto`
        to leave one processor for the main process. Zero samples in the
        local process.
    train_batch_size : int
        Target number of sampled steps in one training batch. With `impala`, the least number of steps sampled in an
        iteration, and the learner is updated once for every `train_batch_size / 50` episodes.
    lr : float
        Positive learning rate.
    gamma : float
        Weight of a reward one step later, above 0 and at most 1. At 1, every reward counts in full.
    num_epochs : int
        Number of passes over the batch.
    minibatch_size : int
        Number of steps per learner minibatch, at most `train_batch_size`. With `impala`, a multiple of 50.
    algorithm : str
        RLlib's algorithm that trains the policy, `"ppo"` or `"impala"`. The default is `"ppo"`.
    algorithm_options : dict
        Training options of the chosen algorithm in RLlib, passed on as written. The default is an empty mapping.
        After validation it cannot be changed, nor any mapping or list inside it.
    hidden : int
        Width of the model's hidden layers.
    max_drop_fraction : float
        Largest allowed fraction of completed episodes dropped after
        scoring failures, checked across workers after each iteration.
    scoring : str
        `"every_step"` scores each choice. With `"end_only"` the episode
        earns its reward at completion.
    reward_scale : str
        `"static"` uses the problem's fixed reward scale.
        `"initial_objective"` uses the positive empty-plan objective.
    sample_timeout_s : float
        Maximum wait for remote sampling, from 1 to 604800 seconds. Not used with `impala`.
    log_level : str
        RLlib logging level, `"ERROR"` by default.
    """

    num_env_runners: Annotated[int, Field(ge=0, le=MAX_ENV_RUNNERS)] | Literal["auto"] = 0
    train_batch_size: int = Field(default=4000, gt=0)
    lr: float = Field(default=5e-4, gt=0, allow_inf_nan=False)
    gamma: float = Field(default=1.0, gt=0, le=1, allow_inf_nan=False)
    num_epochs: int = Field(default=6, gt=0)
    minibatch_size: int = Field(default=500, gt=0)
    algorithm: Literal["ppo", "impala"] = "ppo"
    algorithm_options: dict[str, JsonValue] = Field(default_factory=dict, validate_default=True)
    hidden: int = Field(default=32, gt=0)
    max_drop_fraction: float = Field(default=0.05, ge=0, lt=1, allow_inf_nan=False)
    scoring: Literal["every_step", "end_only"] = DEFAULT_SCORING
    reward_scale: Literal["static", "initial_objective"] = DEFAULT_REWARD_SCALE
    sample_timeout_s: Annotated[float, BeforeValidator(validate_sample_timeout)] = 60.0
    log_level: LogLevel = "ERROR"

    @field_validator("algorithm_options")
    @classmethod
    def _finite_algorithm_options(cls, options: dict[str, JsonValue]) -> dict[str, JsonValue]:
        """Check numbers inside the validated JSON data."""
        pending = list(options.values())
        while pending:
            value = pending.pop()
            if isinstance(value, dict):
                pending.extend(value.values())
            elif isinstance(value, list):
                pending.extend(value)
            elif isinstance(value, float) and not math.isfinite(value):
                raise ValueError("algorithm_options requires finite numbers")
        return _read_only(options)

    @model_validator(mode="after")
    def _check_batch_sizes(self):
        if self.minibatch_size > self.train_batch_size:
            raise ValueError("minibatch_size must not exceed train_batch_size")
        return self

    @model_validator(mode="after")
    def _check_algorithm_minibatch(self):
        if self.algorithm == "impala" and self.minibatch_size % 50:
            raise ValueError("with algorithm impala, minibatch_size must be a multiple of 50")
        return self


class RunSettings(TrainingSettings):
    """Training settings, output folder and limits for a training launch.

    Attributes
    ----------
    num_env_runners : int or Literal["auto"]
        Number of remote sampling workers, from zero to 4096, or `auto`
        to leave one processor for the main process. Zero samples in the
        local process.
    train_batch_size : int
        Target number of sampled steps in one training batch. With `impala`, the least number of steps sampled in an
        iteration, and the learner is updated once for every `train_batch_size / 50` episodes.
    lr : float
        Positive learning rate.
    gamma : float
        Weight of a reward one step later, above 0 and at most 1. At 1, every reward counts in full.
    num_epochs : int
        Number of passes over the batch.
    minibatch_size : int
        Number of steps per learner minibatch, at most `train_batch_size`. With `impala`, a multiple of 50.
    algorithm : str
        RLlib's algorithm that trains the policy, `"ppo"` or `"impala"`. The default is `"ppo"`.
    algorithm_options : dict
        Training options of the chosen algorithm in RLlib, passed on as written. The default is an empty mapping.
        After validation it cannot be changed, nor any mapping or list inside it.
    hidden : int
        Width of the model's hidden layers.
    max_drop_fraction : float
        Largest allowed fraction of completed episodes dropped after
        scoring failures, checked across workers after each iteration.
    scoring : str
        `"every_step"` scores each choice. With `"end_only"` the episode
        earns its reward at completion.
    reward_scale : str
        `"static"` uses the problem's fixed reward scale.
        `"initial_objective"` uses the positive empty-plan objective.
    sample_timeout_s : float or "auto"
        Longest time the training step of one iteration may take, from 1
        to 604800 seconds. With "auto", the default, the first iteration of
        a run has no limit and each later one may take 900 seconds plus
        three times the longest iteration so far. Neither runs past
        `hours`.
    start_timeout_s : float or "auto"
        Longest time a launch may take to start Ray and its sampling
        workers, from 1 to 604800 seconds. With "auto", the default, 900
        seconds plus three times the time the launch took to build the
        problem; where that time is not known, no limit. It does not run
        past `hours`.
    log_level : str
        RLlib logging level, `"ERROR"` by default.
    run_folder : Path
        Folder for settings, checkpoints and iteration records. A relative
        path resolves against the current working directory.
    iterations : int
        Target total number of completed iterations, including earlier launches.
    hours : float
        Wall-clock allowance for this launch, in hours.
    seed : int
        Unsigned 32-bit run seed. The first launch also needs room in that
        range for each sampling worker's index.
    best_policy_every : int or None
        Interval in iterations between scores of the policy's preferred plan.
        With `None`, the run skips periodic policy scoring.
    """

    run_folder: Path
    iterations: int = Field(gt=0)
    hours: float = Field(gt=0, allow_inf_nan=False)
    seed: int = Field(default=42, ge=0, lt=2**32)
    best_policy_every: int | None = Field(default=None, ge=1)

    # A run limits the training step of each iteration and may derive the limit; RLlib's own timeout is not used.
    sample_timeout_s: Annotated[float | Literal["auto"], _time_limit("sample_timeout_s")] = "auto"  # pyright: ignore[reportIncompatibleVariableOverride]
    start_timeout_s: Annotated[float | Literal["auto"], _time_limit("start_timeout_s")] = "auto"

    @field_validator("run_folder", mode="before")
    @classmethod
    def _resolve_folder(cls, value, info: ValidationInfo):
        if not isinstance(value, (str, Path)) or (isinstance(value, str) and not value.strip()):
            raise ValueError("run_folder must be a nonempty path")
        resolved = Path(value).resolve()
        # JSON validation accepts a path only as a string.
        return str(resolved) if info.mode == "json" else resolved


class BaselineMethod(_ConfigModel):
    """A baseline solver named in a run configuration.

    Attributes
    ----------
    name : str
        One of `random`, `greedy`, `greedy_gain_per_cost`, `local_search`,
        `enumerate` or `integer_programme`.
    settings : BaselineSettings
        Empty settings model, supplied by default.
    """

    name: Literal[
        "random",
        "greedy",
        "greedy_gain_per_cost",
        "local_search",
        "enumerate",
        "integer_programme",
    ]
    settings: BaselineSettings = Field(default_factory=BaselineSettings)


class TrainingMethod(_ConfigModel):
    """A training method named in a run configuration.

    Attributes
    ----------
    name : str
        Method name, `training`.
    settings : TrainingSettings
        Training options. Omit for the defaults in `TrainingSettings`.
    """

    name: Literal["training"] = "training"
    settings: TrainingSettings = Field(default_factory=TrainingSettings)


MethodConfig = Annotated[BaselineMethod | TrainingMethod, Field(discriminator="name")]


class RunConfig(_ConfigModel):
    """The name, seed and methods recorded for a run.

    Attributes
    ----------
    name : str
        Run name beginning with an ASCII letter or digit. Later characters
        may also be full stops, underscores or hyphens.
    seed : int
        Nonnegative random seed, 42 by default.
    methods : list of BaselineMethod or TrainingMethod
        One or more methods with their settings.
    """

    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    seed: int = Field(default=42, ge=0)
    methods: list[MethodConfig] = Field(min_length=1)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RunConfig":
        """Read and validate a run configuration from YAML.

        Parameters
        ----------
        path : str or Path
            UTF-8 YAML file containing the run name, methods and optional seed.

        Returns
        -------
        RunConfig
            Validated settings for this run.
        """
        with Path(path).open(encoding="utf-8") as stream:
            return cls.model_validate(yaml.load(stream, Loader=SettingsLoader))
