"""Validated settings for training a restoration policy on one case folder."""

import math
import shutil
from collections.abc import Collection, Mapping
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from augurl.evaluate import EVALUATORS, Evaluator
from augurl.families.connectivity.features import RestorationFeatures
from augurl.families.connectivity.graphab import graphab_paths
from augurl.families.connectivity.recipe import ConnectivityRecipe, study_recipe, training_recipe
from augurl.io.config import SettingsLoader, TrainingSettings, _plain, _read_only, _time_limit

from .case_table import FeatureTable

_BUILTIN_PRODUCERS = ("reference", "graphab")
_PositiveCost = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class _CaseSettingsLoader(SettingsLoader):
    def construct_document(self, node):
        if isinstance(node, yaml.MappingNode):
            self.flatten_mapping(node)
            for key, value in node.value:
                if key.tag == "tag:yaml.org,2002:str" and key.value == "producer_options":
                    # Construct this field with its key still in scope. PyYAML
                    # reuses the constructed object when it builds the document.
                    try:
                        self.construct_object(value, deep=True)
                    except Exception:
                        raise TypeError(
                            "producer_options must be a mapping with string keys and finite JSON values"
                        ) from None
        return super().construct_document(node)


def _plain_json_objects(value):
    """Convert mappings supplied in Python to JSON objects, including inside lists."""
    if isinstance(value, Mapping):
        return {key: _plain_json_objects(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain_json_objects(item) for item in value]
    return value


def _is_java_path(value: str) -> bool:
    return bool(Path(value).anchor) or "/" in value or "\\" in value


def apply_graphab_options(values, graphab_jar, java):
    """Apply tool overrides, resolving relative paths at the caller's working directory."""
    if graphab_jar:
        values["graphab_jar"] = str(Path(graphab_jar).resolve())
    if java:
        command = str(java)
        values["java"] = str(Path(command).resolve()) if _is_java_path(command) else command


class CaseTrainingSettings(TrainingSettings):
    """Settings for training a restoration policy on one case.

    In a YAML file, relative paths start at the folder containing the file.
    Validation constructs the selected scorer, checks that it supplies the
    `PC` signal and closes it. Each sampling worker and judging process
    must be able to import a custom scorer.

    Attributes
    ----------
    case_folder : Path
        Input folder with the case rasters and candidate polygons.
    run_folder : Path
        Folder for settings, iteration records, checkpoints and results.
    budget : int or dict
        Positive limit on the number of candidate polygons selected, or a
        mapping with a positive integer `selections`, a positive finite
        `money` in the currency of the cost raster, or both.
        After validation, a mapping given here cannot be changed.
    distance : float
        Positive dispersal distance in cost units.
    iterations : int
        Total target number of training iterations across all launches.
    hours : float
        Wall-clock time allowed for each launch, in hours.
    probability : float
        Dispersal probability at `distance`, strictly between zero and
        one. The default is 0.01.
    cutoff : float
        Minimum dispersal probability retained by the reference scorer.
        The default is 0.001. Zero keeps all pairs.
    patches : str
        `"pixel"` gives one patch per habitat cell. `"block"` groups
        connected habitat cells within each grid square.
    block_size : int or None
        Side length of a grid square, in cells. Required only for block
        patches and omitted for pixel patches.
    min_patch_area : float or None
        Minimum area of a retained block patch, in hectares. Omit to
        keep patches of every area.
    graphab_link_set : str
        `"planar"` for neighbouring patches or `"complete"` for all
        pairs when building the Graphab link set.
    graphab_max_cost : float or str
        Maximum cost of a Graphab link, in cost units. Defaults to 300.
        Use `"none"` to remove the limit.
    graphab_threshold : float or str
        Maximum link cost in the Graphab graph. Give a value in cost
        units, `"distance"` for the dispersal distance, or `"none"` to
        keep all links in the link set.
    seed : int
        Unsigned 32-bit run seed, 42 by default. On the first launch
        the seed plus the number of sampling workers must also fit.
    neighborhood_metric : str
        Distance for `surroundings` and `plan_surroundings`. The default,
        `"starting_cost"`, uses the starting resistance. `"grid"` counts
        grid steps. Both preserve barriers and leave scoring unchanged.
        Start a new run to change this setting.
    feature_table : FeatureTable or None
        Fixed measurements from a CSV file in the case folder, appended
        after the preset in the listed order. Omit for no additions.
    feature_groups : tuple of str
        Polygon features supplied to the policy. The defaults are
        `geometry`, `surroundings`, `plan_surroundings` and `first_gain`.
        Plan features are always present. An empty tuple omits the other
        preset groups. `attributes` adds numeric candidate fields, including IDs.
    num_env_runners : int or Literal["auto"]
        Number of remote sampling workers, from 0 to 4096, or `auto`
        to leave one processor for the main process. Zero samples in the
        local process.
    train_batch_size : int
        Target number of sampled steps per training iteration, 4000 by default. With `impala`, the least number of steps
        sampled in an iteration, and the learner is updated once for every `train_batch_size / 50` episodes.
    minibatch_size : int
        Steps per learner minibatch, at most `train_batch_size`. Defaults to 500. With `impala`, a multiple of 50.
    algorithm : str
        RLlib's algorithm that trains the policy, `"ppo"` or `"impala"`. The default is `"ppo"`.
    algorithm_options : dict
        Training options of the chosen algorithm in RLlib, passed on as written. The default is an empty mapping.
        After validation it cannot be changed, nor any mapping or list inside it.
    num_epochs : int
        Passes over each training batch, six by default.
    lr : float
        Learning rate for the policy update, 0.0005 by default.
    gamma : float
        Weight of a reward one step later, above 0 and at most 1. At 1, every reward counts in full.
    hidden : int
        Width of the model's hidden layers, 32 by default.
    max_drop_fraction : float
        Largest allowed share of completed episodes dropped after
        scoring failures, from 0 to 0.05 inclusive.
    scoring : str
        `"every_step"` scores each choice. `"end_only"` scores the
        completed plan and gives zero reward on earlier steps.
    reward_scale : str
        `"initial_objective"` uses the positive empty-plan objective
        as the reward scale. `"static"` uses the problem's fixed scale.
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
        RLlib logging level. The default is `"ERROR"`.
    best_policy_every : int or None
        Interval in iterations at which to score the preferred plan
        and retain the best checkpoint's name. Omit to skip this scoring.
    graphab_jar : Path or None
        Graphab JAR. If omitted, use `AUGURL_GRAPHAB_JAR`.
    java : str or None
        Java command or executable path. If omitted, use `AUGURL_JAVA`
        or look up `java` on `PATH`.
    require_graphab : bool
        Require the Graphab comparison when judging a policy.
    producer : str
        Training scorer. Choose `"reference"`, `"graphab"` or an
        external scorer class written as `package.module:Name`.
    producer_options : dict
        Constructor keyword arguments for an external scorer. Values
        must be finite JSON data. Built-in scorers take an empty mapping.
        After validation it cannot be changed, nor any mapping or list inside it.
    """

    model_config = ConfigDict(allow_inf_nan=False)

    case_folder: Path
    run_folder: Path
    budget: int | dict[str, int | float]
    distance: float = Field(gt=0, allow_inf_nan=False)
    probability: float = Field(default=0.01, gt=0, lt=1, allow_inf_nan=False)
    cutoff: float = Field(default=0.001, ge=0, lt=1, allow_inf_nan=False)
    patches: Literal["pixel", "block"] = "pixel"
    block_size: int | None = Field(default=None, ge=1)
    min_patch_area: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    graphab_link_set: Literal["planar", "complete"] = "planar"
    graphab_max_cost: _PositiveCost | Literal["none"] = 300.0
    graphab_threshold: _PositiveCost | Literal["distance", "none"] = "distance"
    iterations: int = Field(gt=0)
    best_policy_every: int | None = Field(default=None, ge=1)
    hours: float = Field(gt=0, allow_inf_nan=False)
    start_timeout_s: Annotated[float | Literal["auto"], _time_limit("start_timeout_s")] = "auto"
    seed: int = Field(default=42, ge=0, lt=2**32)
    neighborhood_metric: Literal["starting_cost", "grid"] = "starting_cost"
    feature_table: FeatureTable | None = None
    feature_groups: tuple[str, ...] = ("geometry", "surroundings", "plan_surroundings", "first_gain")
    max_drop_fraction: float = Field(default=0.05, ge=0, le=0.05, allow_inf_nan=False)
    reward_scale: Literal["static", "initial_objective"] = "initial_objective"
    # A run limits the training step of each iteration and may derive the limit; RLlib's own timeout is not used.
    sample_timeout_s: Annotated[float | Literal["auto"], _time_limit("sample_timeout_s")] = "auto"  # pyright: ignore[reportIncompatibleVariableOverride]
    graphab_jar: Path | None = None
    java: str | None = Field(default=None, min_length=1)
    require_graphab: bool = False
    producer: str = "reference"
    producer_options: dict[str, JsonValue] = Field(default_factory=dict, validate_default=True)

    @field_validator("budget", mode="before")
    @classmethod
    def _positive_budget(cls, value):
        accounts = dict(value) if isinstance(value, Mapping) else {"selections": value}
        message = (
            "budget must be a positive integer, or a mapping with a positive integer selections, "
            "a positive finite money, or both"
        )
        if not accounts or accounts.keys() - {"selections", "money"}:
            raise ValueError(message)
        selections = accounts.get("selections", 1)
        if isinstance(selections, bool) or not isinstance(selections, int) or selections <= 0:
            raise ValueError(message)
        money = accounts.get("money", 1)
        try:
            if isinstance(money, bool) or not isinstance(money, (int, float)) or money <= 0 or not math.isfinite(money):
                raise ValueError(message)
        except OverflowError:
            raise ValueError(message) from None
        return accounts if isinstance(value, Mapping) else selections

    @field_validator("budget")
    @classmethod
    def _read_only_budget(cls, value):
        return _read_only(value)

    @field_validator("producer", mode="before")
    @classmethod
    def _producer_name(cls, value):
        if isinstance(value, str):
            module, _, name = value.partition(":")
            if value in _BUILTIN_PRODUCERS:
                return value
            parts = module.split(".")
            if parts[0] != "augurl" and name.isidentifier() and all(part.isidentifier() for part in parts):
                return value
        raise TypeError("producer must be reference, graphab, or package.module:Name")

    @field_validator("producer_options", mode="wrap")
    @classmethod
    def _json_options(cls, value, validate):
        try:
            return _read_only(validate(_plain_json_objects(value)))
        except (RecursionError, ValidationError):
            raise TypeError("producer_options must be a mapping with string keys and finite JSON values") from None

    @field_validator("case_folder", "run_folder", "graphab_jar", mode="before")
    @classmethod
    def _folder(cls, value, info: ValidationInfo):
        if isinstance(value, str):
            if not value.strip():
                raise ValueError("expected a nonempty path")
            value = Path(value)
        if isinstance(value, Path):
            if not value.is_absolute() and value.anchor:
                raise ValueError("expected a fully absolute path or a path relative to its folder")
            base = info.context if info.context is not None else Path.cwd()
            resolved = (base / value).resolve()
            # JSON validation accepts a path only as a string.
            return str(resolved) if info.mode == "json" else resolved
        return value

    @field_validator("java")
    @classmethod
    def _java_command(cls, value, info: ValidationInfo):
        if value is None:
            return None
        if not value.strip():
            raise ValueError("expected a Java command or executable path")
        if _is_java_path(value):
            return str(cls._folder(value, info))
        return value

    @field_validator("feature_groups", mode="before")
    @classmethod
    def _yaml_sequence(cls, value):
        return tuple(value) if isinstance(value, list) else value

    @field_validator("feature_groups")
    @classmethod
    def _known_groups(cls, groups):
        unknown = set(groups) - set(RestorationFeatures.GROUPS) - {"plan"}
        if unknown:
            raise ValueError(f"unknown feature groups: {sorted(unknown)}")
        return groups

    @model_validator(mode="after")
    def _compatible_settings(self):
        if self.min_patch_area is not None and self.patches != "block":
            raise ValueError("min_patch_area requires patches='block'")
        if (self.patches == "block") != (self.block_size is not None):
            raise ValueError("block_size is required only with patches='block'")
        # Validate construction before the first run file is written. Each
        # process that scores the case will construct and prepare its own.
        producer = build_case_producer(self)
        close = getattr(producer, "close", None)
        if not callable(close):
            raise TypeError(f"producer {self.producer!r} must provide a close method")
        try:
            name = getattr(producer, "name", None)
            provides = getattr(producer, "provides", None)
            if not isinstance(name, str) or not name:
                raise TypeError(f"producer {self.producer!r} must have a nonempty name")
            if (
                not isinstance(provides, Collection)
                or isinstance(provides, str)
                or not all(isinstance(signal, str) and signal for signal in provides)
                or "PC" not in provides
            ):
                raise TypeError(f"producer {self.producer!r} must declare PC among its signal names in provides")
            if not all(callable(getattr(producer, method, None)) for method in ("prepare", "evaluate")):
                raise TypeError(f"producer {self.producer!r} must provide prepare and evaluate methods")
        finally:
            close()
        return self

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        content: bytes | None = None,
        run_folder: Path | None = None,
        graphab_jar: str | Path | None = None,
        java: str | None = None,
    ) -> "CaseTrainingSettings":
        """Read case settings and resolve relative paths beside the YAML file.

        Parameters
        ----------
        path : str or Path
            Settings file. Its parent sets the base for paths in the YAML.
        content : bytes or None
            YAML bytes to parse in place of reading the file.
        run_folder : Path or None
            Replacement output folder. A relative override starts at the
            caller's working directory.
        graphab_jar : str or Path or None
            Replacement Graphab JAR. A relative path starts at the working directory.
        java : str or None
            Replacement Java command or executable. A bare name stays a command,
            and a relative path starts at the working directory.

        Returns
        -------
        CaseTrainingSettings
            Validated settings with the effective paths.
        """
        path = Path(path)
        values = yaml.load(path.read_bytes() if content is None else content, Loader=_CaseSettingsLoader)
        if isinstance(values, dict):
            if run_folder is not None:
                values["run_folder"] = run_folder.resolve()
            apply_graphab_options(values, graphab_jar, java)
        return cls.model_validate(values, context=path.parent)


def case_graphab_tools(settings):
    """Find the comparison JAR and Java using the effective case settings and their fallbacks."""
    jar, command = graphab_paths(settings.graphab_jar, settings.java)
    return jar if jar is not None and jar.is_file() else None, command if command and shutil.which(command) else None


def case_study_recipe(settings: CaseTrainingSettings) -> ConnectivityRecipe:
    """Return the Graphab recipe shared by case training and judging."""
    threshold = settings.graphab_threshold
    if threshold == "distance":
        threshold = settings.distance
    return replace(
        study_recipe(settings.distance, settings.probability),
        patches=settings.patches,
        block_size=settings.block_size,
        minarea=settings.min_patch_area,
        link_set=settings.graphab_link_set,
        max_cost=None if settings.graphab_max_cost == "none" else settings.graphab_max_cost,
        graph_threshold=None if threshold == "none" else threshold,
    )


def build_case_producer(settings: CaseTrainingSettings) -> Evaluator:
    """Construct a fresh, unprepared evaluator from the case settings."""
    name = settings.producer
    if name in _BUILTIN_PRODUCERS:
        if settings.producer_options:
            raise TypeError(f"producer_options must be empty for {name!r}")
        if name == "reference":
            recipe = training_recipe(settings.distance, settings.probability, min_probability=settings.cutoff)
            recipe = replace(
                recipe, patches=settings.patches, block_size=settings.block_size, minarea=settings.min_patch_area
            )
            return EVALUATORS[name](recipe)  # pyright: ignore[reportCallIssue]  # The reference factory accepts its recipe.
        recipe = case_study_recipe(settings)
        return EVALUATORS[name](
            recipe,  # pyright: ignore[reportCallIssue]  # The registry erases Graphab's constructor signature.
            jar=settings.graphab_jar,
            java=settings.java,
        )

    module, class_name = name.split(":")
    try:
        cls = getattr(import_module(module), class_name)
    except Exception as error:
        reason = " ".join(str(error).splitlines())
        raise TypeError(f"producer {name!r} could not be imported: {reason}") from None
    if not isinstance(cls, type):
        raise TypeError(f"producer must be reference, graphab, or package.module:Name. {name!r} must name a class")
    try:
        # A constructor may modify or retain nested option values.
        return cls(**_plain(settings.producer_options))
    except Exception as error:
        reason = " ".join(str(error).splitlines())
        raise TypeError(f"producer_options for {name!r} were refused: {reason}") from None
