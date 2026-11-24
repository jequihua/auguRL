"""Validated settings for training a restoration policy on one case folder."""

import shutil
from collections.abc import Collection, Mapping
from copy import deepcopy
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (
    BeforeValidator,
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
from augurl.io.config import PPOSettings, validate_sample_timeout

_BUILTIN_PRODUCERS = ("reference", "graphab")
_PositiveCost = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class _CaseSettingsLoader(yaml.SafeLoader):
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


class CaseTrainingSettings(PPOSettings):
    """Settings for a case training run, accepted directly or from flat YAML.

    Required settings have no default. ``case_folder`` contains the input
    rasters and polygons. ``run_folder`` receives the output. ``budget`` is
    the positive number of polygons to choose and ``distance`` is the
    positive dispersal distance in cost units. ``iterations`` and ``hours``
    bound the number of iterations and the elapsed time. Relative paths in
    YAML start at the folder containing that file.

    ``probability`` is the probability at the dispersal distance (0.01).
    ``cutoff`` drops pairs below that probability (0.001, or 0 for exact
    evaluation). ``patches`` defaults to one patch per habitat pixel.
    With ``patches="block"``, ``block_size`` gives the grid width in cells.
    Optional ``min_patch_area`` gives the minimum retained patch area in hectares.
    ``seed`` defaults to 42 and must fit in an unsigned 32-bit
    integer. On the first launch, seed plus the number of workers must also
    fit. Later launches derive their own worker seeds. ``feature_groups`` defaults to
    geometry, surroundings, plan_surroundings and first_gain. Plan is always
    present. An empty sequence keeps just the plan features. Selecting
    attributes includes all numeric columns supplied by the case loader.

    ``num_env_runners`` (0) counts remote sampling workers. ``train_batch_size``
    (4000 steps), ``minibatch_size`` (500 steps), ``num_epochs`` (6) and ``lr``
    (0.0005) control learner updates. ``hidden`` (32) gives the model width.
    ``max_drop_fraction`` (0.05) limits the fraction of failed episodes.
    ``scoring`` ('every_step') selects the reward schedule. ``reward_scale``
    ('initial_objective') divides the reward by the objective of the empty
    plan. ``sample_timeout_s`` limits the wait for a remote sampling worker
    to 1 through 604800 seconds (default 1800). ``log_level`` ('ERROR')
    sets RLlib's logging level. Set ``best_policy_every`` to a positive
    interval in iterations to score the preferred plan and track the best policy.

    ``producer`` selects the Python training scorer (``reference``, the
    default), ``graphab`` under the study recipe, or a producer class named
    by ``package.module:Name``. An external class must be importable in
    every worker and judging process. Reading the settings imports and
    constructs that class. Its constructor receives the JSON
    mapping ``producer_options`` as keyword arguments (default empty).
    Both built-in producers take no options.

    Judging and the graphab producer use planar links by default. Set
    ``graphab_link_set="complete"`` to consider all pairs. In cost units,
    ``graphab_max_cost`` defaults to 300 and ``graphab_threshold`` defaults
    to the dispersal distance ("distance"). Use "none" to remove either limit.

    Judging and the graphab producer take the JAR from ``graphab_jar``, then
    ``AUGURL_GRAPHAB_JAR``. They take Java from ``java``, then ``AUGURL_JAVA``, then
    ``java`` on PATH. Both settings default to None. ``require_graphab``
    (False) makes missing tools a judging error.
    """

    model_config = ConfigDict(allow_inf_nan=False)

    case_folder: Path
    run_folder: Path
    budget: int = Field(gt=0)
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
    seed: int = Field(default=42, ge=0, lt=2**32)
    feature_groups: tuple[str, ...] = ("geometry", "surroundings", "plan_surroundings", "first_gain")
    max_drop_fraction: float = Field(default=0.05, ge=0, le=0.05, allow_inf_nan=False)
    reward_scale: Literal["static", "initial_objective"] = "initial_objective"
    sample_timeout_s: Annotated[float, BeforeValidator(validate_sample_timeout)] = 1800.0
    graphab_jar: Path | None = None
    java: str | None = Field(default=None, min_length=1)
    require_graphab: bool = False
    producer: str = "reference"
    producer_options: dict[str, JsonValue] = Field(default_factory=dict)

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
            return validate(_plain_json_objects(value))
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
            return (base / value).resolve()
        return value

    @field_validator("java")
    @classmethod
    def _java_command(cls, value, info: ValidationInfo):
        if value is None:
            return None
        if not value.strip():
            raise ValueError("expected a Java command or executable path")
        if Path(value).anchor or "/" in value or "\\" in value:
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
        if self.minibatch_size > self.train_batch_size:
            raise ValueError("minibatch_size must not exceed train_batch_size")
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
        cls, path: str | Path, *, content: bytes | None = None, run_folder: Path | None = None
    ) -> "CaseTrainingSettings":
        """Read settings relative to path, with an optional caller-relative run folder."""
        path = Path(path)
        values = yaml.load(path.read_bytes() if content is None else content, Loader=_CaseSettingsLoader)
        if run_folder is not None and isinstance(values, dict):
            values["run_folder"] = run_folder.resolve()
        return cls.model_validate(values, context=path.parent)


def case_graphab_tools(settings, jar=None, java=None):
    """Find the comparison tools using command-line overrides and the case settings."""
    jar, command = graphab_paths(settings.graphab_jar if jar is None else jar, settings.java if java is None else java)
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
        return cls(**deepcopy(settings.producer_options))
    except Exception as error:
        reason = " ".join(str(error).splitlines())
        raise TypeError(f"producer_options for {name!r} were refused: {reason}") from None
