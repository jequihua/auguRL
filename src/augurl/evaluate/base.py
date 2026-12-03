"""The evaluator interface and checks shared by indicator producers and callers."""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass, field
from threading import Lock
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from augurl.core.plan import Action
    from augurl.core.render import RenderedState
    from augurl.problem import Problem


@dataclass(frozen=True)
class Indicators:
    """Signal values from one state and the information needed to interpret them.

    Attributes
    ----------
    values : Mapping[str, float]
        Absolute, finite measurements keyed by signal name.
    units : Mapping[str, str]
        Unit of measurement for each signal.
    domain_area : float
        Area of the whole grid in squared cell-size units. Must be finite and positive.
    route : str
        Name of the method the scorer used to obtain the values.
    seconds : float
        Elapsed time reported by the scorer, in seconds.
    settings : Mapping[str, object]
        Settings the scorer recorded for this measurement.
    recipe : Mapping[str, object] or None
        Measurement recipe, if the scorer reports one.
    error_bounds : Mapping[str, float]
        Upper bound on the underestimate due to a cutoff, in each signal's units.
        Zero means the cutoff introduces no error. An absent entry gives no bound.
    """

    values: Mapping[str, float]
    units: Mapping[str, str]
    domain_area: float
    route: str
    seconds: float
    settings: Mapping[str, object] = field(default_factory=dict)
    recipe: Mapping[str, object] | None = None
    error_bounds: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self):
        for name in ("values", "units", "settings", "error_bounds"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        if self.recipe is not None:
            object.__setattr__(self, "recipe", MappingProxyType(dict(self.recipe)))
        validate_indicators(self)


@dataclass(frozen=True, init=False)
class CombinedIndicators(Indicators):
    """The union of checked results, with the original metadata for each producer."""

    by_producer: Mapping[str, Indicators]

    def __init__(self, readings, domain_area):
        records, values, units, bounds = {}, {}, {}, {}
        for name, declared, record in readings:
            validate_indicators(record, declared)
            if not math.isclose(record.domain_area, domain_area, rel_tol=1e-12, abs_tol=0.0):
                raise ValueError(f"{name}: evaluator domain area does not match the rendered state")
            unexpected = record.values.keys() - declared
            if unexpected:
                raise ValueError(f"{name}: undeclared signals: {', '.join(sorted(unexpected))}")
            if name in records or values.keys() & record.values.keys():
                raise ValueError(f"{name}: duplicate producer or signal in combined result")
            if not isinstance(record, Indicators):
                # Keep an immutable snapshot if a producer reuses a mutable result.
                record = Indicators(
                    record.values,
                    record.units,
                    record.domain_area,
                    record.route,
                    record.seconds,
                    getattr(record, "settings", {}),
                    getattr(record, "recipe", None),
                    getattr(record, "error_bounds", {}),
                )
            records[name] = record
            values.update(record.values)
            units.update((signal, record.units[signal]) for signal in record.values)
            bounds.update(record.error_bounds)
        object.__setattr__(self, "by_producer", MappingProxyType(records))
        super().__init__(
            values,
            units,
            domain_area,
            "combined",
            sum(record.seconds for record in records.values()),
            error_bounds=bounds,
        )


@dataclass(frozen=True, eq=False)
class _SignalFamily:
    names: frozenset[str]
    validate: Callable[[Indicators], None]
    require_all: bool
    check_value: Callable[[str, float], None] | None
    check_bounds: Callable[[Indicators], None] | None
    references: Callable[[Problem], Mapping[str, float]] | None


_signal_families: dict[str, _SignalFamily] = {}
_registration_lock = Lock()


def register_signal_family(
    names: tuple[str, ...],
    validate: Callable[[Indicators], None],
    *,
    require_all: bool = False,
    check_value: Callable[[str, float], None] | None = None,
    check_bounds: Callable[[Indicators], None] | None = None,
    references: Callable[[Problem], Mapping[str, float]] | None = None,
) -> None:
    """Register a problem family's signal names, checks and reference values.

    Parameters
    ----------
    names : tuple[str, ...]
        Nonempty collection of signal names owned by this family.
    validate : Callable[[Indicators], None]
        Check relationships between signals in a result that contains a family member.
        Raise an exception if a relationship fails.
    require_all : bool
        Require all family members whenever a result contains any of them.
    check_value : Callable[[str, float], None] or None
        Check one member's name and value before the general finiteness check.
    check_bounds : Callable[[Indicators], None] or None
        Check the family's error bounds after the general checks on supplied bounds.
    references : Callable[[Problem], Mapping[str, float]] or None
        Compute reference values by signal name from the problem's fixed inputs.
        Each value is a ceiling across interventions, independent of the budget.

    Raises
    ------
    ValueError
        If the names are missing or invalid, or another registration owns one of them.
    TypeError
        If a supplied check or reference function is not callable.
    """
    if isinstance(names, str) or not names or any(not isinstance(n, str) or not n for n in names):
        raise ValueError("a signal family needs nonempty string names")
    if not callable(validate) or any(
        check is not None and not callable(check) for check in (check_value, check_bounds)
    ):
        raise TypeError("signal family validators must be callable")
    if references is not None and not callable(references):
        raise TypeError("signal family references must be callable")
    owned = frozenset(names)
    with _registration_lock:
        overlap = owned.intersection(_signal_families)
        if overlap:
            raise ValueError(f"signals already owned by a family: {', '.join(sorted(overlap))}")
        family = _SignalFamily(owned, validate, require_all, check_value, check_bounds, references)
        _signal_families.update(dict.fromkeys(owned, family))


def _families_for(names: Iterable[str]) -> tuple[_SignalFamily, ...]:
    return tuple(dict.fromkeys(_signal_families[name] for name in names if name in _signal_families))


def signal_references(problem: Problem) -> Mapping[str, float]:
    """Collect each declared signal's reference from its registered family."""
    declared = set(problem.evaluator.provides)
    result = {}
    for family in _families_for(declared):
        if family.references is not None:
            ceilings = family.references(problem)
            for name in family.names.intersection(declared, ceilings):
                value = ceilings[name]
                if not math.isfinite(value):
                    raise ValueError(f"reference for {name!r} must be finite")
                result[name] = value
    return MappingProxyType(result)


def validate_indicators(result: Indicators, required: tuple[str, ...] = ()) -> Indicators:
    """Check signal values, units, metadata and the rules of their families.

    Parameters
    ----------
    result : Indicators
        Signals from one state, with the units and metadata supplied by the scorer.
    required : tuple[str, ...]
        Signal names that must occur in the result. A family can require further names.

    Returns
    -------
    Indicators
        The supplied result after it passes the checks.

    Raises
    ------
    ValueError
        If a required signal is missing, a name or unit is empty or invalid, or a
        value is nonfinite. The domain area must be finite and positive, the time
        finite and nonnegative, and the route a nonempty string. Each error bound
        must name a supplied signal and be finite and nonnegative.
    """
    missing = set(required) - result.values.keys()
    # Family identities and bounds use their own producer's recipe and metadata.
    # CombinedIndicators validates each constituent before forming its union.
    families = () if isinstance(result, CombinedIndicators) else _families_for(result.values)
    for family in families:
        if family.require_all:
            missing.update(family.names - result.values.keys())
    if missing:
        raise ValueError(f"missing indicators: {', '.join(sorted(missing))}")
    for name, value in result.values.items():
        try:
            if not isinstance(name, str) or not name:
                raise ValueError("indicator names must be nonempty strings")
            owner = _signal_families.get(name)
            if owner is not None and owner.check_value is not None:
                owner.check_value(name, value)
            finite = math.isfinite(value)
        except Exception as exc:
            # The checker can identify the signal without changing a caller's
            # exception type, message or traceback notes.
            exc.__dict__["_augurl_signal_name"] = name
            raise
        if not finite:
            raise ValueError(f"indicator {name!r} must be finite")
        if not isinstance(result.units.get(name), str) or not result.units[name]:
            raise ValueError(f"missing units for indicator {name!r}")
    if not math.isfinite(result.domain_area) or result.domain_area <= 0:
        raise ValueError("domain area must be finite and positive")
    if not math.isfinite(result.seconds) or result.seconds < 0:
        raise ValueError("seconds must be finite and nonnegative")
    if not isinstance(result.route, str) or not result.route:
        raise ValueError("route must be a nonempty string")
    for family in families:
        family.validate(result)
    for name, bound in getattr(result, "error_bounds", {}).items():
        if name not in result.values or not math.isfinite(bound) or bound < 0:
            raise ValueError("error bounds must name supplied indicators and be finite and nonnegative")
    for family in families:
        if family.check_bounds is not None:
            family.check_bounds(result)
    return result


class Evaluator(Protocol):
    """Protocol for a scorer that measures the state of a plan.

    Supply a short `name` and the signal names in `provides`. Implement
    `prepare`, `evaluate` and `close`. To require particular grid layers,
    declare their names in `required_layers`. The problem checks for those
    layers before preparing any scorer.
    """

    # Consumers only read these attributes. A nominal subclass can still set
    # ordinary instance attributes without inheriting a read-only descriptor.
    if TYPE_CHECKING:

        @property
        def name(self) -> str:
            """Short name that identifies this scorer within a problem."""
            ...

        @property
        def provides(self) -> tuple[str, ...]:
            """Names of the signals this scorer returns for every state."""
            ...

    def prepare(self, problem) -> None:
        """Set up the scorer before the problem measures its empty plan.

        Parameters
        ----------
        problem : Problem
            Problem whose fixed inputs the scorer can use for all its measurements.
        """
        ...

    def evaluate(self, state: RenderedState) -> Indicators:
        """Measure every declared signal on the supplied state.

        Parameters
        ----------
        state : RenderedState
            Landscape and protection after the plan's choices have been applied.

        Returns
        -------
        Indicators
            Absolute signal values, their units and the domain area of this state.
        """
        ...

    def close(self) -> None:
        """Release the scorer's resources, even if preparation never ran."""
        ...


class ConfiguredEvaluator(Evaluator, Protocol):
    """Protocol for a scorer whose results can be reused under the same settings.

    Provide the members of `Evaluator` and a `settings` mapping. The problem
    can reuse the whole signal record. Include every setting that can affect
    the measurements or their metadata, including units, recipe and error bounds.
    """

    if TYPE_CHECKING:

        @property
        def settings(self) -> Mapping[str, Hashable]:
            """Settings that affect the signal record, with string keys and hashable values."""
            ...


class IncrementalEvaluator(ConfiguredEvaluator, Protocol):
    """Protocol for a scorer that can update its signals after one more choice.

    Provide the members of `ConfiguredEvaluator` and implement `evaluate_addition`
    so that the updated signals agree with a full measurement of the new state.
    """

    def evaluate_addition(self, before: RenderedState, previous: Indicators, after: RenderedState) -> Indicators:
        """Update the previous signals for a plan with one added choice.

        Parameters
        ----------
        before : RenderedState
            State of the plan before adding the choice.
        previous : Indicators
            This scorer's result for `before` under the same settings.
        after : RenderedState
            State of the same problem after adding the choice.

        Returns
        -------
        Indicators
            Absolute measurements of `after`, including every declared signal.
        """
        ...


class AffectedActionsEvaluator(Evaluator, Protocol):
    """Protocol for a scorer that identifies choices whose gains may change.

    Provide the members of `Evaluator` and implement `affected_actions` to tell
    greedy search which gains it must measure again after a choice.
    """

    def affected_actions(self, problem: Problem, chosen: Action, remaining: tuple[Action, ...]) -> Iterable[Action]:
        """Identify remaining choices whose gains may have changed.

        Parameters
        ----------
        problem : Problem
            Planning problem that uses this scorer.
        chosen : Action
            Intervention name and unit identifier just added to the plan.
        remaining : tuple[Action, ...]
            Choices whose previously measured gains are under consideration.

        Returns
        -------
        Iterable[Action]
            Choices from `remaining` whose gains need to be measured again.
            Include a choice whenever its gain might have changed.
        """
        ...


EVALUATORS: dict[str, type[Evaluator]] = {}
"""Scorer classes keyed by the short names used to select them."""
