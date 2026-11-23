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
    """Absolute measurements and the small record needed to interpret them.

    ``error_bounds`` bounds each named indicator's underestimate from a cutoff,
    in that indicator's units. Zero means exact; an absent entry makes no claim.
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
    """Register checks and optional reference ceilings for this family's signals.

    Set ``require_all`` when the signals must occur together. Per-value checks
    precede result identities. Bounds checks follow validation of supplied
    bounds. The references callback uses the problem's fixed inputs to give
    ceilings over all possible interventions, independent of its budget.
    Import the family's registration module from its producers.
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
    """Check the result, including the rules of each family it represents."""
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
    """Declare the grid layers used by this producer in ``required_layers``.

    This optional collection defaults to no layers. Problem checks each named layer
    before it prepares any producer.
    """

    # Consumers only read these attributes. A nominal subclass can still set
    # ordinary instance attributes without inheriting a read-only descriptor.
    if TYPE_CHECKING:

        @property
        def name(self) -> str: ...

        @property
        def provides(self) -> tuple[str, ...]: ...

    def prepare(self, problem) -> None: ...

    def evaluate(self, state: RenderedState) -> Indicators: ...

    def close(self) -> None:
        """Release resources, including when the producer was never prepared."""
        ...


class ConfiguredEvaluator(Evaluator, Protocol):
    """A producer exposes its score-affecting settings for caching or one-choice updates."""

    if TYPE_CHECKING:

        @property
        def settings(self) -> Mapping[str, Hashable]: ...


class IncrementalEvaluator(ConfiguredEvaluator, Protocol):
    """Optional one-choice update, using this evaluator's previous result.

    The problem supplies states from the same problem and settings, with exactly
    one choice added. Offer this method when updating can cost less than a full
    evaluation and returns the same checked indicators.
    """

    def evaluate_addition(self, before: RenderedState, previous: Indicators, after: RenderedState) -> Indicators: ...


class AffectedActionsEvaluator(Evaluator, Protocol):
    """Offer this hook when a producer can identify which remaining gains may change."""

    def affected_actions(self, problem: Problem, chosen: Action, remaining: tuple[Action, ...]) -> Iterable[Action]: ...


EVALUATORS: dict[str, type[Evaluator]] = {}
