"""A weighted objective with fixed term scales and a static connectivity scale."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from augurl.evaluate.base import Indicators


@dataclass(frozen=True)
class Term:
    name: str
    weight: float = 1.0
    direction: str = "maximise"
    scale: float = 1.0
    source: str = "indicator"

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("term name must be a nonempty string")
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("term weight must be finite and nonnegative")
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("term scale must be finite and positive")
        if self.direction not in ("maximise", "minimise"):
            raise ValueError("term direction must be maximise or minimise")
        if self.source not in ("indicator", "account"):
            raise ValueError("term source must be indicator or account")


class ObjectiveProtocol(Protocol):
    """The inputs, value and fixed reward scale of a planning objective.

    Expose linear_terms only when they exactly describe the value. A subclass
    of Objective that changes the sum must override linear_terms accordingly.
    """

    @property
    def required_indicators(self) -> Collection[str]: ...

    @property
    def required_accounts(self) -> Collection[str]: ...

    @property
    def linear_terms(self) -> tuple[Term, ...] | None: ...

    def evaluate(self, indicators: Indicators, balances: Mapping[str, int | float]) -> float: ...

    def static_scale(self, references: Mapping[str, float]) -> float | None: ...


@dataclass(frozen=True)
class Objective:
    """Maximise the signed, weighted sum of value / term.scale.

    Objective() uses PC and Objective("EC") uses EC. Explicit terms replace
    that default sum; connectivity still names the basis of the separate
    per-landscape reward scale. Neither kind of scale adapts to a plan.
    """

    connectivity: str = "PC"
    terms: tuple[Term, ...] | None = None

    def __post_init__(self):
        if self.connectivity not in ("PC", "EC"):
            raise ValueError("connectivity objective must select PC or EC")
        terms = (Term(self.connectivity),) if self.terms is None else tuple(self.terms)
        if not terms or any(not isinstance(term, Term) for term in terms):
            raise ValueError("objective needs at least one Term")
        object.__setattr__(self, "terms", terms)

    @property
    def required_indicators(self) -> tuple[str, ...]:
        assert self.terms is not None
        return tuple(term.name for term in self.terms if term.source == "indicator")

    @property
    def required_accounts(self) -> tuple[str, ...]:
        assert self.terms is not None
        return tuple(term.name for term in self.terms if term.source == "account")

    @property
    def linear_terms(self) -> tuple[Term, ...] | None:
        return self.terms

    def evaluate(self, indicators: Indicators, balances: Mapping[str, int | float]) -> float:
        assert self.terms is not None
        total = 0.0
        for term in self.terms:
            values = indicators.values if term.source == "indicator" else balances
            if term.name not in values:
                raise ValueError(f"missing {term.source}: {term.name}")
            value = values[term.name]
            if not math.isfinite(value):
                raise ValueError(f"objective value {term.name!r} must be finite")
            sign = 1 if term.direction == "maximise" else -1
            total += sign * term.weight * (value / term.scale)
        if not math.isfinite(total):
            raise ValueError("objective must be finite")
        return total

    def static_scale(self, references: Mapping[str, float]) -> float | None:
        return references.get(self.connectivity)
