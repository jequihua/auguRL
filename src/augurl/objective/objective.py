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
    """One signed, weighted contribution to an objective.

    Attributes
    ----------
    name : str
        Nonempty name of the signal or budget account that supplies the value.
    weight : float
        Finite, nonnegative multiplier for the scaled value. The default is one.
    direction : str
        `"maximise"` adds the contribution and `"minimise"` subtracts it.
    scale : float
        Finite, positive divisor expressed in the units of the source value.
        The default is one.
    source : str
        `"indicator"` reads a signal from the scorer. `"account"` reads
        the amount left in a budget account.
    """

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
    """The contract for an objective that assigns one value to a plan.

    Declare the required signals and accounts, evaluate them with larger
    values preferred, and report the static reward scale if one exists.
    Supply linear terms only when their signed, scaled sum describes the
    objective exactly, including in subclasses that override `evaluate`.
    """

    @property
    def required_indicators(self) -> Collection[str]:
        """Names of the signals the scorer must provide."""
        ...

    @property
    def required_accounts(self) -> Collection[str]:
        """Names of the budget accounts whose balances the objective reads."""
        ...

    @property
    def linear_terms(self) -> tuple[Term, ...] | None:
        """Terms whose sum gives the objective, or `None` if undeclared."""
        ...

    def evaluate(self, indicators: Indicators, balances: Mapping[str, int | float]) -> float:
        """Compute the objective value for one plan.

        Parameters
        ----------
        indicators : Indicators
            Signals measured for the plan, in each signal's units.
        balances : Mapping[str, int | float]
            Amount left in each budget account, in that account's units.

        Returns
        -------
        float
            Value of the objective. A larger value denotes a preferred plan.
        """
        ...

    def static_scale(self, references: Mapping[str, float]) -> float | None:
        """Give the fixed reward scale for a problem.

        Parameters
        ----------
        references : Mapping[str, float]
            Reference values supplied by signal families, keyed by signal
            name and expressed in each signal's units.

        Returns
        -------
        float or None
            Divisor for changes in the objective, or `None` when the
            objective has no static reward scale for these references.
        """
        ...


@dataclass(frozen=True)
class Objective:
    """A signed, weighted sum of signal values and remaining account balances.

    Attributes
    ----------
    connectivity : str
        `"PC"` (default) or `"EC"`. This signal supplies the default term
        and selects the reference value for the static reward scale, even
        when explicit terms are supplied.
    terms : tuple of Term
        Contributions to the objective, in summation order. Passing `None`
        creates a single term for the selected connectivity signal. An
        explicit tuple must contain at least one term.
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
        """Signal names read by signal terms, in term order."""
        assert self.terms is not None
        return tuple(term.name for term in self.terms if term.source == "indicator")

    @property
    def required_accounts(self) -> tuple[str, ...]:
        """Budget account names read by account terms, in term order."""
        assert self.terms is not None
        return tuple(term.name for term in self.terms if term.source == "account")

    @property
    def linear_terms(self) -> tuple[Term, ...] | None:
        """Terms that give the objective's signed, scaled sum."""
        return self.terms

    def evaluate(self, indicators: Indicators, balances: Mapping[str, int | float]) -> float:
        """Combine a plan's signal values and account balances.

        Parameters
        ----------
        indicators : Indicators
            Measured signals, including a finite value for every signal term.
        balances : Mapping[str, int | float]
            Amount left in each account, including a finite balance for every
            account term.

        Returns
        -------
        float
            Sum of the term values, each divided by its scale, multiplied by
            its weight and signed according to its direction.
        """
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
        """Look up the reward scale for the selected connectivity signal.

        Parameters
        ----------
        references : Mapping[str, float]
            Signal reference values by name, in each signal's units.

        Returns
        -------
        float or None
            Reference value for `connectivity`, or `None` if it is absent.
        """
        return references.get(self.connectivity)
