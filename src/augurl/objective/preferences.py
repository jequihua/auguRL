"""Rank plans by weighted gains, aspiration levels, or floors in outcome units."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .criteria import Anchors, Criteria

if TYPE_CHECKING:
    from augurl.evaluate.base import Indicators


def _number(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("preference parameters must be finite numbers")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError("preference parameters must be finite numbers") from exc
    if not math.isfinite(number):
        raise ValueError("preference parameters must be finite numbers")
    return number


def _vector(values: Sequence[float]) -> tuple[float, ...]:
    if len(values) < 2:
        raise ValueError("a preference needs at least two entries")
    return tuple(_number(value) for value in values)


@dataclass(frozen=True)
class Weights:
    """A preference that averages gains with weights summing to one.

    Parameters
    ----------
    weights : sequence of float
        At least two finite, nonnegative weights in criterion order, with a
        finite positive sum. Each stored weight is its share of that sum.
    """

    weights: tuple[float, ...]

    def __init__(self, weights: Sequence[float]):
        values = _vector(weights)
        total = sum(values)
        if min(values) < 0 or total == 0 or not math.isfinite(total):
            raise ValueError("weights must be nonnegative with a finite positive sum")
        object.__setattr__(self, "weights", tuple(w / total for w in values))

    def value(self, outcome: Sequence[float], anchors: Anchors) -> float:
        """Compute the weighted mean of a plan's gains.

        Parameters
        ----------
        outcome : sequence of float
            One value per weight, in each criterion's units.
        anchors : Anchors
            Low and high values for the same criteria in the same order.

        Returns
        -------
        float
            Weighted sum of the unitless gains, using the stored weights.
        """
        if not len(outcome) == len(anchors.low) == len(self.weights):
            raise ValueError("outcome, anchors and weights must have the same length")
        return sum(w * gain for w, gain in zip(self.weights, anchors.gains(outcome), strict=True))


@dataclass(frozen=True)
class Aspirations:
    """A preference based on the margins between outcomes and desired levels.

    Parameters
    ----------
    levels : sequence of float
        At least two finite desired levels, in criterion order and units.
    weights : sequence of float or None
        Positive finite multiplier for each margin. With `None`, each
        multiplier is one.
    rho : float
        Finite, nonnegative multiplier for the sum of the weighted margins.
        Zero uses the smallest weighted margin alone.
    """

    levels: tuple[float, ...]
    weights: tuple[float, ...]
    rho: float

    def __init__(self, levels: Sequence[float], weights: Sequence[float] | None = None, rho: float = 0.05):
        targets = _vector(levels)
        factors = (1.0,) * len(targets) if weights is None else _vector(weights)
        if len(factors) != len(targets) or min(factors) <= 0:
            raise ValueError("each level needs one positive weight")
        rho = _number(rho)
        if rho < 0:
            raise ValueError("rho must be nonnegative")
        object.__setattr__(self, "levels", targets)
        object.__setattr__(self, "weights", factors)
        object.__setattr__(self, "rho", rho)

    def value(self, outcome: Sequence[float], anchors: Anchors) -> float:
        """Combine the smallest weighted margin with the sum of all margins.

        Parameters
        ----------
        outcome : sequence of float
            One value per desired level, in that criterion's units.
        anchors : Anchors
            Low and high values for each criterion, in outcome order.

        Returns
        -------
        float
            The smallest weighted margin plus `rho` times their sum. Each
            margin is the outcome minus its desired level, divided by its
            anchor range and multiplied by its weight.
        """
        if not len(outcome) == len(anchors.low) == len(self.levels):
            raise ValueError("outcome, anchors and levels must have the same length")
        margins = [
            w * (v - level) / (hi - lo)
            for w, v, level, lo, hi in zip(self.weights, outcome, self.levels, anchors.low, anchors.high, strict=True)
        ]
        return min(margins) + self.rho * sum(margins)


@dataclass(frozen=True)
class Floors:
    """A preference that deducts a penalty when a plan misses any floor.

    Parameters
    ----------
    floors : Sequence[float | None]
        At least two entries in criterion order, with at least one finite
        lower bound in its criterion's units. Use `None` for no bound.
    then : Weights or Aspirations or Floors
        Preference that gives the value before this penalty. It must use
        the same number of criteria.
    penalty : float
        Finite, positive cost of missing a floor. The deduction grows with
        the total shortfall measured in anchor ranges.
    """

    floors: tuple[float | None, ...]
    then: Weights | Aspirations | Floors
    penalty: float

    def __init__(self, floors: Sequence[float | None], then: Weights | Aspirations | Floors, penalty: float = 10.0):
        bounds = tuple(None if floor is None else _number(floor) for floor in floors)
        if len(bounds) < 2 or all(floor is None for floor in bounds):
            raise ValueError("floors need at least two entries and one numeric bound")
        if not isinstance(then, (Weights, Aspirations, Floors)):
            raise ValueError("then must be a preference")
        if len(bounds) != len(then.floors if isinstance(then, Floors) else then.weights):
            raise ValueError("then and floors must have the same number of criteria")
        penalty = _number(penalty)
        if penalty <= 0:
            raise ValueError("penalty must be positive")
        object.__setattr__(self, "floors", bounds)
        object.__setattr__(self, "then", then)
        object.__setattr__(self, "penalty", penalty)

    def meets(self, outcome: Sequence[float]) -> bool:
        """Check whether an outcome meets every stated floor.

        Parameters
        ----------
        outcome : sequence of float
            One value per entry in `floors`, in the same order and units.

        Returns
        -------
        bool
            True when each bounded criterion equals or exceeds its floor.
        """
        if len(outcome) != len(self.floors):
            raise ValueError("the outcome must have one value per floor")
        return all(floor is None or v >= floor for floor, v in zip(self.floors, outcome, strict=True))

    def value(self, outcome: Sequence[float], anchors: Anchors) -> float:
        """Score an outcome and deduct the penalty when any floor is missed.

        Parameters
        ----------
        outcome : sequence of float
            One value per entry in `floors`, in the same order and units.
        anchors : Anchors
            Low and high values for each criterion, in outcome order.

        Returns
        -------
        float
            The value from `then` when all floors are met. Otherwise deduct
            `penalty * (1 + shortfall)` from that value. Each missed floor
            adds its shortfall divided by its anchor range to the total.
        """
        if not len(outcome) == len(anchors.low) == len(self.floors):
            raise ValueError("outcome, anchors and floors must have the same length")
        value = self.then.value(outcome, anchors)
        if self.meets(outcome):
            return value
        shortfall = sum(
            max(0.0, floor - v) / (hi - lo)
            for floor, v, lo, hi in zip(self.floors, outcome, anchors.low, anchors.high, strict=True)
            if floor is not None
        )
        return value - self.penalty * (1.0 + shortfall)


@dataclass(frozen=True)
class PreferenceObjective:
    """A planning objective that scores a plan's outcome with a preference.

    Attributes
    ----------
    criteria : Criteria
        Named objectives that produce the outcome in criterion order.
    anchors : Anchors
        Low and high values for the same criteria, in the same order and units.
    preference : Weights or Aspirations or Floors
        Rule that turns the outcome and its anchors into a single value.
    """

    criteria: Criteria
    anchors: Anchors
    preference: Weights | Aspirations | Floors

    def __post_init__(self):
        if len(self.criteria) != len(self.anchors.low):
            raise ValueError("criteria and anchors must have the same length")
        self.preference.value(self.anchors.low, self.anchors)

    @property
    def required_indicators(self) -> tuple[str, ...]:
        """Signal names needed by the criteria, in order of first occurrence."""
        return self.criteria.required_indicators

    @property
    def required_accounts(self) -> tuple[str, ...]:
        """Account names needed by the criteria, in order of first occurrence."""
        return self.criteria.required_accounts

    @property
    def linear_terms(self) -> None:
        """The value `None`, since this objective declares no linear terms."""
        return None

    def static_scale(self, references: Mapping[str, float]) -> float:
        """Return the fixed reward scale of one.

        Parameters
        ----------
        references : Mapping[str, float]
            Signal reference values. This preference uses a scale of one for
            any set of references.

        Returns
        -------
        float
            One, so using this scale gives a reward equal to the change
            in preference value.
        """
        return 1.0

    def evaluate(self, indicators: Indicators, balances: Mapping[str, int | float]) -> float:
        """Evaluate the criteria and apply the preference to the outcome.

        Parameters
        ----------
        indicators : Indicators
            Signals measured for the plan, in each signal's units.
        balances : Mapping[str, int | float]
            Amount left in each budget account, in that account's units.

        Returns
        -------
        float
            The preference value for the plan's outcome and the fixed anchors.
        """
        return self.preference.value(self.criteria.outcome(indicators, balances), self.anchors)
