"""Evaluate named objectives on a scored plan and rescale their outcomes."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from augurl.evaluate.base import Indicators
    from augurl.problem import Problem, Score
    from augurl.solve.baselines import SolveResult

    from .objective import ObjectiveProtocol


@dataclass(frozen=True)
class Criteria:
    """Named objectives in the order of a plan's outcome.

    Parameters
    ----------
    criteria : Mapping[str, ObjectiveProtocol] or sequence of pairs
        At least two name and objective pairs, in outcome order. Each name
        must be a unique, nonempty string.

    Attributes
    ----------
    names : tuple of str
        Names of the criteria in the supplied order.
    objectives : tuple of ObjectiveProtocol
        Objective for each name in the same order.
    """

    names: tuple[str, ...]
    objectives: tuple[ObjectiveProtocol, ...]

    def __init__(self, criteria: Mapping[str, ObjectiveProtocol] | Sequence[tuple[str, ObjectiveProtocol]]):
        pairs = tuple(criteria.items() if isinstance(criteria, Mapping) else criteria)
        names = tuple(name for name, _ in pairs)
        if len(names) < 2:
            raise ValueError("at least two criteria are required")
        if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
            raise ValueError("criterion names must be unique nonempty strings")
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "objectives", tuple(objective for _, objective in pairs))

    def __len__(self) -> int:
        return len(self.names)

    @property
    def required_indicators(self) -> tuple[str, ...]:
        """Signal names needed by the criteria, in order of first occurrence."""
        return tuple(dict.fromkeys(name for objective in self.objectives for name in objective.required_indicators))

    @property
    def required_accounts(self) -> tuple[str, ...]:
        """Account names needed by the criteria, in order of first occurrence."""
        return tuple(dict.fromkeys(name for objective in self.objectives for name in objective.required_accounts))

    def outcome(self, indicators: Indicators, balances: Mapping[str, int | float]) -> tuple[float, ...]:
        """Evaluate all criteria on the same signals and balances.

        Parameters
        ----------
        indicators : Indicators
            Signals measured for the plan, in each signal's units.
        balances : Mapping[str, int | float]
            Amount left in each budget account, in that account's units.

        Returns
        -------
        tuple of float
            One finite value per criterion, in criterion order and units.
        """
        values = tuple(float(objective.evaluate(indicators, balances)) for objective in self.objectives)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("criterion outcomes must be finite")
        return values

    def of(self, score: Score) -> tuple[float, ...]:
        """Evaluate the criteria using a scored plan's signals and balances.

        Parameters
        ----------
        score : Score
            Score that supplies the plan's measured signals and remaining balances.

        Returns
        -------
        tuple of float
            One finite value per criterion, in criterion order and units.
        """
        return self.outcome(score.indicators, score.state.balances)


def _anchor_values(values: Sequence[float]) -> tuple[float, ...]:
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
        raise ValueError("anchors must be finite numbers")
    try:
        numbers = tuple(map(float, values))
    except OverflowError as exc:
        raise ValueError("anchors must be finite numbers") from exc
    if not all(math.isfinite(value) for value in numbers):
        raise ValueError("anchors must be finite numbers")
    return numbers


@dataclass(frozen=True)
class Anchors:
    """Fixed low and high values that define a unitless gain for each criterion.

    Parameters
    ----------
    low : sequence of float
        At least two finite values, one per criterion in its own units.
        A low anchor corresponds to zero gain.
    high : sequence of float
        One finite value above each corresponding low anchor, in the same
        units. A high anchor corresponds to a gain of one.
    """

    low: tuple[float, ...]
    high: tuple[float, ...]

    def __init__(self, low: Sequence[float], high: Sequence[float]):
        if len(low) != len(high) or len(low) < 2:
            raise ValueError("anchor vectors need equal lengths of at least two")
        lower, upper = _anchor_values(low), _anchor_values(high)
        if any(hi <= lo for lo, hi in zip(lower, upper, strict=True)):
            raise ValueError("each high anchor must exceed its low anchor")
        object.__setattr__(self, "low", lower)
        object.__setattr__(self, "high", upper)

    def gains(self, outcome: Sequence[float]) -> tuple[float, ...]:
        """Express each outcome value as a gain relative to its anchors.

        Parameters
        ----------
        outcome : sequence of float
            One value per anchor pair, in the units and order of the criteria.

        Returns
        -------
        tuple of float
            Unitless gains. Values below the low anchor give negative gains
            and values above the high anchor give gains above one.
        """
        return tuple((v - lo) / (hi - lo) for v, lo, hi in zip(outcome, self.low, self.high, strict=True))

    def values(self, gains: Sequence[float]) -> tuple[float, ...]:
        """Convert gains back to the units of each criterion.

        Parameters
        ----------
        gains : sequence of float
            One unitless gain per anchor pair, in criterion order.

        Returns
        -------
        tuple of float
            Each low anchor plus the gain times the distance to its high anchor.
        """
        return tuple(lo + g * (hi - lo) for g, lo, hi in zip(gains, self.low, self.high, strict=True))


def anchors_for(problem: Problem, criteria: Criteria, high: Sequence[float]) -> Anchors:
    """Build anchors with the empty plan's outcome at the low end.

    Parameters
    ----------
    problem : Problem
        Planning problem that supplies the score of its empty plan.
    criteria : Criteria
        Objectives that give the low anchor values and define their order.
    high : sequence of float
        One finite high anchor per criterion, in that criterion's units.

    Returns
    -------
    Anchors
        The empty plan's outcome paired with the supplied high anchors.

    Raises
    ------
    ValueError
        A high anchor is invalid, the number of anchors differs from the
        number of criteria, or a high anchor fails to exceed its low anchor.
    """
    low = criteria.of(problem.initial_score)
    upper = _anchor_values(high)
    for name, lo, hi in zip(criteria.names, low, upper, strict=True):
        if hi <= lo:
            raise ValueError(f"high anchor for {name!r} must exceed its low anchor")
    return Anchors(low, upper)


def best_alone(
    build: Callable[[ObjectiveProtocol], Problem], criteria: Criteria, solve: Callable[[Problem], SolveResult]
) -> tuple[float, ...]:
    """Solve once per criterion and take its value from the plan found for it.

    Parameters
    ----------
    build : Callable[[ObjectiveProtocol], Problem]
        Create a problem with the supplied criterion as its objective. Each
        problem must provide the signals and accounts needed by all criteria.
    criteria : Criteria
        Objectives to solve for, in outcome order.
    solve : Callable[[Problem], SolveResult]
        Find a plan for the supplied problem and return its score as part of
        the solver result. The problem is closed after use.

    Returns
    -------
    tuple of float
        One value per criterion in its own units. Each comes from that
        criterion's run of the solver.
    """
    values = []
    for index, objective in enumerate(criteria.objectives):
        problem = build(objective)
        try:
            values.append(criteria.of(solve(problem).score)[index])
        except BaseException as evaluation_error:
            try:
                problem.close()
            except BaseException as cleanup_error:
                evaluation_error.add_note(f"closing the problem also failed: {cleanup_error!r}")
            raise
        problem.close()
    return tuple(values)
