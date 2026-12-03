"""Pareto fronts and measures for outcomes whose criteria are all maximized."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from augurl.objective import Anchors, Aspirations, Floors, Weights


def _vectors(vectors: Iterable[Sequence[float]], dimensions: int | None = None) -> list[tuple[float, ...]]:
    points = []
    for vector in vectors:
        point = tuple(vector)
        if dimensions is None:
            dimensions = len(point)
        if len(point) != dimensions:
            raise ValueError("outcome vectors must have equal lengths")
        if not all(math.isfinite(value) for value in point):
            raise ValueError("outcomes must be finite")
        points.append(point)
    return points


def _at_least(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return all(x >= y for x, y in zip(a, b, strict=True))


def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    """Check whether the first outcome dominates the second.

    Parameters
    ----------
    a : sequence of float
        First outcome, with finite values for criteria to maximise.
    b : sequence of float
        Second outcome in the same criterion order and units.

    Returns
    -------
    bool
        True when the first outcome is at least as large in every criterion
        and larger in at least one.
    """
    left, right = _vectors((a, b))
    return left != right and _at_least(left, right)


def _front_indices(points: list[tuple[float, ...]]) -> list[int]:
    return [
        i for i, point in enumerate(points) if not any(other != point and _at_least(other, point) for other in points)
    ]


def front(vectors: Iterable[Sequence[float]]) -> list[int]:
    """Find the indices of nondominated outcomes.

    Parameters
    ----------
    vectors : iterable of sequences of float
        Finite outcomes of equal length, in common criterion order. Larger
        values are better for each criterion.

    Returns
    -------
    list of int
        Zero-based input indices in their original order. Equal
        nondominated outcomes each retain their index.
    """
    return _front_indices(_vectors(vectors))


def _area(points: list[tuple[float, ...]], reference: Sequence[float]) -> float:
    # Sweep from right to left. Each rise adds a disjoint horizontal strip.
    height = reference[1]
    area = 0.0
    for point in sorted(points, reverse=True):
        x, y = point[:2]
        if y > height:
            area += (x - reference[0]) * (y - height)
            height = y
    return area


def hypervolume(vectors: Iterable[Sequence[float]], reference: Sequence[float]) -> float:
    """Measure the area or volume covered above a reference outcome.

    Parameters
    ----------
    vectors : iterable of sequences of float
        Finite outcomes in the reference's criterion order and units.
        Each criterion is maximised.
    reference : sequence of float
        Two or three finite lower bounds that form the common corner of
        the boxes. Only outcomes above every bound contribute.

    Returns
    -------
    float
        Area or volume of the union of those boxes, in the product of the
        criterion units. An empty union measures zero.

    Raises
    ------
    ValueError
        The reference has neither two nor three criteria, an outcome has
        a different length, or a coordinate is non-finite.
    """
    if len(reference) not in (2, 3):
        raise ValueError("hypervolume requires two or three criteria")
    (origin,) = _vectors((reference,))
    points = [
        point for point in _vectors(vectors, len(origin)) if all(x > low for x, low in zip(point, origin, strict=True))
    ]
    if len(origin) == 2:
        return _area(points, origin)
    bottom = origin[2]
    volume = 0.0
    for top in sorted({p[2] for p in points}):
        footprint = _area([p for p in points if p[2] >= top], origin)
        volume += (top - bottom) * footprint
        bottom = top
    return volume


def supported(vectors: Iterable[Sequence[float]]) -> list[int]:
    """Find the supported outcomes on a two-criterion front.

    Parameters
    ----------
    vectors : iterable of pairs of float
        Finite outcomes for two criteria to maximise.

    Returns
    -------
    list of int
        Input indices in order for nondominated outcomes on or above every
        line segment between outcomes spanning their first coordinate.
        Equal supported outcomes keep all their indices.
    """
    points = _vectors(vectors, 2)
    result = []
    for i in _front_indices(points):
        x, y = points[i]
        below = any(
            (bx - ax) * (y - ay) - (by - ay) * (x - ax) < 0
            for ax, ay in points
            if ax < x
            for bx, by in points
            if x < bx
        )
        if not below:
            result.append(i)
    return result


def reached_share(found: Iterable[Sequence[float]], exact: Sequence[Sequence[float]]) -> float:
    """Measure how much of an exact front the found outcomes reach.

    Parameters
    ----------
    found : iterable of sequences of float
        Finite outcomes from the search, in the same criterion order as the
        exact outcomes. Larger values are better for each criterion.
    exact : sequence of sequences of float
        Nonempty exact front to use as the target.

    Returns
    -------
    float
        Fraction of distinct target outcomes for which a found outcome
        matches or exceeds every coordinate.

    Raises
    ------
    ValueError
        The exact front is empty, dimensions disagree or a coordinate
        is non-finite.
    """
    if len(exact) == 0:
        raise ValueError("the exact front must contain an outcome")
    targets = set(_vectors(exact))
    points = _vectors(found, len(exact[0]))
    return sum(any(_at_least(point, target) for point in points) for target in targets) / len(targets)


def regret(
    preference: Weights | Aspirations | Floors,
    anchors: Anchors,
    found: Sequence[Sequence[float]],
    exact: Sequence[Sequence[float]],
) -> float:
    """Subtract the best found preference value from the best exact value.

    Parameters
    ----------
    preference : Weights or Aspirations or Floors
        Preference used to value both sets of outcomes.
    anchors : Anchors
        Common anchors for the preference, in criterion order.
    found : sequence of sequences of float
        Outcomes found by the search, in criterion order and units.
    exact : sequence of sequences of float
        Nonempty reference set of exact outcomes in the same order and units.

    Returns
    -------
    float
        Difference in preference value, or positive infinity when the found
        set is empty.

    Raises
    ------
    ValueError
        The exact reference set is empty.
    """
    if len(exact) == 0:
        raise ValueError("the exact front must contain an outcome")
    if len(found) == 0:
        return math.inf
    return max(preference.value(v, anchors) for v in exact) - max(preference.value(v, anchors) for v in found)
