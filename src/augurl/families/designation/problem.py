"""Designation problems built from unit-by-feature tables."""

from collections.abc import Mapping

import numpy as np

from augurl.core import Budget, Landscape, Protect, Units
from augurl.core.units import as_id
from augurl.problem import Problem

from .habitat import HabitatEvaluator
from .shortfall import ShortfallObjective


def designation_problem(
    amounts,
    costs,
    targets: Mapping[str, float],
    weights: Mapping[str, float],
    budget: float,
    *,
    initially_protected=(),
    excluded=(),
) -> Problem:
    """Build a protection problem from habitat amounts, targets and acquisition costs.

    Parameters
    ----------
    amounts : array_like
        Nonnegative finite habitat amounts, with one row per unit and one
        column per feature in the iteration order of `targets`. Row indices
        starting at zero are the unit IDs.
    costs : array_like
        Acquisition costs in money units, one per row.
    targets : Mapping[str, float]
        Nonnegative target for each feature, in the units of its amounts.
    weights : Mapping[str, float]
        Nonnegative weights for the same feature labels. If any target is
        positive, at least one positive target must have a positive weight.
    budget : float
        Money available for new acquisitions.
    initially_protected : Iterable[int], optional
        Unit IDs whose amounts already count without a charge.
    excluded : Iterable[int], optional
        Unit IDs that cannot be acquired. Existing protection on them still counts.

    Returns
    -------
    Problem
        Protection choices on a one-row grid, scored by negative weighted
        shortfall. The habitat signal for each feature is `habitat:<feature>`.
    """
    objective = ShortfallObjective(targets, weights)
    evaluator = HabitatEvaluator(amounts, tuple(objective.targets), frozenset(initially_protected))
    shape = (1, len(evaluator.amounts))
    units = Units(shape, attributes={"cost": np.asarray(costs)})
    excluded = frozenset(as_id(i) for i in excluded)
    for unit_id in evaluator.initially_protected | excluded:
        units.index(unit_id)
    assert units.ids is not None
    eligible = frozenset(units.ids) - evaluator.initially_protected - excluded
    return Problem(
        Landscape(shape, 1.0, {}),
        units,
        {"protect": Protect(eligible, costs={"money": "cost"})},
        Budget({"money": budget}),
        evaluator,
        objective=objective,
    )


def toy_designation_problem(seed: int, n_units: int = 40, n_features: int = 10) -> Problem:
    """Generate a repeatable protection problem with synthetic habitat amounts.

    Parameters
    ----------
    seed : int
        Seed for the random generator that draws habitat amounts and costs.
    n_units : int, optional
        Positive number of units in the amounts table.
    n_features : int, optional
        Positive number of habitat features.

    Returns
    -------
    Problem
        Problem with equally weighted targets of 30 per cent of each
        feature's total amount. The budget is 7 per cent of total unit costs.

    Raises
    ------
    ValueError
        A unit or feature count is not a positive integer.
    """
    if as_id(n_units) == 0 or as_id(n_features) == 0:
        raise ValueError("the toy instance needs positive unit and feature counts")
    rng = np.random.default_rng(seed)
    amounts = rng.gamma(0.6, 1.0, size=(n_units, n_features)) * (rng.random((n_units, n_features)) < 0.35)
    amounts[0, amounts.sum(axis=0) == 0] = 0.1
    costs = rng.integers(1, 6, size=n_units).astype(float)
    targets = dict(zip((f"feature_{i}" for i in range(n_features)), 0.3 * amounts.sum(axis=0), strict=True))
    return designation_problem(amounts, costs, targets, dict.fromkeys(targets, 1.0), 0.07 * costs.sum())
