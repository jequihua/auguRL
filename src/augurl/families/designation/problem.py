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
    """Rows are unit IDs 0..n-1; columns follow the target mapping's order.

    Costs and the budget describe new acquisitions only. Initially protected
    units contribute amounts without a charge or an available action. Excluded
    units cannot be selected; any existing protection on them still counts.
    The one-row grid is only a carrier for the ordinary core planning API.
    Credited indicators are named ``habitat:<feature>``; targets and weights
    retain the input feature labels.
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
    """Port of evidence/rllib_v3/v3_common.py's make_instance generator.

    No evidence module or RL dependency is imported. Feature weights are one;
    the original generator's draw order, targets and budget are preserved.
    """
    if as_id(n_units) == 0 or as_id(n_features) == 0:
        raise ValueError("the toy instance needs positive unit and feature counts")
    rng = np.random.default_rng(seed)
    amounts = rng.gamma(0.6, 1.0, size=(n_units, n_features)) * (rng.random((n_units, n_features)) < 0.35)
    amounts[0, amounts.sum(axis=0) == 0] = 0.1
    costs = rng.integers(1, 6, size=n_units).astype(float)
    targets = dict(zip((f"feature_{i}" for i in range(n_features)), 0.3 * amounts.sum(axis=0), strict=True))
    return designation_problem(amounts, costs, targets, dict.fromkeys(targets, 1.0), 0.07 * costs.sum())
