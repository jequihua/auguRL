"""Per-unit and whole-problem observations for designation."""

import numpy as np

from augurl.core import Protect
from augurl.problem import Problem, Score

from .habitat import HabitatEvaluator, habitat_indicator_name
from .shortfall import ShortfallObjective


def designation_features(problem: Problem, score: Score) -> tuple[np.ndarray, np.ndarray]:
    """Return unpadded rows in ``problem.units.ids`` order and global features.

    Columns are selected (including initial protection), available, cost/budget,
    current weighted shortfall gain, gain/cost * budget/number of real units,
    then amount/target and current contribution/target for each feature in the
    evaluator's order. Selected units contribute zero further gain; other rows
    show their potential contribution even when currently unavailable.

    Global entries are residual shortfall/target in that same feature order,
    budget remaining/budget, and the share of real units already selected.
    Zero targets have zero normalised amounts and contributions. A zero budget
    uses one as its cost scale, and a free unit uses its gain as the finite
    gain-per-cost feature. Availability still comes exclusively from the core.
    """
    evaluator, objective = problem.evaluator, problem.objective
    if (
        not isinstance(evaluator, HabitatEvaluator)
        or not isinstance(objective, ShortfallObjective)
        or len(problem.interventions) != 1
        or not isinstance(next(iter(problem.interventions.values())), Protect)
        or set(problem.budget.limits) != {"money"}
    ):
        raise ValueError("designation features need habitat shortfall, protection and a money budget")
    if set(evaluator.features) != set(objective.targets):
        raise ValueError("designation evaluator and objective must name the same features")
    name, intervention = next(iter(problem.interventions.items()))
    if set(intervention.costs) != {"money"}:
        raise ValueError("designation features need protection costs in money")
    ids = problem.units.ids
    assert ids is not None
    protected = evaluator.initially_protected | score.state.protected_units
    selected = np.asarray([unit_id in protected for unit_id in ids])
    available = set(problem.available_actions(score.plan))
    legal = np.asarray([(name, unit_id) in available for unit_id in ids])
    costs = np.asarray([intervention.charges(problem.units, unit_id)["money"] for unit_id in ids])
    budget = problem.budget.limits["money"]
    scale = budget if budget > 0 else 1.0
    targets = np.asarray([objective.targets[feature] for feature in evaluator.features])
    credited = np.asarray([score.indicators.values[habitat_indicator_name(feature)] for feature in evaluator.features])
    residual = np.maximum(0.0, targets - credited)
    amounts = np.divide(evaluator.amounts, targets, out=np.zeros_like(evaluator.amounts), where=targets > 0)
    contribution = np.divide(
        np.minimum(evaluator.amounts, residual), targets, out=np.zeros_like(evaluator.amounts), where=targets > 0
    )
    contribution[selected] = 0.0
    weights = np.asarray(
        [
            objective.weights[feature] if target > 0 else 0.0
            for feature, target in zip(evaluator.features, targets, strict=True)
        ],
        dtype=float,
    )
    if weights.any():
        weights /= weights.max()
        weights /= weights.sum()
    gain = contribution @ weights
    efficiency = np.divide(gain, costs, out=gain.copy(), where=costs > 0)
    efficiency[costs > 0] *= budget / len(ids)
    rows = np.column_stack((selected, legal, costs / scale, gain, efficiency, amounts, contribution))
    shortfall = np.divide(residual, targets, out=np.zeros_like(residual), where=targets > 0)
    glob = np.concatenate((shortfall, [score.state.balances["money"] / scale, selected.mean()]))
    return rows, glob
