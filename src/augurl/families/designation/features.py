"""Per-unit and whole-problem observations for designation."""

import numpy as np

from augurl.core import Protect
from augurl.problem import Problem, Score

from .habitat import HabitatEvaluator, _protected_amounts, habitat_indicator_name
from .shortfall import ShortfallObjective


def designation_features(problem: Problem, score: Score) -> tuple[np.ndarray, np.ndarray]:
    """Build designation observations from the last recorded habitat amounts.

    With `end_only` scoring, the amounts stay at their initial values until
    the plan is complete. Selection, availability and balances follow the
    current plan at every step.

    Parameters
    ----------
    problem : Problem
        Protection problem with a single money account, a habitat scorer
        and a shortfall objective for the same features.
    score : Score
        Score of the current plan in that problem, including balances and
        credited habitat amounts.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Unpadded unit rows, then a global vector. In unit order, each row
        starts with selection (including initial reserves), availability,
        cost divided by budget, weighted shortfall gain and scaled gain per
        cost. The remaining columns give each amount divided by its target,
        followed by the potential contribution to each unmet target, also
        divided by its target. Both groups follow feature order. Selected
        units have zero further contribution.

        The global vector gives the unmet fraction of each target, remaining
        money divided by budget and the fraction of units already selected.
        Zero targets give zero normalised values. A zero budget uses one
        for the cost and balance denominators. For positive costs, gain per
        cost is scaled by budget divided by the number of units. A free unit
        uses its gain directly.

    Raises
    ------
    ValueError
        The problem lacks the required scorer, objective or protection
        intervention, their feature names differ, or its budget and charges
        do not use the single money account.
    """
    return _designation_features(problem, score, current=False)


def designation_plan_features(problem: Problem, score: Score) -> tuple[np.ndarray, np.ndarray]:
    """Show the current shortfall even between evaluations of a designation plan.

    Each call sums the habitat amounts of all protected units, counting
    each unit once. This adds work at each step without requesting a score
    or changing when the policy earns a reward.

    Parameters
    ----------
    problem : Problem
        Protection problem with a single money account, the standard
        `HabitatEvaluator` and the standard `ShortfallObjective`.
    score : Score
        Current plan and rendered state. The recorded indicators can
        belong to an earlier step.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Unpadded unit rows and a global vector in the order used by
        `designation_features`. Contributions, gains, gain per cost and
        shortfalls use the current protected amounts.

    Raises
    ------
    ValueError
        The problem violates the requirements of `designation_features`,
        uses a subclass of the evaluator or objective, names an unknown
        protected unit or gives a nonfinite habitat total.
    """
    return _designation_features(problem, score, current=True)


def _designation_features(problem, score, *, current, available=None):
    evaluator, objective = problem.evaluator, problem.objective
    if current and (type(evaluator) is not HabitatEvaluator or type(objective) is not ShortfallObjective):
        raise ValueError(
            "designation_plan_features requires HabitatEvaluator and ShortfallObjective without subclasses"
        )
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
    if available is None:
        available = set(problem.available_actions(score.plan))
    legal = np.asarray([(name, unit_id) in available for unit_id in ids])
    costs = np.asarray([intervention.charges(problem.units, unit_id)["money"] for unit_id in ids])
    budget = problem.budget.limits["money"]
    scale = budget if budget > 0 else 1.0
    targets = np.asarray([objective.targets[feature] for feature in evaluator.features])
    if current:
        credited = _protected_amounts(evaluator, score.state)
        if not np.isfinite(credited).all():
            raise ValueError("protected habitat totals must be finite")
    else:
        credited = np.asarray(
            [score.indicators.values[habitat_indicator_name(feature)] for feature in evaluator.features]
        )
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
