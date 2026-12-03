"""Compare method plans only after fresh scoring through a common problem."""

from collections.abc import Mapping

from augurl.core import Plan
from augurl.problem import Problem

from .baselines import SolveResult


def rescore_plans(problem: Problem, plans: Mapping[str, Plan | SolveResult]) -> list[dict]:
    """Score each supplied plan again on the same problem.

    Parameters
    ----------
    problem : Problem
        Common problem and scorer. Each measurement bypasses the score cache.
    plans : mapping from str to Plan or SolveResult
        Method names and plans in the desired row order. For a solver
        result, only its plan is used.

    Returns
    -------
    list of dict
        One row per method with its name, plan, fresh objective, signal
        values and units, domain area, remaining balances and scorer settings.
    """
    rows = []
    for method, result in plans.items():
        plan = result.plan if isinstance(result, SolveResult) else result
        score = problem.score(plan, use_cache=False)
        rows.append(
            {
                "method": method,
                "plan": score.plan,
                "objective": score.objective,
                "indicators": dict(score.indicators.values),
                "units": dict(score.indicators.units),
                "domain_area": score.indicators.domain_area,
                "account_balances": dict(score.state.balances),
                "evaluator_settings": dict(score.indicators.settings),
            }
        )
    return rows
