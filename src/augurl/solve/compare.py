"""Compare method plans only after fresh scoring through a common problem."""

from collections.abc import Mapping

from augurl.core import Plan
from augurl.problem import Problem

from .baselines import SolveResult


def rescore_plans(problem: Problem, plans: Mapping[str, Plan | SolveResult]) -> list[dict]:
    """Return rows in input order, ignoring every method's reported score.

    Raw plans support any method, including external optimisers. The problem's
    cache is bypassed so every row goes through its evaluator again. Indicators,
    account balances and recipe settings all come from that fresh measurement.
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
