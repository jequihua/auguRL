"""Exhaustive enumeration of complete plans."""

from collections.abc import Callable, Iterator
from itertools import islice
from time import perf_counter

from augurl.core import Plan
from augurl.core.plan import Action
from augurl.problem import Problem, Score

from .baselines import SolveResult, validate_max_evaluations


def iter_complete_scores(problem: Problem, *, max_evaluations: int | None = None) -> Iterator[Score]:
    """Score every complete plan exactly once, without retaining previous plans.

    Restoration and designation have fixed eligibility and only remove
    availability as cells and budgets are consumed. Every feasible set can be built
    in sorted action order. Visiting only increasing actions removes duplicate
    orders; completeness is checked against *all* available actions, including
    smaller ones. Memory holds the current search path, not all terminal plans.
    """
    validate_max_evaluations(max_evaluations)

    def visit(plan: Plan, last: Action | None) -> Iterator[Score]:
        actions = problem.available_actions(plan)
        if not actions:
            yield problem.score(plan)
            return
        for action in sorted(actions):
            if last is None or action > last:
                yield from visit(problem.apply(plan, action), action)

    yield from islice(visit(Plan(), None), max_evaluations)


def enumerate_plans(
    problem: Problem, *, max_evaluations: int | None = None, on_plan: Callable[[Score], None] | None = None
) -> SolveResult:
    """Return the best complete plan, optionally delivering each score immediately.

    Exact ties retain the first plan from sorted-action depth-first traversal.
    Only the current score and the best score are retained here. A callback
    decides for itself whether to keep, aggregate or write the received scores.
    A positive max_evaluations stops after that many scores and returns the best
    visited plan; None is unlimited. Cache hits also consume the allowance.
    """
    started = perf_counter()
    best = None
    evaluations = 0
    for score in iter_complete_scores(problem, max_evaluations=max_evaluations):
        evaluations += 1
        if on_plan is not None:
            on_plan(score)
        if best is None or score.objective > best.objective:
            best = score
    # A finite grid has a complete plan, including the initially empty case.
    if best is None:
        raise ValueError("problem has no complete plan")
    return SolveResult(best.plan, best, evaluations, perf_counter() - started)
