"""Exhaustive enumeration of plans and their nondominated outcomes."""

from collections.abc import Callable, Iterator
from itertools import islice
from time import perf_counter

from augurl.core import Plan
from augurl.core.plan import Action
from augurl.objective import Criteria
from augurl.problem import Problem, Score

from .baselines import SolveResult, validate_max_evaluations
from .fronts import front


def iter_complete_scores(problem: Problem, *, max_evaluations: int | None = None) -> Iterator[Score]:
    """Yield scores for complete plans in sorted-choice depth-first order.

    The search visits choices in increasing order, so different orders of
    the same set give one plan. Restoration and designation permit every
    feasible set to be built in sorted order. A plan is complete when no
    choice remains, including choices earlier in that order.

    Parameters
    ----------
    problem : Problem
        Problem to explore from the empty plan.
    max_evaluations : int or None
        Positive maximum number of complete plans to score. Cache hits
        count towards the limit. The default visits all complete plans.

    Yields
    ------
    Score
        One score per visited complete plan.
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


def iter_all_scores(problem: Problem) -> Iterator[Score]:
    """Yield scores for feasible plans in sorted-choice depth-first order.

    Parameters
    ----------
    problem : Problem
        Problem whose feasible sets can be built in increasing choice order,
        as in restoration and designation.

    Yields
    ------
    Score
        The empty plan's score first, then one score per visited plan,
        including partial plans.
    """

    def visit(plan: Plan, last: Action | None) -> Iterator[Score]:
        yield problem.score(plan)
        for action in sorted(problem.available_actions(plan)):
            if last is None or action > last:
                yield from visit(problem.apply(plan, action), action)

    yield from visit(Plan(), None)


def exact_front(
    problem: Problem, criteria: Criteria, *, complete_only: bool = False
) -> list[tuple[Plan, tuple[float, ...]]]:
    """Find nondominated plans and their outcomes by enumeration.

    Parameters
    ----------
    problem : Problem
        Problem to enumerate in increasing choice order.
    criteria : Criteria
        Criteria to maximise, in the order of the outcome values.
    complete_only : bool
        Include only plans with no available choice when true. The default
        also considers partial plans and the empty plan.

    Returns
    -------
    list of pairs
        Each pair holds a plan and its outcome tuple, in traversal order.
        Plans with equal nondominated outcomes are all retained.
    """
    scores = iter_complete_scores(problem) if complete_only else iter_all_scores(problem)
    rows = [(score.plan, criteria.of(score)) for score in scores]
    return [rows[i] for i in front(outcome for _, outcome in rows)]


def enumerate_plans(
    problem: Problem, *, max_evaluations: int | None = None, on_plan: Callable[[Score], None] | None = None
) -> SolveResult:
    """Find the highest objective among the complete plans visited.

    Parameters
    ----------
    problem : Problem
        Problem to visit by depth-first search in increasing choice order.
    max_evaluations : int or None
        Positive limit on complete plans scored, including cache hits.
        The default visits every complete plan for restoration and designation.
    on_plan : callable or None
        Optional function called with each score as soon as it is available.

    Returns
    -------
    SolveResult
        The best complete plan visited. Exact ties keep the first plan.

    Raises
    ------
    ValueError
        The allowance is invalid or the search finds no complete plan.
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
