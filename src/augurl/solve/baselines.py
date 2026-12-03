"""Ordinary searches, with all scoring delegated to the problem."""

import random
from dataclasses import dataclass
from numbers import Integral
from time import perf_counter
from typing import cast

from augurl.core import Plan
from augurl.problem import Problem, Score


@dataclass(frozen=True)
class SolveResult:
    """A solver's returned plan, score and computational cost.

    The caller owns the problem and closes its scorer after use.

    Attributes
    ----------
    plan : Plan
        Choices in the returned plan.
    score : Score
        Measured signals, state and objective for that plan.
    evaluations : int
        Ordinary score requests counted by the solver, including cache hits.
    seconds : float
        Elapsed solver time in seconds.
    """

    plan: Plan
    score: Score
    evaluations: int
    seconds: float


def validate_max_evaluations(max_evaluations: int | None) -> None:
    """Require a positive integer evaluation allowance or no limit."""
    if max_evaluations is not None and (
        isinstance(max_evaluations, bool) or not isinstance(max_evaluations, Integral) or max_evaluations < 1
    ):
        raise ValueError("max_evaluations must be a positive integer or None")


class Search:
    """Shared solver allowance, best measured plan and elapsed time for one call."""

    def __init__(self, problem, max_evaluations):
        validate_max_evaluations(max_evaluations)
        self.problem = problem
        self.maximum = max_evaluations
        self.evaluations = 0
        self.best = None
        self.started = perf_counter()

    @property
    def exhausted(self):
        return self.maximum is not None and self.evaluations >= self.maximum

    def score(self, plan, previous=None):
        if self.exhausted:
            raise RuntimeError("evaluation allowance exhausted")
        score = self.problem.score(plan, previous=previous)
        self.evaluations += 1
        if self.best is None or score.objective > self.best.objective:
            self.best = score
        return score

    def result(self, score=None):
        # Solver callers have already measured a plan when they request the default result.
        score = cast(Score, self.best) if score is None else score
        return SolveResult(score.plan, score, self.evaluations, perf_counter() - self.started)


def random_plan(problem: Problem, seed: int = 42, *, max_evaluations: int | None = None) -> SolveResult:
    """Draw one available choice at a time and score the completed plan.

    Parameters
    ----------
    problem : Problem
        Problem that determines available choices and scores the final plan.
    seed : int
        Seed for uniform draws from the sorted available choices.
    max_evaluations : int or None
        Positive score-request allowance or no limit. This solver needs one.

    Returns
    -------
    SolveResult
        The completed plan and its score, including the empty plan when
        no choice is available.
    """
    search = Search(problem, max_evaluations)
    rng = random.Random(seed)
    plan = Plan()
    while actions := problem.available_actions(plan):
        plan = problem.apply(plan, rng.choice(sorted(actions)))
    search.score(plan)
    return search.result()


def greedy(problem: Problem, *, max_evaluations: int | None = None) -> SolveResult:
    """Choose the largest immediate objective gain at each step.

    The solver takes a choice even when every gain is zero or negative.
    Exact ties go to the first choice in intervention-name and unit-ID order.

    Parameters
    ----------
    problem : Problem
        Problem that supplies the choices, feasibility rules and objective.
    max_evaluations : int or None
        Positive limit on score requests, including the empty plan and
        cache hits. The default allows unlimited requests.

    Returns
    -------
    SolveResult
        The completed plan if the allowance remains, or the best plan
        measured when the allowance is exhausted. This can be a partial
        plan or a candidate from an unfinished step.
    """
    return _greedy(problem, max_evaluations, account=None)


def greedy_gain_per_cost(problem: Problem, account: str, *, max_evaluations: int | None = None) -> SolveResult:
    """Choose the largest marginal objective gain per unit of account charge.

    Positive gains at zero charge rank first and tie with one another.
    At zero charge a zero gain ranks as zero and a loss as minus infinity.
    Exact ties go to the first choice in intervention-name and unit-ID order.

    Parameters
    ----------
    problem : Problem
        Planning problem. All its accounts constrain which choices are available.
    account : str
        Budget account whose charge divides the gain for a paid choice.
    max_evaluations : int or None
        Positive limit on score requests, including the empty plan and
        cache hits. The default allows unlimited requests.

    Returns
    -------
    SolveResult
        The completed plan if the allowance remains, or the best measured
        plan if the allowance is exhausted.

    Raises
    ------
    ValueError
        The account is absent from the budget or the allowance is invalid.
    """
    if account not in problem.budget.limits:
        raise ValueError(f"unknown cost account: {account!r}")
    return _greedy(problem, max_evaluations, account)


def _greedy(problem, max_evaluations, account):
    search = Search(problem, max_evaluations)
    current = search.score(Plan())
    while actions := problem.available_actions(current.plan):
        best = None
        best_rank = None
        for action in sorted(actions):
            if search.exhausted:
                return search.result()
            candidate = search.score(problem.apply(current.plan, action), previous=current)
            rank = candidate.objective
            if account is not None:
                gain = candidate.objective - current.objective
                name, unit_id = action
                cost = problem.interventions[name].charges(problem.units, unit_id).get(account, 0)
                ratio = gain / cost if cost else (0.0 if gain >= 0 else -float("inf"))
                rank = (cost == 0 and gain > 0, ratio)
            if best_rank is None or rank > best_rank:
                best = candidate
                best_rank = rank
        assert best is not None  # The loop scored a nonempty set of available actions.
        current = best
    return search.result() if search.exhausted else search.result(current)


def local_search(problem: Problem, plan: Plan, seed: int = 42, *, max_evaluations: int | None = None) -> SolveResult:
    """Improve a starting plan by adding a choice or swapping one unit.

    The solver tries neighbours in a seeded random order, accepts the first
    strict increase in objective and starts searching again from that plan.

    Parameters
    ----------
    problem : Problem
        Problem that determines feasible choices and scores the neighbours.
    plan : Plan
        Feasible starting plan. A new choice must use a unit absent from
        the current plan, including when another unit is removed.
    seed : int
        Seed for shuffling removals and candidate additions.
    max_evaluations : int or None
        Positive limit on score requests, counting the starting plan and
        cache hits. The default allows unlimited requests.

    Returns
    -------
    SolveResult
        The best plan found when no neighbour improves the objective or
        the allowance is exhausted.
    """
    search = Search(problem, max_evaluations)
    current = search.score(plan)
    rng = random.Random(seed)
    while not search.exhausted:
        removals = [None, *sorted(current.plan.choices)]
        rng.shuffle(removals)
        improved = False
        selected_units = {unit_id for _, unit_id in current.plan.choices}
        for removed in removals:
            base = current.plan if removed is None else Plan(current.plan.choices - {removed})
            actions = [action for action in sorted(problem.available_actions(base)) if action[1] not in selected_units]
            rng.shuffle(actions)
            for action in actions:
                if search.exhausted:
                    return search.result()
                candidate = search.score(problem.apply(base, action), previous=current)
                if candidate.objective > current.objective:
                    current = candidate
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break
    return search.result()
