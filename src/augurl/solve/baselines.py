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
    """Evaluations count Problem.score calls, including hits in its cache.

    Time also covers this invocation only, not construction of the problem.
    The caller retains ownership of the problem and closes its evaluator.
    All solvers accept a positive max_evaluations or None for unlimited calls.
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
    """Choose uniformly among available actions until none remain; score once."""
    search = Search(problem, max_evaluations)
    rng = random.Random(seed)
    plan = Plan()
    while actions := problem.available_actions(plan):
        plan = problem.apply(plan, rng.choice(sorted(actions)))
    search.score(plan)
    return search.result()


def greedy(problem: Problem, *, max_evaluations: int | None = None) -> SolveResult:
    """Take the largest immediate gain, including when all gains are nonpositive.

    Exact ties go to the lexicographically smallest (intervention name, unit ID).
    A positive allowance counts score requests, including the empty plan and
    cache hits; None is unlimited. Exhaustion returns the best plan evaluated,
    even if it is a candidate from an unfinished step or a partial plan.
    """
    return _greedy(problem, max_evaluations, account=None)


def greedy_gain_per_cost(problem: Problem, account: str, *, max_evaluations: int | None = None) -> SolveResult:
    """Greedy marginal objective gain divided by a named account's charge.

    Positive free gains precede every paid action. Zero free gains rank as zero,
    negative free gains as minus infinity. Exact ties use the lexicographically
    smallest (intervention, unit ID), including ties between positive free gains.
    Other accounts still constrain availability. Allowances work as in greedy.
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
    """Improve a given plan by feasible additions or one-for-one unit swaps.

    Sorted removals and available actions are shuffled with the local seeded
    RNG. The first strictly improving neighbour is accepted, then search
    restarts. Equal scores never move. Stop at a local optimum or the shared
    score-request allowance; the starting plan costs one evaluation.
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
