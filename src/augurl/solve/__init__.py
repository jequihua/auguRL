"""Solvers other than reinforcement learning, and bridges to external ones."""

from .archive import Archive, Record
from .baselines import SolveResult, greedy, greedy_gain_per_cost, local_search, random_plan
from .compare import rescore_plans
from .exact import enumerate_plans, exact_front, iter_all_scores, iter_complete_scores
from .fronts import dominates, front, hypervolume, reached_share, regret, supported
from .local_greedy import (
    LocalGreedyResult,
    SingletonScores,
    greedy_local,
    score_singletons,
    state_from_singletons,
)

__all__ = [
    "Archive",
    "Record",
    "SolveResult",
    "greedy",
    "greedy_gain_per_cost",
    "local_search",
    "random_plan",
    "LocalGreedyResult",
    "SingletonScores",
    "greedy_local",
    "score_singletons",
    "state_from_singletons",
    "enumerate_plans",
    "exact_front",
    "iter_all_scores",
    "iter_complete_scores",
    "rescore_plans",
    "dominates",
    "front",
    "hypervolume",
    "reached_share",
    "regret",
    "supported",
]
