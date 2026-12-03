"""Enumerate small protection problems and compare their exact outcome fronts."""

from contextlib import closing
from itertools import combinations

import pytest
from outcome_cases import PARCEL_CRITERIA, STRIP_CRITERIA, protected_strip, three_parcels

from augurl.core import Plan
from augurl.objective import Criteria, Objective, Term
from augurl.solve import exact_front, iter_all_scores, iter_complete_scores


def protect(*cells):
    return Plan(("protect", cell) for cell in cells)


WITH_BALANCE = Criteria(
    [
        *zip(STRIP_CRITERIA.names, STRIP_CRITERIA.objectives, strict=True),
        ("left", Objective(terms=(Term("selections", source="account"),))),
    ]
)
BEST_PAIRS = [protect(0, 1), protect(0, 7), protect(6, 7)]


@pytest.mark.parametrize(
    ("build", "criteria", "cells", "budget", "count"),
    [(three_parcels, PARCEL_CRITERIA, 3, 1, 4), (protected_strip, STRIP_CRITERIA, 8, 2, 37)],
)
def test_all_scores_visit_each_feasible_plan_in_depth_first_order(build, criteria, cells, budget, count):
    choices = sorted(group for size in range(budget + 1) for group in combinations(range(cells), size))
    with closing(build(criteria.objectives[0])) as problem:
        plans = [score.plan for score in iter_all_scores(problem)]
    assert len(plans) == count
    assert plans == [protect(*group) for group in choices]


def test_all_scores_request_one_full_score_for_each_plan(monkeypatch):
    with closing(protected_strip(STRIP_CRITERIA.objectives[0])) as problem:
        original_score = type(problem).score
        requested = []

        def score(instance, plan):
            requested.append(plan)
            return original_score(instance, plan)

        monkeypatch.setattr(type(problem), "score", score)
        plans = [measured.plan for measured in iter_all_scores(problem)]
        assert requested == plans


def test_complete_strip_plans_match_the_complete_traversal():
    with closing(protected_strip(STRIP_CRITERIA.objectives[0])) as problem:
        terminal = {score.plan for score in iter_all_scores(problem) if not problem.available_actions(score.plan)}
        assert len(terminal) == 28
        assert terminal == {score.plan for score in iter_complete_scores(problem)}


def test_three_parcels_are_all_on_the_exact_front():
    with closing(three_parcels(PARCEL_CRITERIA.objectives[0])) as problem:
        assert exact_front(problem, PARCEL_CRITERIA) == [
            (protect(0), (10, 0)),
            (protect(1), (4, 4)),
            (protect(2), (0, 10)),
        ]


@pytest.mark.parametrize("complete_only", [False, True])
def test_strip_front_retains_tied_plans_in_traversal_order(complete_only):
    expected_pc = [0.05334708691207961, 0.03263106793200497, 0.05334708691207961]
    with closing(protected_strip(STRIP_CRITERIA.objectives[0])) as problem:
        result = exact_front(problem, STRIP_CRITERIA, complete_only=complete_only)
    assert [plan for plan, _ in result] == BEST_PAIRS
    assert [rare for _, (rare, _) in result] == [5, 10, 5]
    assert [pc for _, (_, pc) in result] == pytest.approx(expected_pc, rel=1e-12, abs=0)


@pytest.mark.parametrize(
    ("complete_only", "plans"),
    [(False, [protect(), protect(0), *BEST_PAIRS, protect(7)]), (True, BEST_PAIRS)],
)
def test_unspent_selections_can_put_partial_plans_on_the_front(complete_only, plans):
    with closing(protected_strip(STRIP_CRITERIA.objectives[0])) as problem:
        result = exact_front(problem, WITH_BALANCE, complete_only=complete_only)
        assert result == [(plan, WITH_BALANCE.of(problem.score(plan))) for plan in plans]


@pytest.mark.parametrize("criteria", [STRIP_CRITERIA, WITH_BALANCE], ids=["habitat-and-connectivity", "with-balance"])
@pytest.mark.parametrize("complete_only", [False, True])
def test_strip_front_is_independent_of_the_problem_objective(criteria, complete_only):
    rare, pc = STRIP_CRITERIA.objectives
    with closing(protected_strip(rare)) as by_rare, closing(protected_strip(pc)) as by_pc:
        assert exact_front(by_rare, criteria, complete_only=complete_only) == exact_front(
            by_pc, criteria, complete_only=complete_only
        )
