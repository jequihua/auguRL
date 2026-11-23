"""Greedy selection on a joint connectivity and habitat-amount objective."""

from contextlib import closing

import pytest

from augurl.core import Budget, Plan, Protect, Units
from augurl.evaluate import check_evaluator
from augurl.families.connectivity import training_recipe
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.families.designation.habitat import HabitatEvaluator
from augurl.objective import Objective, Term
from augurl.problem import Problem
from augurl.solve import greedy, greedy_local


def problem_for(evaluator, *terms):
    landscape = connectivity_landscape([[1, 0, 0, 0]], [[1, 1, 1, 1]], 1)
    return Problem(
        landscape,
        Units(landscape.shape),
        {"protect": Protect({0, 3}), "restore": Restore({1, 2}, 1)},
        Budget({"selections": 2}),
        evaluator,
        Objective(terms=terms),
    )


def test_greedy_choices_and_signals_match_on_joint_problem():
    recipe = training_recipe(1, 0.5, min_probability=0.5)
    amounts = [[4], [0], [0], [1]]
    pc = Term("PC", weight=8)
    forest = Term("habitat:forest", weight=0.5)
    producers = (HabitatEvaluator(amounts, ("forest",)), ReferenceEvaluator(recipe))
    with closing(problem_for(producers, pc, forest)) as joint:
        assert joint.signal_references == {"PC": 9 / 16, "EC": 3}
        ordinary = greedy(joint)
        local = greedy_local(joint)
        # Ordinary greedy returns a set. Stop after the singleton scan to see its first choice.
        first = greedy(joint, max_evaluations=1 + len(joint.available_actions(Plan())))
        assert first.plan == Plan({local.selection_order[0]})
        assert local.selection_order == (("protect", 0), ("restore", 1))
        assert ordinary.plan == local.plan == Plan(local.selection_order)
        assert ordinary.score.objective == local.score.objective == 3.5

    for producer, term in ((ReferenceEvaluator(recipe), pc), (HabitatEvaluator(amounts, ("forest",)), forest)):
        with closing(problem_for(producer, term)) as standalone:
            expected = standalone.score(ordinary.plan).indicators.values
            for result in (ordinary, local):
                indicators = result.score.indicators
                record = indicators.by_producer[producer.name]
                for signal in producer.provides:
                    value = pytest.approx(expected[signal], rel=1e-12, abs=0)
                    assert indicators.values[signal] == value
                    assert record.values[signal] == value
            check_evaluator(
                standalone, [ordinary.plan], full_rel_tol=0, full_abs_tol=0, update_rel_tol=1e-9, update_abs_tol=0
            )
