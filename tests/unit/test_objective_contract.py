"""Objectives and signal ceilings on small, in-memory problems."""

import pytest

from augurl.core import Budget, Plan, Protect, Units
from augurl.evaluate import base
from augurl.families.connectivity import Kernel
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.families.designation.habitat import HabitatEvaluator
from augurl.families.designation.shortfall import ShortfallObjective
from augurl.objective import Objective, Term
from augurl.problem import Problem
from augurl.rl.env import AugurlEnv


class TripleNumerator:
    required_indicators = ("N",)
    required_accounts = ()
    linear_terms = (Term("N", weight=3),)

    def evaluate(self, indicators, balances):
        return 3 * indicators.values["N"]

    def static_scale(self, references):
        return references["EC"] ** 2 * 3


def tiny_problem(objective, evaluator=None):
    landscape = connectivity_landscape([[0, 0, 0, 1, 0, 0, 0]], [[1] * 7], 1)
    if evaluator is None:
        evaluator = ReferenceEvaluator(Kernel(1, 0.5), min_probability=0.5)
    return Problem(
        landscape,
        Units(landscape.shape),
        {"restore": Restore({0, 6}, 1)},
        Budget({"selections": 2}),
        evaluator,
        objective,
    )


def test_problem_scores_an_external_objective_with_its_own_scale():
    problem = tiny_problem(TripleNumerator())
    assert problem.signal_references == {"PC": (3 / 7) ** 2, "EC": 3}
    assert problem.reward_scale == 27
    assert problem.initial_score.objective == 3
    assert problem.score(Plan({("restore", 0)})).objective == 6


def test_connectivity_ceilings_include_renamed_restoration_effects():
    class Replant(Restore):
        name = "replant"

    landscape = connectivity_landscape([[0, 0, 0, 0]], [[1, 1, 1, 1]], 1)
    problem = Problem(
        landscape,
        Units(landscape.shape),
        {"restore": Restore({0, 1}, 1), "replant": Replant({1, 2}, 1)},
        Budget({"selections": 1}),
        ReferenceEvaluator(Kernel(1, 0.5)),
    )
    assert problem.signal_references == {"PC": (3 / 4) ** 2, "EC": 3}
    assert problem.reward_scale == (3 / 4) ** 2
    assert problem.score(Plan({("replant", 2)})).objective == (1 / 4) ** 2


def test_protection_without_a_declared_restoration_footprint_adds_no_cells():
    class CustomProtection(Protect):
        def apply(self, layers, protected_units, units, unit_id):
            layers["habitat"][:] = True

    landscape = connectivity_landscape([[1, 0, 0]], [[1, 1, 1]], 1)
    problem = Problem(
        landscape,
        Units(landscape.shape),
        {"protect": CustomProtection({0})},
        Budget({"selections": 1}),
        ReferenceEvaluator(Kernel(1, 0.5)),
    )
    assert problem.signal_references == {"PC": 1 / 9, "EC": 1}
    assert problem.score(Plan({("protect", 0)})).objective > problem.reward_scale


def test_restoration_with_a_wider_declared_footprint_counts_both_cells():
    class WiderRestore(Restore):
        def restored_cells(self, units, unit_id):
            return [unit_id, unit_id + 1]

    landscape = connectivity_landscape([[0, 0, 0]], [[1, 1, 1]], 1)
    problem = Problem(
        landscape,
        Units(landscape.shape),
        {"restore": WiderRestore({0}, 1)},
        Budget({"selections": 1}),
        ReferenceEvaluator(Kernel(1, 0.5)),
    )
    assert problem.signal_references == {"PC": (2 / 3) ** 2, "EC": 2}


def test_delegating_restore_keeps_its_partial_grid_ceiling():
    class DelegatingRestore(Restore):
        def apply(self, layers, protected_units, units, unit_id):
            super().apply(layers, protected_units, units, unit_id)

    landscape = connectivity_landscape([[1, 0, 0]], [[1, 1, 1]], 1)
    problem = Problem(
        landscape,
        Units(landscape.shape),
        {"restore": DelegatingRestore({1}, 1)},
        Budget({"selections": 0}),
        ReferenceEvaluator(Kernel(1, 0.5)),
    )
    assert problem.signal_references == {"PC": (2 / 3) ** 2, "EC": 2}
    assert problem.reward_scale == (2 / 3) ** 2


@pytest.mark.parametrize(
    ("terms", "affected"),
    [
        ((Term("N", weight=3),), ()),
        (None, (("restore", 6),)),
    ],
)
def test_external_objective_controls_the_cutoff_shortcut(terms, affected):
    objective = TripleNumerator()
    objective.linear_terms = terms
    problem = tiny_problem(objective)
    assert problem.affected_actions(("restore", 0), (("restore", 6),)) == affected


def test_empty_weighted_sum_refreshes_every_gain(monkeypatch):
    class Zero(TripleNumerator):
        linear_terms = ()

        def evaluate(self, indicators, balances):
            return 0.0

    problem = tiny_problem(Zero())
    chosen, remaining = ("restore", 0), (("restore", 6),)
    assert problem.evaluator.affected_actions(problem, chosen, remaining) == remaining
    monkeypatch.setattr(ReferenceEvaluator, "affected_actions", lambda *args: pytest.fail("shortcut"))
    assert problem.affected_actions(chosen, remaining) == remaining


@pytest.mark.parametrize(
    ("objective", "message"),
    [
        (TripleNumerator(), "missing indicator: N"),
        (ShortfallObjective({"marsh": 1}, {"marsh": 1}), "missing indicator: habitat:marsh"),
        (Objective(terms=(Term("funds", source="account"),)), "missing account: funds"),
    ],
)
def test_problem_refuses_missing_objective_inputs_before_evaluation(monkeypatch, objective, message):
    producer = HabitatEvaluator([[1]] * 7, ("forest",))
    monkeypatch.setattr(HabitatEvaluator, "evaluate", lambda *args: pytest.fail("evaluated"))
    with pytest.raises(ValueError) as error:
        tiny_problem(objective, producer)
    assert str(error.value) == message


def test_problem_keeps_only_declared_signals_with_family_references(monkeypatch):
    monkeypatch.setattr(base, "_signal_families", base._signal_families.copy())
    forest, marsh, meadow = ("habitat:forest", "habitat:marsh", "habitat:meadow")

    def references(problem):
        return {forest: len(problem.units.ids), meadow: len(problem.units.ids)}

    base.register_signal_family((forest, marsh, meadow), lambda result: None, references=references)
    producer = HabitatEvaluator([[1, 1]] * 7, ("forest", "marsh"))
    problem = tiny_problem(Objective(terms=(Term(forest),)), producer)
    assert problem.signal_references == {forest: 7}


def test_static_environment_refuses_weighted_objective_without_its_scale_signal():
    producer = HabitatEvaluator([[1]] * 7, ("forest",), initially_protected={0})
    problem = tiny_problem(Objective(terms=(Term("habitat:forest"),)), producer)
    assert problem.reward_scale is None
    with pytest.raises(ValueError) as error:
        AugurlEnv(problem, reward_scale="static")
    assert len(str(error.value).splitlines()) == 1
    assert "initial_objective" in str(error.value)
