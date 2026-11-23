"""The fixed route agrees with full scoring and refuses changing landscapes."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from augurl.core import Budget, Plan, Protect, Units
from augurl.evaluate import EVALUATORS
from augurl.families.connectivity import fixed_graph, study_recipe, training_recipe
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.fixed_graph import FixedGraphEvaluator
from augurl.families.connectivity.landscape import Restore, cell_capacity, connectivity_landscape
from augurl.problem import Problem


def protection_problem(evaluator):
    landscape = connectivity_landscape(
        [[1, 0, 1, 0, 1], [0, 1, 0, 0, 0], [1, 0, 0, 0, 1]],
        [[1, 3, 1, 5, 1], [2, 1, np.nan, 3, 5], [1, 2, 4, 2, 1]],
        2,
    )
    units = Units(
        landscape.shape,
        ids=(20, 21, 22, 23, 24, 25),
        cells=[0, 0, 2, 3, 6, 10, 14],
        fractions=[0.2, 0.2, 1, 1, 0.3, 0.5, 1],
        starts=[0, 1, 2, 3, 4, 5, 7],
    )
    return Problem(landscape, units, {"protect": Protect(units.ids)}, Budget({"selections": 6}), evaluator)


def test_capacity_modes_match_full_evaluation_for_several_protection_plans(monkeypatch):
    calls = []
    dijkstra = fixed_graph.dijkstra

    def count_paths(*args, **kwargs):
        calls.append(1)
        return dijkstra(*args, **kwargs)

    monkeypatch.setattr(fixed_graph, "dijkstra", count_paths)
    assert EVALUATORS["fixed_graph"] is FixedGraphEvaluator
    plans = ((), (20,), (20, 21), (20, 21, 22), (23,), (24,), (25,), (20, 21, 22, 23, 24, 25))
    cases = ((mode, cutoff) for mode in ("all_habitat", "protected_habitat") for cutoff in (0.0, 0.1))
    for mode, cutoff in cases:
        recipe = training_recipe(5, 0.5, min_probability=cutoff)
        evaluator = FixedGraphEvaluator(recipe, capacity_mode=mode)
        before = len(calls)
        problem = protection_problem(evaluator)
        reference = ReferenceEvaluator(recipe)
        try:
            assert len(calls) == before + 1
            evaluator.prepare(problem)
            for selected in plans:
                plan = Plan(("protect", unit_id) for unit_id in selected)
                score = problem.score(plan)
                state = score.state
                capacity = (
                    cell_capacity(state) if mode == "all_habitat" else cell_capacity(state) * state.protected_cells
                )
                direct = reference.evaluate(replace(state, layers={**state.layers, "capacity": capacity}))
                measured = score.indicators
                assert measured.values["PC"] == pytest.approx(direct.values["PC"], rel=1e-12, abs=0)
                assert measured.values["EC"] == pytest.approx(direct.values["EC"], rel=1e-12, abs=0)
                assert measured.values["N"] == pytest.approx(direct.values["N"], rel=1e-12, abs=0)
                assert measured.route == "fixed_graph"
                assert measured.recipe == recipe.to_mapping()
                assert measured.settings["capacity_mode"] == mode
                assert measured.domain_area == 60
                assert measured.seconds >= 0
                assert len(calls) == before + 1
                if mode == "protected_habitat" and selected in ((), (20,), (23,)):
                    assert measured.values["PC"] == 0
                    assert measured.values["EC"] == 0
                if mode == "protected_habitat" and selected == (20, 21):
                    assert state.designation_coverage[0, 0] == 0.4
                    assert measured.values["EC"] == 4
            assert evaluator.settings["capacity_mode"] == mode
        finally:
            problem.close()


def test_fixed_route_rejects_unsupported_settings_effects_and_changed_states():
    recipe = training_recipe(5, 0.5)
    with pytest.raises(ValueError, match="capacity_mode"):
        FixedGraphEvaluator(recipe, capacity_mode="fractions")
    with pytest.raises(ValueError, match="link_set"):
        FixedGraphEvaluator(study_recipe())
    evaluator = FixedGraphEvaluator(recipe)
    with pytest.raises(RuntimeError, match="prepare"):
        evaluator.evaluate(None)

    class ChangingProtection(Protect):
        def apply(self, layers, protected_units, units, unit_id):
            layers["resistance"].flat[0] = 99

    for intervention in (Restore({1}, 1), ChangingProtection({1})):
        with pytest.raises(ValueError, match="intervention.*habitat and resistance"):
            evaluator.prepare(SimpleNamespace(interventions={intervention.name: intervention}))
    problem = protection_problem(evaluator)
    state = problem.initial_score.state
    try:
        habitat = state.layers["habitat"].copy()
        habitat[0, 1] = True
        resistance = state.layers["resistance"].copy()
        resistance[0, 1] = 99
        for changed in (
            replace(state, layers={**state.layers, "habitat": habitat}),
            replace(state, layers={**state.layers, "resistance": resistance}),
            replace(state, cell_size=3),
        ):
            with pytest.raises(ValueError, match="unchanged habitat, resistance and cell_size"):
                evaluator.evaluate(changed)
        other = SimpleNamespace(interventions={}, landscape=replace(problem.landscape))
        with pytest.raises(ValueError, match="another landscape"):
            evaluator.prepare(other)
    finally:
        problem.close()
    with pytest.raises(RuntimeError, match="prepare"):
        evaluator.evaluate(state)
    evaluator.prepare(problem)
    assert evaluator.evaluate(state).values == problem.initial_score.indicators.values
    evaluator.close()


def test_fixed_route_handles_empty_and_single_habitat():
    for habitat, expected_pc, expected_ec in (([[0, 0]], 0, 0), ([[1, 0]], 0.25, 4)):
        for mode in ("all_habitat", "protected_habitat"):
            landscape = connectivity_landscape(habitat, [[1, 3]], 2)
            problem = Problem(
                landscape,
                Units(landscape.shape),
                {"protect": Protect({0})},
                Budget({"selections": 1}),
                FixedGraphEvaluator(training_recipe(5, 0.5), capacity_mode=mode),
            )
            try:
                result = problem.score(Plan({("protect", 0)})).indicators
                assert result.values["PC"] == expected_pc
                assert result.values["EC"] == expected_ec
            finally:
                problem.close()
