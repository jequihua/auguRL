from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import augurl.core
from augurl.core import Budget, Landscape, Plan, Protect, SetLayers, Units, action_mask, render
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.fixed_graph import FixedGraphEvaluator
from augurl.families.connectivity.landscape import cell_capacity, connectivity_landscape
from augurl.families.connectivity.recipe import training_recipe
from augurl.io.load import CaseIdentity, load_problem
from augurl.io.synthetic import write_synthetic_case
from augurl.problem import Problem


def test_core_has_no_connectivity_layer_names():
    core = Path(augurl.core.__file__).parent
    for source in core.rglob("*.py"):
        for number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
            for name in ("habitat", "resistance"):
                assert name not in line.lower(), f"{source.relative_to(core.parent)}:{number}: {name}"


def test_landscape_checks_every_named_layer_against_the_grid():
    layers = {"shade": np.ones((2, 3)), "height": np.ones((3, 2))}
    with pytest.raises(ValueError, match="shape"):
        Landscape((2, 3), 1, layers)


def test_layer_effect_sets_values_on_the_half_covered_cells_only():
    landscape = Landscape((1, 3), 2, {"height": [[1, 1, 1]], "shade": [[0.0, 0.0, 0.0]]})
    units = Units((1, 3), ids=(7,), cells=[0, 1, 2], fractions=[0.4, 0.5, 1], starts=[0, 3])
    effect = SetLayers({7}, {"height": 3, "shade": 0.5})
    args = landscape, units, {effect.name: effect}, Budget({"selections": 1})
    action = (effect.name, 7)
    assert action_mask(*args, Plan()) == {action: True}
    state = render(*args, Plan([action]))
    np.testing.assert_array_equal(state.layers["height"], [[1, 3, 3]])
    np.testing.assert_array_equal(state.layers["shade"], [[0.0, 0.5, 0.5]])
    np.testing.assert_array_equal(landscape.layers["height"], [[1, 1, 1]])
    assert state.balances == {"selections": 0}


def test_connectivity_case_identity_before_the_layer_move(tmp_path):
    case = write_synthetic_case(tmp_path / "case", size=5, seed=42)
    with (case / "case_candidates.dbf").open("r+b") as stream:
        stream.seek(1)
        stream.write(bytes((124, 1, 2)))  # DBF header date, 2024-01-02
    identity = CaseIdentity()
    with closing(load_problem(case, 2, training_recipe(), case_identity=identity)):
        assert identity.sha256 == "78e6157ef0e15bd32d1f39ae5f659c11f7624162013a1c1e069d613067d527fb"


def test_fixed_graph_scores_the_supplied_capacity_on_its_nodes():
    landscape = connectivity_landscape([[1, 0, 1]], [[1, 2, 1]], 2)
    evaluator = FixedGraphEvaluator(training_recipe(), capacity_mode="all_habitat")
    with closing(
        Problem(landscape, Units(landscape.shape), {"protect": Protect({0, 2})}, Budget({"selections": 1}), evaluator)
    ) as problem:
        state = problem.initial_score.state
        supplied = replace(state, layers={**state.layers, "capacity": np.array([[0, 0, 2.5]])})
        assert evaluator.evaluate(supplied).values["N"] == 2.5**2
        outside_nodes = replace(state, layers={**state.layers, "capacity": np.array([[0, 2.5, 0]])})
        with pytest.raises(ValueError, match="capacity"):
            evaluator.evaluate(outside_nodes)


def test_copied_state_owns_the_values_used_for_derived_capacity():
    landscape = connectivity_landscape([[0, 0]], [[1, 1]], 2)
    state = render(landscape, Units(landscape.shape), {}, Budget({}), Plan())
    source = np.array([[True, False]])
    view = source.view()
    view.flags.writeable = False
    copied = replace(state, layers={**state.layers, "habitat": view})
    capacity = cell_capacity(copied)
    source[:] = False
    np.testing.assert_array_equal(copied.layers["habitat"], [[True, False]])
    np.testing.assert_array_equal(capacity, [[4.0, 0.0]])
    assert cell_capacity(copied) is capacity


def test_reference_cutoff_sums_supplied_float32_capacities_in_float64():
    landscape = connectivity_landscape([[1, 1]], [[1, 1]], 1)
    state = render(landscape, Units(landscape.shape), {}, Budget({}), Plan())
    values = np.full(landscape.shape, 2e38, dtype=np.float32)
    state = replace(state, layers={**state.layers, "capacity": values})
    evaluator = ReferenceEvaluator(training_recipe(min_probability=0.1))
    full = evaluator.evaluate(state)
    assert full.error_bounds["N"] == 0.1 * float(values.sum(dtype=np.float64)) ** 2
    assert np.isfinite(full.values["N"])
