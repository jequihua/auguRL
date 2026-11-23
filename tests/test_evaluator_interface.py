"""The common evaluator result is checked before a caller can use it."""

from types import SimpleNamespace

import numpy as np
import pytest

from augurl.core import Budget, Plan, Units, render
from augurl.evaluate.base import EVALUATORS, Evaluator, Indicators, validate_indicators
from augurl.families.connectivity import (
    Kernel,
    adapter,
    connectivity,
    training_recipe,
)
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import Restore, cell_capacity, connectivity_landscape


def restored_state():
    landscape = connectivity_landscape([[1, 0, 1], [0, 0, 0]], [[1, 20, 1], [20, 20, 20]], 2)
    return render(
        landscape,
        Units(landscape.shape),
        {"restore": Restore({1}, 1)},
        Budget({"selections": 1}),
        Plan({("restore", 1)}),
    )


def result_arguments():
    return {
        "values": {"PC": 0.25, "EC": 2.0, "N": 4.0},
        "units": {"PC": "1", "EC": "cell_size_unit^2", "N": "cell_size_unit^4"},
        "domain_area": 4.0,
        "route": "test",
        "seconds": 0.0,
    }


def test_reference_evaluator_matches_direct_connectivity_and_records_settings():
    state = restored_state()
    kernel = Kernel(5, 0.5)
    assert isinstance(EVALUATORS, dict)
    assert EVALUATORS["reference"] is ReferenceEvaluator
    for cutoff in (0.0, 0.1):
        recipe = training_recipe(kernel.d, kernel.p, min_probability=cutoff)
        evaluator: Evaluator = ReferenceEvaluator(recipe)
        assert evaluator.name == "reference"
        assert evaluator.provides == ("PC", "EC", "N")
        evaluator.prepare(None)
        result = evaluator.evaluate(state)
        direct = connectivity(
            cell_capacity(state), state.layers["resistance"], state.cell_size, kernel, min_probability=cutoff
        )
        assert result.values["PC"] == direct.pc
        assert result.values["EC"] == direct.ec
        assert result.values["N"] == direct.numerator
        assert result.domain_area == 24.0
        assert result.domain_area == direct.domain_area
        assert result.units == {"PC": "1", "EC": "cell_size_unit^2", "N": "cell_size_unit^4"}
        assert result.route == "reference"
        assert np.isfinite(result.seconds)
        assert result.seconds >= 0
        assert result.settings == {"kernel_distance": 5, "kernel_probability": 0.5, "min_probability": cutoff}
        assert result.recipe == recipe.to_mapping()
        assert direct.recipe == recipe.to_mapping()
        assert validate_indicators(result, evaluator.provides) is result
        evaluator.close()


def test_empty_and_single_habitat_results():
    evaluator = ReferenceEvaluator(Kernel(5, 0.5))
    for habitat, expected in (
        ([[0, 0]], {"PC": 0.0, "EC": 0.0, "N": 0.0}),
        ([[1, 0]], {"PC": 0.25, "EC": 4.0, "N": 16.0}),
    ):
        landscape = connectivity_landscape(habitat, [[1, 20]], 2)
        state = render(landscape, Units(landscape.shape), {}, Budget({}), Plan())
        result = evaluator.evaluate(state)
        assert result.values["PC"] == expected["PC"]
        assert result.values["EC"] == expected["EC"]
        assert result.values["N"] == expected["N"]
        assert result.domain_area == 8.0


def test_invalid_indicators_are_refused():
    for name in ("PC", "EC", "N"):
        for bad in (-1.0, np.nan, np.inf, -np.inf):
            arguments = result_arguments()
            arguments["values"][name] = bad
            with pytest.raises(ValueError):
                Indicators(**arguments)
        arguments = result_arguments()
        del arguments["values"][name]
        with pytest.raises(ValueError):
            Indicators(**arguments)
    for name, wrong_value in (("PC", 0.5), ("EC", 3.0), ("N", 5.0)):
        arguments = result_arguments()
        arguments["values"][name] = wrong_value
        with pytest.raises(ValueError):
            Indicators(**arguments)
    arguments = result_arguments()
    arguments["values"]["extra"] = np.nan
    arguments["units"]["extra"] = "1"
    with pytest.raises(ValueError):
        Indicators(**arguments)


def test_result_metadata_and_required_values_are_checked():
    for name, bad_values in (("domain_area", (0, -1, np.nan, np.inf)), ("seconds", (-1, np.nan, np.inf))):
        for bad in bad_values:
            arguments = result_arguments()
            arguments[name] = bad
            with pytest.raises(ValueError):
                Indicators(**arguments)
    arguments = result_arguments()
    del arguments["units"]["PC"]
    with pytest.raises(ValueError):
        Indicators(**arguments)
    arguments = result_arguments()
    result = Indicators(**arguments)
    arguments["values"]["PC"] = 99
    arguments["units"]["PC"] = "changed"
    assert result.values["PC"] == 0.25
    assert result.units["PC"] == "1"
    with pytest.raises(ValueError):
        validate_indicators(result, ("missing",))
    with pytest.raises(KeyError):
        result.values["missing"]


def test_adapter_rejects_invalid_results_before_returning(monkeypatch):
    state = restored_state()
    evaluator = ReferenceEvaluator(Kernel(5, 0.5))
    valid = {"pc": 0.25, "ec": 12.0, "numerator": 144.0, "domain_area": state.domain_area, "seconds": 0.0}
    for name, bad in (("pc", np.nan), ("ec", 3.0), ("numerator", -1.0)):
        broken = SimpleNamespace(**{**valid, name: bad})
        monkeypatch.setattr(adapter, "connectivity", lambda *args, _result=broken, **kwargs: _result)
        with pytest.raises(ValueError):
            evaluator.evaluate(state)
