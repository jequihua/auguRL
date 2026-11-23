from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from augurl.core import Budget, Landscape, Units
from augurl.evaluate import Indicators
from augurl.evaluate.combined import CombinedEvaluator
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.fixed_graph import FixedGraphEvaluator
from augurl.families.connectivity.graphab import GraphabEvaluator
from augurl.families.connectivity.recipe import training_recipe
from augurl.families.designation.habitat import HabitatEvaluator
from augurl.problem import Problem


def problem(layers, producer):
    grid = Landscape((1, 1), 1, layers)
    return Problem(grid, Units(grid.shape), {}, Budget({}), producer)


@pytest.fixture
def survey():
    reading = Indicators(
        {"PC": 1, "EC": 1, "N": 1}, {"PC": "1", "EC": "area", "N": "area²"}, domain_area=1, route="survey", seconds=0
    )
    return SimpleNamespace(
        name="survey", provides=("PC", "EC", "N"), prepare=Mock(), evaluate=Mock(return_value=reading), close=Mock()
    )


@pytest.mark.parametrize("evaluator", (ReferenceEvaluator, FixedGraphEvaluator, GraphabEvaluator))
@pytest.mark.parametrize("missing", ("habitat", "resistance"))
def test_connectivity_producer_names_missing_layer(evaluator, missing):
    layers = {"habitat": [[True]], "resistance": [[1.0]]}
    del layers[missing]
    with pytest.raises(ValueError, match=f"{evaluator.name}: missing required layer '{missing}'"):
        problem(layers, evaluator(training_recipe()))


@pytest.mark.parametrize("nested", [False, True])
def test_missing_layer_in_later_producer_prevents_preparation(survey, nested):
    meter = SimpleNamespace(name="meter", provides=("depth",), required_layers=["shade", "soil"])
    last = CombinedEvaluator((HabitatEvaluator([[1]], ("trees",)), meter)) if nested else meter
    with pytest.raises(ValueError, match="meter: missing required layer 'soil'"):
        problem({"shade": [[1]]}, [survey, last])
    survey.prepare.assert_not_called()


def test_producer_without_a_layer_declaration_can_score_connectivity_signals(survey):
    with closing(problem({}, survey)) as instance:
        assert instance.initial_score.objective == 1
        assert instance.signal_references == {}
        assert instance.reward_scale is None


@pytest.mark.parametrize("invalid", ["shade", ("shade", ""), (10,)])
def test_invalid_layer_declaration_is_refused(survey, invalid):
    survey.required_layers = invalid
    with pytest.raises(ValueError, match="survey: required_layers"):
        problem({"shade": [[1]]}, survey)
    survey.prepare.assert_not_called()
