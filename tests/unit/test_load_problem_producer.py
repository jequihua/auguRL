from contextlib import closing
from unittest.mock import Mock

import pytest

from augurl.families.connectivity import training_recipe
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.io import load_problem
from augurl.io.synthetic import write_synthetic_case
from augurl.objective import Objective


def test_loader_uses_caller_producer_and_objective(tmp_path):
    case = write_synthetic_case(tmp_path / "case", size=5, seed=17)
    producer = Mock(wraps=ReferenceEvaluator(training_recipe()), required_layers=ReferenceEvaluator.required_layers)
    producer.provides = ("PC", "EC", "N")
    objective = Objective("EC")
    with closing(load_problem(case, 1, producer=producer, objective=objective)) as problem:
        assert problem.evaluator is producer
        assert problem.objective is objective
        assert problem.initial_score.objective == problem.initial_score.indicators.values["EC"]
        producer.evaluate.assert_called_once()
        producer.close.assert_not_called()
    producer.close.assert_called_once()


@pytest.mark.parametrize("supplied", [False, True])
def test_loader_closes_only_its_own_producer_after_failed_scoring(tmp_path, monkeypatch, supplied):
    case = write_synthetic_case(tmp_path / "case", size=5, seed=17)
    producer = Mock(provides=("PC", "EC", "N"), required_layers=())
    error = RuntimeError("empty plan could not be scored")
    producer.evaluate.side_effect = error
    constructor = Mock(return_value=producer)
    monkeypatch.setattr("augurl.io.load.ReferenceEvaluator", constructor)
    with pytest.raises(RuntimeError) as caught:
        load_problem(case, 1, training_recipe(), producer=producer if supplied else None)
    assert caught.value is error
    assert constructor.call_count == (0 if supplied else 1)
    assert producer.close.call_count == (0 if supplied else 1)
