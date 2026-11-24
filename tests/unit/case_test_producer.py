"""An independently importable producer for the case-training tests."""

import os
from pathlib import Path

import numpy as np

from augurl.evaluate import Indicators
from augurl.families.connectivity import training_recipe
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import cell_capacity


class TestProducer:
    name = "case_test"
    provides = ("PC", "EC", "N")
    required_layers = ("habitat",)

    def __init__(self, *, value=1):
        self.value = value
        self.created_pid = os.getpid()
        self.evaluate = self.habitat_measurements

    def prepare(self, problem):
        pass

    def habitat_measurements(self, state):
        ec = np.float32(cell_capacity(state).sum())
        numerator = ec * ec
        pc = np.float32(numerator / state.domain_area / state.domain_area)
        return Indicators(
            {"PC": pc, "EC": ec, "N": numerator}, {"PC": "1", "EC": "m²", "N": "m⁴"}, state.domain_area, self.name, 0.0
        )

    def close(self):
        pass


def counting_producer(log, probability):
    return {
        "producer": "case_test_producer:CountingProducer",
        "producer_options": {"log": str(log), "distance": 6, "probability": probability, "cutoff": 0.001},
    }


def append_line(path, text):
    with path.open("a", encoding="utf-8") as stream:
        print(text, file=stream)


class CountingProducer(ReferenceEvaluator):
    """Log one line per request, including an addition that falls back to a full evaluation."""

    def __init__(self, *, log, distance, probability, cutoff):
        super().__init__(training_recipe(distance, probability, min_probability=cutoff))
        self.log = Path(log)
        self.in_addition = False

    def evaluate(self, state):
        if not self.in_addition:
            append_line(self.log, "evaluate")
        return super().evaluate(state)

    def evaluate_addition(self, before, previous, after):
        append_line(self.log, "addition")
        self.in_addition = True
        try:
            return super().evaluate_addition(before, previous, after)
        finally:
            self.in_addition = False

    def close(self):
        append_line(Path(f"{self.log}.closed"), "close")
        super().close()
