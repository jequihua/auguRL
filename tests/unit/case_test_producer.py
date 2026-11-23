"""An independently importable producer for the case-training tests."""

import os

import numpy as np

from augurl.evaluate import Indicators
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
