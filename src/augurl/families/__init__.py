"""Register the built-in problem families' producers under their short names."""

from augurl.evaluate.base import EVALUATORS

from .connectivity.adapter import ReferenceEvaluator
from .connectivity.fixed_graph import FixedGraphEvaluator
from .connectivity.graphab import GraphabEvaluator
from .designation.habitat import HabitatEvaluator

EVALUATORS[ReferenceEvaluator.name] = ReferenceEvaluator
EVALUATORS[FixedGraphEvaluator.name] = FixedGraphEvaluator
EVALUATORS[HabitatEvaluator.name] = HabitatEvaluator
EVALUATORS[GraphabEvaluator.name] = GraphabEvaluator
