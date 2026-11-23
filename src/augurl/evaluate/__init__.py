"""Evaluators: software that measures a landscape and returns named indicators."""

from augurl import families as families  # Register the built-in producers and signal checks.

from .base import (
    EVALUATORS,
    AffectedActionsEvaluator,
    ConfiguredEvaluator,
    Evaluator,
    IncrementalEvaluator,
    Indicators,
    register_signal_family,
    validate_indicators,
)
from .check import check_evaluator

__all__ = [
    "EVALUATORS",
    "AffectedActionsEvaluator",
    "ConfiguredEvaluator",
    "Evaluator",
    "IncrementalEvaluator",
    "Indicators",
    "check_evaluator",
    "register_signal_family",
    "validate_indicators",
]
