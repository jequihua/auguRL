"""Identify the planning inputs to which a saved vector of marginal gains belongs."""

import hashlib
import json
from collections.abc import Mapping
from enum import Enum
from numbers import Number
from pathlib import PurePath

import numpy as np

from augurl.core import SetLayers
from augurl.evaluate.combined import CombinedEvaluator
from augurl.families.designation.shortfall import ShortfallObjective
from augurl.objective import Objective


def _kind(value):
    return (type(value).__module__, type(value).__qualname__)


def _array_key(array):
    return (
        array.dtype.str,
        array.shape,
        hashlib.sha256(
            np.ascontiguousarray(array),  # pyright: ignore[reportArgumentType] -- ndarray exports a buffer.
        ).hexdigest(),
    )


def _setting_key(value):
    """Compare portable setting data without serializing arbitrary Python objects."""
    if isinstance(value, Enum):
        payload = value.name
    elif isinstance(value, (tuple, list)):
        payload = [_setting_key(item) for item in value]
    elif isinstance(value, (frozenset, set)):
        payload = sorted((_setting_key(item) for item in value), key=json.dumps)
    elif isinstance(value, Mapping):
        pairs = [(_setting_key(k), _setting_key(v)) for k, v in value.items()]
        payload = sorted(pairs, key=json.dumps)
    elif isinstance(value, np.floating):
        # longdouble can have a different range and precision on another host.
        info = np.finfo(value.dtype)
        payload = (info.nmant, info.maxexp, np.format_float_scientific(value, unique=True))
    elif isinstance(value, np.ndarray) and value.ndim == 0:
        payload = _setting_key(value[()])
    elif isinstance(value, (str, bytes, Number, PurePath, np.generic)):
        payload = repr(value)
    else:
        # An opaque setting has no portable value to compare. Its evaluator
        # still has the same-recipe precondition as one exposing no settings.
        payload = None
    return _kind(value), payload


def _objective_key(objective):
    if isinstance(objective, Objective):
        return (
            _kind(objective),
            objective.connectivity,
            [
                (t.name, t.source, t.direction, _setting_key(t.weight), _setting_key(t.scale))
                for t in objective.terms  # pyright: ignore[reportOptionalIterable] -- __post_init__ always sets a tuple.
            ],
        )
    if isinstance(objective, ShortfallObjective):
        return (
            _kind(objective),
            [
                (name, _setting_key(target), _setting_key(objective.weights[name]))
                for name, target in objective.targets.items()
            ],
        )
    raise ValueError("cannot identify this objective for a greedy checkpoint")


def problem_sha256(problem):
    """Hash effective inputs once per checkpoint-producing or resumed invocation."""
    landscape, units = problem.landscape, problem.units
    evaluator = problem.evaluator
    if isinstance(evaluator, CombinedEvaluator):
        raise ValueError("greedy checkpoints require a single producer")
    settings = getattr(evaluator, "settings", None)
    recipe = _setting_key(dict(settings)) if settings is not None else None
    evaluation = [_kind(evaluator), recipe]
    if getattr(evaluator, "name", None) == "habitat":
        # Feature amounts and existing protection are case inputs outside settings.
        evaluation.extend((_array_key(evaluator.amounts), evaluator.features, sorted(evaluator.initially_protected)))
    inputs = {
        # Pre-family-layout checkpoints are incompatible even for an unmoved producer.
        "identity_version": 2,
        "landscape": (
            landscape.shape,
            landscape.cell_size,
            {name: _array_key(layer) for name, layer in landscape.layers.items()},
        ),
        "units": (
            units.ids,
            _array_key(units.starts),
            _array_key(units.cells),
            _array_key(units.fractions),
            {k: _array_key(v) for k, v in units.attributes.items()},
        ),
        "interventions": {
            name: (
                _kind(effect),
                sorted(effect.eligible),
                dict(effect.costs),
                _setting_key(effect.values)
                if isinstance(effect, SetLayers)
                else getattr(effect, "habitat_resistance", None),
            )
            for name, effect in problem.interventions.items()
        },
        "budget": dict(problem.budget.limits),
        "max_actions": (int(problem.end_rule.max_actions) if problem.end_rule.max_actions is not None else None),
        "protection_threshold": _setting_key(problem.protection_coverage_threshold),
        "objective": _objective_key(problem.objective),
        "evaluator": evaluation,
    }
    encoded = json.dumps(inputs, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
