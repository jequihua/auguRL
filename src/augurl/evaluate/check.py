"""Contract checks that producer authors can run on their own example plans."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from augurl.core.plan import Plan

from .base import validate_indicators

if TYPE_CHECKING:
    from augurl.problem import Problem


def _check_settings(producer, incremental):
    absent = object()
    settings = getattr(producer, "settings", absent)
    if settings is absent and not incremental:
        return
    if not isinstance(settings, Mapping):
        raise ValueError("producer settings must be a mapping")
    for key, value in settings.items():
        if not isinstance(key, str):
            raise ValueError(f"settings key {key!r} must be a string")
        try:
            hash(value)
        except TypeError as exc:
            raise ValueError(f"settings value for {key!r} must be hashable") from exc


def _compare(plan, stage, expected, result, rel_tol, abs_tol):
    for name, (baseline, unit) in expected.items():
        actual = float(result.values[name])
        actual_unit = result.units[name]
        if actual_unit != unit or not math.isclose(actual, baseline, rel_tol=rel_tol, abs_tol=abs_tol):
            raise ValueError(
                f"plan {sorted(plan.choices)}, signal {name!r}: {stage} returned "
                f"{actual!r} (units {actual_unit!r}), full evaluation returned "
                f"{baseline!r} (units {unit!r})"
            )


def _failure_detail(error):
    """Keep validation details when a producer wraps an exception."""
    details = []
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        message = str(error)
        if message and not any(message in detail for detail in details):
            details.append(message)
        if "_augurl_signal_name" in vars(error):
            signal = vars(error)["_augurl_signal_name"]
            details.append(f"while validating signal {signal!r}")
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    return "\n".join(details)


def check_evaluator(
    problem: Problem,
    plans: Sequence[Plan],
    *,
    full_rel_tol: float,
    full_abs_tol: float,
    update_rel_tol: float,
    update_abs_tol: float,
) -> None:
    """Check whether repeated measurements and one-choice updates agree.

    Measure each plan twice and compare each signal's value and unit. If the
    scorer supports updates, remove each choice in turn, measure that plan in
    full and add the choice back with the scorer's update method.

    Parameters
    ----------
    problem : Problem
        Prepared problem that supplies the scorer. Its `cache_size` must be zero.
    plans : Sequence[Plan]
        One or more plans to render. Include a plan with at least one choice
        when checking a scorer that supports updates.
    full_rel_tol : float
        Relative tolerance between two full measurements of a signal, as a fraction.
    full_abs_tol : float
        Absolute tolerance between full measurements, in each signal's units.
    update_rel_tol : float
        Relative tolerance between an update and a full measurement, as a fraction.
    update_abs_tol : float
        Absolute tolerance between an update and a full measurement, in each signal's units.

    Raises
    ------
    ValueError
        If caching is enabled, the plans omit a required case, a measurement
        fails, the scorer breaks its signal or settings contract, units
        differ, or values differ beyond the stated tolerances.
    """
    if not plans:
        raise ValueError("at least one plan is required")
    if problem.cache_size:
        raise ValueError("check_evaluator requires a problem with cache_size=0")
    producer = problem.evaluator
    update = getattr(producer, "evaluate_addition", None)
    incremental = callable(update)
    if incremental and not any(plan.choices for plan in plans):
        raise ValueError("an incremental producer needs a plan with at least one choice")
    declared = producer.provides

    def measure(plan, evaluate, *args):
        try:
            result = evaluate(*args)
            unexpected = result.values.keys() - declared
            if unexpected:
                raise ValueError(f"undeclared signals: {', '.join(sorted(map(repr, unexpected)))}")
            validate_indicators(result, declared)
            _check_settings(producer, incremental)
        except Exception as exc:
            detail = _failure_detail(exc)
            raise ValueError(f"plan {sorted(plan.choices)}, signals {declared!r}: {detail}") from exc
        return result

    for plan in plans:
        state = problem.render(plan)
        full = measure(plan, producer.evaluate, state)
        # A duck-typed producer may reuse its result object on the next call.
        expected = {name: (float(value), full.units[name]) for name, value in full.values.items()}
        repeat = measure(plan, producer.evaluate, state)
        _compare(plan, "repeat full evaluation", expected, repeat, full_rel_tol, full_abs_tol)
        if incremental:
            for choice in sorted(plan.choices):
                predecessor = Plan(plan.choices - {choice})
                before = problem.render(predecessor)
                previous = measure(predecessor, producer.evaluate, before)
                # Call the hook itself: Problem.score can fall back to a full evaluation.
                added = measure(plan, update, before, previous, state)
                _compare(plan, f"update adding {choice!r}", expected, added, update_rel_tol, update_abs_tol)
