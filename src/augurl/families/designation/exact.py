"""Bounded integer programme and regret bracket for designation."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real
from time import perf_counter
from types import MappingProxyType
from typing import cast

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from augurl.core import Plan, Protect
from augurl.problem import Problem
from augurl.solve.baselines import SolveResult

from .habitat import HabitatEvaluator, habitat_indicator_name
from .shortfall import ShortfallObjective


class CertificateError(RuntimeError):
    """A solver result is missing, infeasible or numerically inconsistent."""


@dataclass(frozen=True)
class MilpResult(SolveResult):
    """A checked minimisation certificate; ``score.objective`` has the opposite sign.

    ``objective`` is positive weighted shortfall U, ``bound`` is HiGHS' lower
    bound L, ``gap`` is U-L, and ``relative_gap`` is the solver-reported gap.
    ``seconds`` measures the solver call. Status/message retain SciPy's values;
    a limit stop is returned only with a valid incumbent and a finite bound.
    Limits include None for an unset time/node limit and the zero MIP gap target.
    """

    objective: float
    bound: float
    gap: float
    relative_gap: float
    status: int
    message: str
    limits: Mapping[str, float | int | None]


def _designation_inputs(problem) -> tuple[HabitatEvaluator, list[int]]:
    # Restrict the formulation to the additive, protection-only family. Other
    # objectives, horizons or account constraints would invalidate its bound.
    if (
        type(problem) is not Problem
        or type(problem.evaluator) is not HabitatEvaluator
        or type(problem.objective) is not ShortfallObjective
        or set(problem.interventions) != {"protect"}
        or type(problem.interventions["protect"]) is not Protect
        or set(problem.budget.limits) != {"money"}
        or set(problem.interventions["protect"].costs) != {"money"}
        or problem.end_rule.max_actions is not None
        or set(problem.evaluator.features) != set(problem.objective.targets)
    ):
        raise ValueError(
            "solve_designation requires a designation problem with "
            "habitat amounts, weighted shortfall, protection only, "
            "one money account and no action horizon"
        )
    evaluator = problem.evaluator
    selectable = sorted(problem.interventions["protect"].eligible - evaluator.initially_protected)
    return evaluator, selectable


def _result_number(result, name):
    value = getattr(result, name, None)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value):
        raise CertificateError(f"solver result {name!r} must be a finite number")
    return float(value)


def solve_designation(
    problem: Problem, *, time_limit: float | None = None, node_limit: int | None = None
) -> MilpResult:
    """Minimise weighted target shortfall with SciPy's HiGHS MILP solver.

    Each selectable unit has one binary variable; each feature has a relative
    shortfall in [0, 1]. Initial reserves supply amounts without acquisition
    costs; excluded units have no variable. Zero-target features have fixed
    zero shortfall and no weight, matching ShortfallObjective. The returned
    plan is freshly scored through the problem, with absolute tolerance 1e-9
    for objective agreement and bound ordering. No failed check is clipped.
    """
    evaluator, selectable = _designation_inputs(problem)
    if time_limit is not None and (
        isinstance(time_limit, (bool, np.bool_))
        or not isinstance(time_limit, Real)
        or not math.isfinite(time_limit)
        or time_limit < 0
    ):
        raise ValueError("time_limit must be finite and nonnegative or None")
    if node_limit is not None and (
        isinstance(node_limit, (bool, np.bool_)) or not isinstance(node_limit, Integral) or node_limit < 0
    ):
        raise ValueError("node_limit must be a nonnegative integer or None")
    limits = {"time_limit": time_limit, "node_limit": node_limit, "mip_rel_gap": 0.0}
    options = {key: value for key, value in limits.items() if value is not None}
    features = evaluator.features
    n, f = len(selectable), len(features)
    shortfall = cast(ShortfallObjective, problem.objective)  # Pyright cannot see _designation_inputs' exact-type check.
    targets = np.array([shortfall.targets[name] for name in features], dtype=float)
    weights = np.array(
        [shortfall.weights[name] if target > 0 else 0.0 for name, target in zip(features, targets, strict=True)],
        dtype=float,
    )
    if weights.any():
        weights /= weights.max()
        weights /= math.fsum(weights)
    rows = [problem.units.index(unit_id) for unit_id in selectable]
    # Capping a single contribution at its target is equivalent for shortfall,
    # and avoids overflow for finite amounts divided by very small targets.
    contributions = np.divide(
        np.minimum(evaluator.amounts[rows], targets), targets, out=np.zeros((n, f)), where=targets > 0
    )
    existing = np.array([problem.initial_score.indicators.values[habitat_indicator_name(name)] for name in features])
    residual = np.divide(targets - np.minimum(existing, targets), targets, out=np.zeros(f), where=targets > 0)
    costs = [problem.interventions["protect"].charges(problem.units, unit_id)["money"] for unit_id in selectable]
    constraints = [
        LinearConstraint(
            np.hstack((contributions.T, np.eye(f))),
            residual,  # pyright: ignore[reportArgumentType] - SciPy accepts an array despite its scalar default.
            np.inf,
        ),
        LinearConstraint(np.r_[costs, np.zeros(f)], -np.inf, problem.budget.limits["money"]),
    ]
    started = perf_counter()
    result = milp(
        np.r_[np.zeros(n), weights],
        integrality=np.r_[np.ones(n), np.zeros(f)],
        bounds=Bounds(
            np.zeros(n + f),  # pyright: ignore[reportArgumentType] - SciPy accepts an array despite its scalar default.
            np.r_[np.ones(n), targets > 0],
        ),
        constraints=constraints,
        options=options,
    )
    seconds = perf_counter() - started
    status, message = getattr(result, "status", None), getattr(result, "message", None)
    if not isinstance(message, str) or not message:
        raise CertificateError("solver result has no message")
    # SciPy can report a HiGHS node limit as status 4 rather than status 1.
    if (
        isinstance(status, (bool, np.bool_))
        or not isinstance(status, Integral)
        or not (status in (0, 1) or (status == 4 and "limit reached" in message.lower()))
    ):
        raise CertificateError(f"solver status {status}: {message}")
    raw = getattr(result, "x", None)
    if raw is None:
        raise CertificateError(f"solver has no incumbent: status {status}: {message}")
    raw = np.asarray(raw, dtype=float)
    if raw.shape != (n + f,) or not np.isfinite(raw).all():
        raise CertificateError("solver incumbent has invalid shape or non-finite values")
    rounded = np.rint(raw[:n])
    if np.any(np.abs(raw[:n] - rounded) > 1e-6) or np.any((rounded < 0) | (rounded > 1)):
        raise CertificateError("solver incumbent is not binary")
    plan = Plan(("protect", unit_id) for unit_id, chosen in zip(selectable, rounded, strict=True) if chosen)
    try:
        score = problem.score(plan, use_cache=False)
    except ValueError as exc:
        raise CertificateError(f"solver plan is invalid: {exc}") from exc
    objective = _result_number(result, "fun")
    if not math.isfinite(score.objective) or abs(-score.objective - objective) > 1e-9:
        raise CertificateError("problem shortfall and solver objective differ by more than 1e-9")
    # With no selectable units this is a continuous problem. SciPy omits MIP
    # fields, but an optimal LP status proves fun is its bound as well.
    bound = objective if n == 0 and status == 0 else _result_number(result, "mip_dual_bound")
    relative_gap = 0.0 if n == 0 and status == 0 else _result_number(result, "mip_gap")
    if bound > objective + 1e-9:
        raise CertificateError("solver bound is worse than its objective")
    if relative_gap < 0:
        raise CertificateError("solver relative gap must be nonnegative")
    return MilpResult(
        plan,
        score,
        1,
        seconds,
        objective,
        bound,
        objective - bound,
        relative_gap,
        int(status),
        message,
        MappingProxyType(limits),
    )


def regret_bracket(shortfall: float, result: MilpResult) -> tuple[float, float]:
    """Regret for a feasible plan scored as ``-problem.score(plan).objective``.

    Use the same problem as the certificate: [max(0, s-U), s-L]. A score below
    the bound by more than 1e-9 is inconsistent and raises; roundoff is retained.
    """
    if (
        isinstance(shortfall, (bool, np.bool_))
        or not isinstance(shortfall, Real)
        or not math.isfinite(shortfall)
        or shortfall < 0
    ):
        raise CertificateError("plan shortfall must be finite and nonnegative")
    if shortfall < result.bound - 1e-9:
        raise CertificateError("plan shortfall is below the solver bound")
    return max(0.0, shortfall - result.objective), shortfall - result.bound
