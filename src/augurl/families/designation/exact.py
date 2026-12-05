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

# Ten times the absolute gap of the solver, which the caller cannot set.
_TOLERANCE = 1e-5


class CertificateError(RuntimeError):
    """An error in a solver result, its feasibility checks or a regret bound."""


@dataclass(frozen=True)
class MilpResult(SolveResult):
    """A feasible designation plan with the solver's reported shortfall and bound.

    Attributes
    ----------
    plan : Plan
        Protection choices made by the solver, excluding initial reserves.
    score : Score
        Fresh score of the plan. Its objective is the negative of the plan's
        weighted shortfall.
    evaluations : int
        Number of plan scores requested to check the incumbent, one.
    seconds : float
        Time spent in the solver call, in seconds.
    objective : float
        Solver's weighted shortfall for the incumbent, checked against the
        problem score to absolute tolerance `1e-5`.
    bound : float
        Solver's lower bound on minimum weighted shortfall. The check
        accepts a bound up to `1e-5` above the incumbent objective. For
        an optimum with no selectable units, the objective supplies the bound.
    gap : float
        Raw difference `objective - bound`, which can be slightly negative
        within the bound check's tolerance.
    relative_gap : float
        Relative gap reported by the solver, or zero for an optimal problem
        with no selectable units.
    status : int
        SciPy solver status for an optimum or an accepted limit stop.
    message : str
        Solver's explanation of its status.
    limits : Mapping
        Time limit in seconds, node limit and requested relative gap of zero.
        An unset time or node limit is recorded as `None`.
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
    """Minimise weighted target shortfall under the acquisition budget.

    Parameters
    ----------
    problem : Problem
        Designation problem with habitat amounts and matching shortfall
        targets, built-in protection, one money account and no action horizon.
        Initial reserves contribute habitat without acquisition costs.
    time_limit : float or None, optional
        Finite nonnegative solver time limit in seconds.
    node_limit : int or None, optional
        Maximum number of solver nodes, a nonnegative integer.

    Returns
    -------
    MilpResult
        Checked incumbent and its bound. A limit stop can return a feasible
        plan with a remaining gap. The solver's objective and the negative
        of the plan's fresh score must agree to within `1e-5`.

    Raises
    ------
    ValueError
        The problem does not fit the designation formulation or a limit has
        an invalid type or value.
    CertificateError
        The solver did not supply a usable incumbent and bound, or the
        feasibility, objective or bound checks failed.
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
    if not math.isfinite(score.objective) or abs(-score.objective - objective) > _TOLERANCE:
        raise CertificateError("problem shortfall and solver objective differ by more than 1e-5")
    # With no selectable units this is a continuous problem. SciPy omits MIP
    # fields, but an optimal LP status proves fun is its bound as well.
    bound = objective if n == 0 and status == 0 else _result_number(result, "mip_dual_bound")
    relative_gap = 0.0 if n == 0 and status == 0 else _result_number(result, "mip_gap")
    if bound > objective + _TOLERANCE:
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
    """Calculate the regret endpoints for a feasible plan's weighted shortfall.

    Parameters
    ----------
    shortfall : float
        Nonnegative weighted shortfall of the plan, equal to the negative
        of its problem objective.
    result : MilpResult
        Checked minimisation result for the same problem.

    Returns
    -------
    tuple[float, float]
        The first endpoint is `max(0, shortfall - result.objective)`. The
        second is the signed difference `shortfall - result.bound`. The
        checks allow an absolute tolerance of `1e-5`, so the second value
        can be negative or fall below the first.

    Raises
    ------
    CertificateError
        The supplied shortfall is invalid or falls below the solver's bound
        by more than `1e-5`.
    """
    if (
        isinstance(shortfall, (bool, np.bool_))
        or not isinstance(shortfall, Real)
        or not math.isfinite(shortfall)
        or shortfall < 0
    ):
        raise CertificateError("plan shortfall must be finite and nonnegative")
    if shortfall < result.bound - _TOLERANCE:
        raise CertificateError("plan shortfall is below the solver bound")
    return max(0.0, shortfall - result.objective), shortfall - result.bound
