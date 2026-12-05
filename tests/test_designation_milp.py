"""Designation MILP optima, certificate checks and regret arithmetic."""

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from augurl.core import Budget, Plan, Protect
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.families.designation import exact
from augurl.families.designation.exact import CertificateError, regret_bracket, solve_designation
from augurl.families.designation.problem import designation_problem, toy_designation_problem
from augurl.objective import Objective, Term
from augurl.problem import EndRule
from augurl.solve import enumerate_plans, rescore_plans


def test_milp_matches_enumeration_table_with_twenty_four_small_instances():
    rng = np.random.default_rng(42)
    cases = []
    for index in range(20):
        n = 3 + index % 10
        amounts = rng.integers(0, 7, size=(n, 3)).astype(float)
        costs = rng.integers(0, 5, size=n).astype(float)
        costs[0] = 0
        targets = {"zero": 0, "weighted": 8 + index % 4, "unreachable": amounts[:, 2].sum() + 1}
        cases.append(
            designation_problem(
                amounts,
                costs,
                targets,
                {"zero": 100, "weighted": 1, "unreachable": 3},
                int(costs.sum() // 4),
                initially_protected=[1] if index % 2 else [],
                excluded=[n - 1] if index % 3 else [],
            )
        )
    cases.extend(
        (
            designation_problem([[2], [5]], [0, 1], {"a": 0}, {"a": 0}, 0),
            designation_problem([[2], [5]], [9, 1], {"a": 10}, {"a": 1}, 0, initially_protected=[0], excluded=[0, 1]),
            designation_problem([[2], [5]], [0.1, 0.2], {"a": 10}, {"a": 1}, 0.3),
            designation_problem([[1e308, 0], [0, 4]], [0, 1], {"tiny": 1e-308, "a": 8}, {"tiny": 1e308, "a": 1e308}, 1),
        )
    )
    for index, problem in enumerate(cases):
        assert len(problem.units.ids) <= 12
        expected = enumerate_plans(problem)
        result = solve_designation(problem)
        assert result.status == 0, (index, result.message)
        assert result.objective == pytest.approx(-expected.score.objective, abs=1e-9, rel=0), index
        assert result.bound == pytest.approx(result.objective, abs=1e-9, rel=0), index
        assert result.score.objective == pytest.approx(-result.objective, abs=1e-9, rel=0)
        assert problem.score(result.plan, use_cache=False).objective == result.score.objective
        assert result.plan.choices <= {("protect", unit) for unit in problem.interventions["protect"].eligible}
        assert result.evaluations == 1
        assert math.isfinite(result.seconds)
        assert result.seconds >= 0
        assert result.gap == result.objective - result.bound
        assert result.relative_gap == pytest.approx(0, abs=1e-9)
        assert result.limits == {"time_limit": None, "node_limit": None, "mip_rel_gap": 0.0}
        problem.close()


def _problem_and_incumbent():
    problem = designation_problem([[8], [6], [4]], [4, 3, 1], {"a": 12}, {"a": 1}, 4)
    incumbent = dict(
        x=np.array([1.0, 0, 0, 1 / 3]),
        fun=1 / 3,
        mip_dual_bound=1 / 6,
        mip_gap=0.5,
        status=1,
        message="Time limit reached",
    )
    return problem, incumbent


def test_limit_certificate_options_and_regret_bracket_arithmetic(monkeypatch):
    problem, incumbent = _problem_and_incumbent()

    def check_status(status, message):
        def limited(*args, **kwargs):
            assert kwargs["options"] == {"time_limit": 2.5, "node_limit": 7, "mip_rel_gap": 0.0}
            return SimpleNamespace(**{**incumbent, "status": status, "message": message})

        monkeypatch.setattr(exact, "milp", limited)
        result = solve_designation(problem, time_limit=2.5, node_limit=7)
        assert result.plan == Plan({("protect", 0)})
        assert result.status == status
        assert result.message == message
        assert result.objective == 1 / 3
        assert result.bound == 1 / 6
        assert result.gap == 1 / 6
        assert result.relative_gap == 0.5
        assert result.limits == {"time_limit": 2.5, "node_limit": 7, "mip_rel_gap": 0.0}
        for plan, lower, upper in (
            (Plan(), 2 / 3, 5 / 6),
            (Plan({("protect", 0)}), 0, 1 / 6),
            (Plan({("protect", 1), ("protect", 2)}), 0, 0),
        ):
            bracket = regret_bracket(-problem.score(plan).objective, result)
            assert bracket[0] == pytest.approx(lower, abs=1e-15)
            assert bracket[1] == pytest.approx(upper, abs=1e-15)
        assert rescore_plans(problem, {"milp": result})[0]["objective"] == result.score.objective
        for invalid in (None, True, np.nan, np.inf, -1, 0):
            with pytest.raises(CertificateError, match="shortfall"):
                regret_bracket(invalid, result)

    for status, message in ((1, "Time limit reached"), (4, "Iteration limit reached")):
        check_status(status, message)


def test_certificate_accepts_small_differences_in_objective_and_bound(monkeypatch):
    problem, incumbent = _problem_and_incumbent()
    shortfall = -problem.score(Plan({("protect", 0)})).objective
    objective = shortfall + 5e-6
    bound = shortfall + 1e-5
    reported = SimpleNamespace(**{**incumbent, "fun": objective, "mip_dual_bound": bound})
    monkeypatch.setattr(exact, "milp", lambda *args, **kwargs: reported)
    result = solve_designation(problem)
    assert result.objective == objective
    assert result.bound == bound
    assert regret_bracket(bound - 5e-6, result)[1] == pytest.approx(-5e-6, rel=0, abs=1e-12)
    with pytest.raises(CertificateError, match="bound"):
        regret_bracket(bound - 2e-5, result)


def test_solver_returns_the_best_plan_with_a_rounded_objective():
    problem = toy_designation_problem(6162, 10, 4)
    result = solve_designation(problem)
    shortfall = -problem.score(result.plan).objective
    assert result.status == 0
    assert result.objective == pytest.approx(shortfall, rel=0, abs=1e-5)
    assert shortfall == pytest.approx(-enumerate_plans(problem).score.objective, rel=0, abs=1e-12)


def test_milp_rejects_missing_inconsistent_or_infeasible_certificates(monkeypatch):
    problem, incumbent = _problem_and_incumbent()
    cases = (
        ({"x": None}, "no incumbent"),
        ({"x": [1, 0]}, "shape"),
        ({"x": [np.nan, 0, 0, 0]}, "non-finite"),
        ({"x": [0.5, 0, 0, 0]}, "binary"),
        ({"x": [2, 0, 0, 0]}, "binary"),
        ({"x": [1, 1, 0, 0]}, "plan is invalid"),
        ({"fun": 1 / 3 + 2e-5}, "objective differ"),
        ({"mip_dual_bound": 1 / 3 + 2e-5}, "bound is worse"),
        ({"mip_gap": -1}, "gap"),
        ({"status": 2}, "status"),
        ({"status": 3}, "status"),
        ({"status": 4, "message": "Unknown error"}, "status"),
        ({"status": None}, "status"),
        ({"message": ""}, "message"),
    )
    cases += tuple(
        ({name: value}, name) for name in ("fun", "mip_dual_bound", "mip_gap") for value in (None, np.nan, np.inf, True)
    )

    def check_certificate(changes, message):
        monkeypatch.setattr(exact, "milp", lambda *a, **k: SimpleNamespace(**{**incumbent, **changes}))
        with pytest.raises(CertificateError, match=message):
            solve_designation(problem)

    for changes, message in cases:
        check_certificate(changes, message)


def test_milp_refuses_other_problem_families_and_invalid_limits():
    problem, _ = _problem_and_incumbent()
    unsupported = (
        object(),
        replace(problem, objective=Objective(terms=(Term("habitat:a"),))),
        replace(problem, end_rule=EndRule(1)),
        replace(problem, budget=Budget({"money": 4, "selections": 1})),
        replace(
            problem,
            landscape=connectivity_landscape([[1, 1, 1]], [[1, 1, 1]], 1),
            interventions={"restore": Restore({0}, 1, costs={"money": 1})},
        ),
        replace(problem, interventions={"protect": Protect({0, 1, 2}, costs={})}),
    )
    for other in unsupported:
        with pytest.raises(ValueError, match="requires a designation problem"):
            solve_designation(other)
    for name, invalid_values in (
        ("time_limit", (True, -1, np.nan, np.inf, "2")),
        ("node_limit", (True, -1, 1.5, np.nan, np.inf, "2")),
    ):
        for value in invalid_values:
            with pytest.raises(ValueError, match=name):
                solve_designation(problem, **{name: value})
