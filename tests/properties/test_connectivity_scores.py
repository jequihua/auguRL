import math
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from problems import connectivity_problem, drawn_actions

from augurl.core import Plan
from augurl.evaluate import check_evaluator
from augurl.families.connectivity import Kernel
from augurl.families.connectivity.adapter import ReferenceEvaluator


def plain_scores(state, distance_at_probability, probability):
    """Floyd–Warshall on traversable cells, followed by the ordered habitat-pair sum."""
    resistance = state.layers["resistance"]
    rows, cols = resistance.shape
    distances = np.full((resistance.size, resistance.size), math.inf)
    for row, col in np.ndindex(resistance.shape):
        if np.isnan(resistance[row, col]):
            continue
        source = row * cols + col
        distances[source, source] = 0
        for dr, dc in product((-1, 0, 1), repeat=2):
            nr, nc = row + dr, col + dc
            if (dr, dc) == (0, 0) or not (0 <= nr < rows and 0 <= nc < cols) or np.isnan(resistance[nr, nc]):
                continue
            length = 1.4142136 if dr and dc else 1
            distances[source, nr * cols + nc] = length * (resistance[row, col] + resistance[nr, nc]) / 2
    for via in range(resistance.size):
        distances = np.minimum(distances, distances[:, via, None] + distances[None, via, :])

    habitat = np.flatnonzero(state.layers["habitat"])
    area = state.cell_size**2
    numerator = math.fsum(
        area**2 * probability ** (distances[i, j] / distance_at_probability) for i, j in product(habitat, repeat=2)
    )
    return {"N": numerator, "PC": numerator / (rows * cols * area) ** 2, "EC": math.sqrt(numerator)}


def scoring_problem(draw):
    problem = connectivity_problem(draw, min_choices=1)
    kernel = Kernel(draw(st.integers(1, 16)), draw(st.integers(1, 9)) / 10)
    return replace(problem, evaluator=ReferenceEvaluator(kernel)), kernel


@given(st.data())
def test_exact_scores_match_plain_all_pairs(data):
    problem, kernel = scoring_problem(data.draw)
    selected = Plan(drawn_actions(problem, data.draw, minimum=1))
    for plan in (Plan(), selected):
        score = problem.score(plan)
        expected = plain_scores(score.state, kernel.d, kernel.p)
        assert dict(score.indicators.values) == pytest.approx(expected, rel=1e-9, abs=0)


@given(st.data())
def test_evaluator_repeats_and_updates(data):
    problem, kernel = scoring_problem(data.draw)
    plans = (Plan(), Plan(drawn_actions(problem, data.draw, minimum=1)[:3]))
    cutoff = data.draw(st.integers(1, 9)) / 10
    truncated = replace(problem, evaluator=ReferenceEvaluator(kernel, min_probability=cutoff))
    for case in (problem, truncated):
        assert callable(case.evaluator.evaluate_addition)
        check_evaluator(case, plans, full_rel_tol=0, full_abs_tol=0, update_rel_tol=1e-9, update_abs_tol=0)


@given(st.data())
def test_cutoff_loss_within_reported_bound(data):
    problem, kernel = scoring_problem(data.draw)
    plan = Plan(drawn_actions(problem, data.draw))
    cutoff = data.draw(st.integers(1, 9)) / 10
    truncated = replace(problem, evaluator=ReferenceEvaluator(kernel, min_probability=cutoff))
    exact = problem.score(plan).indicators.values["N"]
    result = truncated.score(plan).indicators
    assert 0 <= exact - result.values["N"] <= result.error_bounds["N"]


@given(st.data())
def test_pc_and_ec_within_static_references(data):
    problem, _ = scoring_problem(data.draw)
    score = problem.score(Plan(drawn_actions(problem, data.draw)))
    for name in ("PC", "EC"):
        assert score.indicators.values[name] <= problem.signal_references[name] * (1 + 1e-9)


@given(st.data())
def test_restoration_at_minimum_resistance_preserves_or_increases_n(data):
    problem, _ = scoring_problem(data.draw)
    actions = drawn_actions(problem, data.draw, minimum=1)
    before = Plan(actions[:-1])
    after = problem.apply(before, actions[-1])
    assert problem.interventions["restore"].habitat_resistance <= np.nanmin(problem.render(before).layers["resistance"])
    baseline = problem.score(before).indicators.values["N"]
    assert problem.score(after).indicators.values["N"] >= baseline * (1 - 1e-9)
