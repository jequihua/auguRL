"""Compare pixel updates and full scores on generated landscapes."""

import math
from collections import Counter
from contextlib import closing
from unittest.mock import Mock

import numpy as np
import pytest
from scipy import ndimage

from augurl.core import Budget, Landscape, SetLayers, Units
from augurl.families.connectivity import adapter, reference, training_recipe
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.problem import Problem


def _problem(habitat, resistance, cells, distance, cutoff):
    landscape = connectivity_landscape(habitat, resistance, 1)
    return Problem(
        landscape,
        Units(landscape.shape),
        {"restore": Restore(set(cells), 1)},
        Budget({"selections": len(cells)}),
        ReferenceEvaluator(training_recipe(distance, 0.5, min_probability=cutoff)),
    )


def test_successive_restorations_match_full_scores():
    rng = np.random.default_rng(42)
    routes = Counter()
    for case in range(200):
        shape = tuple(rng.integers(6, 15, size=2))
        habitat = np.zeros(shape, dtype=bool)
        count = rng.integers(math.ceil(0.05 * habitat.size), math.floor(0.30 * habitat.size) + 1)
        habitat.flat[rng.choice(habitat.size, count, replace=False)] = True
        resistance = rng.integers(2, rng.choice([8, 40, 400]) + 1, size=shape).astype(float)
        resistance[habitat] = 1
        candidates = np.flatnonzero(~habitat)
        if case % 5 == 0:
            barriers = rng.choice(candidates, round(0.1 * candidates.size), replace=False)
            resistance.flat[barriers] = np.nan
        cells = rng.choice(np.flatnonzero(~habitat & np.isfinite(resistance)), 3, replace=False).tolist()
        distance = int(rng.choice([3, 10, 40, 200]))
        with closing(_problem(habitat, resistance, cells, distance, 0.001)) as problem:
            previous = problem.initial_score
            for cell in cells:
                plan = problem.apply(previous.plan, ("restore", cell))
                updated = problem.score(plan, previous=previous)
                full = problem.score(plan, use_cache=False)
                for name in ("PC", "EC", "N"):
                    expected = pytest.approx(full.indicators.values[name], rel=1e-12, abs=0)
                    assert updated.indicators.values[name] == expected, (case, cell, name)
                routes[updated.indicators.route] += 1
                previous = updated
    print(f"reference-local={routes['reference-local']}, reference={routes['reference']}")
    assert routes["reference-local"] >= 60
    assert routes["reference-local"] + routes["reference"] == 600


def _changed_landscape(rng):
    shape = tuple(rng.integers([2, 2], [7, 9]))
    levels = np.array([1.0, 2.0, 5.0, 12.0])
    res_b = rng.choice([*levels, np.nan], shape)
    cap_b = rng.choice([0.0, 0.0, 0.0, 1.0, 3.0], shape)
    cap_b[np.isnan(res_b)] = 0
    cap_a, res_a = cap_b.copy(), res_b.copy()
    cells = rng.choice(res_b.size, rng.integers(1, 4), replace=False)
    for cell in cells:
        edit = rng.integers(3)
        if np.isnan(res_b.flat[cell]):
            res_a.flat[cell] = rng.choice(levels)
        elif edit == 0:
            res_a.flat[cell] = rng.choice(levels[levels != res_b.flat[cell]])
        elif edit == 1:
            res_a.flat[cell] = np.nan
            cap_a.flat[cell] = 0
        else:
            cap_a.flat[cell] = 1 if cap_b.flat[cell] == 0 else 0
    changed = np.zeros(shape, dtype=bool)
    changed.flat[cells] = True
    return cap_b, res_b, cap_a, res_a, changed


def test_cost_windows_match_full_differences_and_tight_windows_can_fail():
    rng = np.random.default_rng(42)
    tight_failures = 0
    for case in range(2000):
        cap_b, res_b, cap_a, res_a, changed = _changed_landscape(rng)
        distance = float(rng.choice([1.5, 3, 7, 15, 30, 60]))
        evaluator = ReferenceEvaluator(training_recipe(distance, 0.5, min_probability=0.5))
        kernel, cutoff = evaluator.kernel, evaluator.min_probability
        reach = kernel.reach(cutoff)
        before = reference.connectivity(cap_b, res_b, 1, kernel, min_probability=cutoff).numerator
        after = reference.connectivity(cap_a, res_a, 1, kernel, min_probability=cutoff).numerator
        tolerance = 1e-9 * max(before, after)
        window = reference.change_window(changed, res_b, res_a, reach, max(changed.shape))
        delta = reference.connectivity_change_in_window(
            cap_b, res_b, cap_a, res_a, kernel, min_probability=cutoff, window=window
        )
        assert abs(delta - (after - before)) <= tolerance, case

        near = ndimage.binary_dilation(changed, structure=np.ones((3, 3), dtype=bool))
        (tight,) = ndimage.find_objects(near, max_label=1)
        tight_delta = reference.connectivity_change_in_window(
            cap_b, res_b, cap_a, res_a, kernel, min_probability=cutoff, window=(tight, near[tight])
        )
        if abs(tight_delta - (after - before)) > tolerance:
            tight_failures += 1
    assert tight_failures > 0


def test_a_change_counts_the_pair_at_the_exact_reach_as_two_full_scores_do():
    # From the restored cell the path to the nearest habitat cell sums to 0.6000000000000001, from that cell to 0.6.
    resistance = np.array([[0.1, 0.1, 0.3, 0.3, 20.0, 1.0, 20.0, 1.0]])
    before = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]])
    after = before.copy()
    after[0, 0] = 1.0
    kernel = reference.Kernel(0.6, 0.5)
    assert kernel.reach(0.5) == 0.6
    assert reference.reach_in_cells(0.6, resistance) < resistance.shape[1]
    scores = [reference.connectivity(cap, resistance, 1, kernel, min_probability=0.5) for cap in (before, after)]
    assert [score.numerator for score in scores] == pytest.approx([3.0, 4.5])
    change = reference.connectivity_change(before, resistance, after, resistance, kernel, min_probability=0.5)
    assert change == pytest.approx(1.5)


def test_raster_bound_selects_cost_window(monkeypatch):
    resistance = np.ones((4, 12))
    changed = np.zeros(resistance.shape, dtype=bool)
    changed[1, 2] = True
    by_cost = Mock(wraps=reference._window_by_cost)
    monkeypatch.setattr(reference, "_window_by_cost", by_cost)

    win, near = reference.change_window(changed, resistance, resistance, 1.5, 3)
    by_cost.assert_not_called()
    assert win == (slice(0, 4), slice(0, 9))
    expected = np.zeros((4, 9), dtype=bool)
    expected[:3, 1:4] = True
    np.testing.assert_array_equal(near, expected)

    win, near = reference.change_window(changed, resistance, resistance, 1.5, 12)
    by_cost.assert_called_once_with(changed, resistance, resistance, 1.5)
    assert win == (slice(0, 3), slice(1, 4))
    np.testing.assert_array_equal(near, np.ones((3, 3), dtype=bool))


def test_zero_cutoff_uses_full_score_without_searching(monkeypatch):
    window = Mock(wraps=reference.change_window)
    by_cost = Mock(wraps=reference._window_by_cost)
    monkeypatch.setattr(reference, "change_window", window)
    monkeypatch.setattr(reference, "_window_by_cost", by_cost)
    with closing(_problem([[1, 0, 1]], [[1, 2, 1]], [1], 3, 0)) as problem:
        previous = problem.initial_score
        plan = problem.apply(previous.plan, ("restore", 1))
        assert problem.score(plan, previous=previous).indicators.route == "reference"
    window.assert_not_called()
    by_cost.assert_not_called()


def test_update_reaching_every_source_equals_full_score(monkeypatch):
    terms = Mock(wraps=adapter.updated_pixel_terms)
    monkeypatch.setattr(adapter, "updated_pixel_terms", terms)
    with closing(_problem([[1, 0, 1]], [[1, 2, 1]], [1], 3, 0.001)) as problem:
        previous = problem.initial_score
        plan = problem.apply(previous.plan, ("restore", 1))
        updated = problem.score(plan, previous=previous)
        assert updated.indicators.route == "reference-local"
        assert updated.indicators.values == problem.score(plan, use_cache=False).indicators.values
    terms.assert_called_once()


def _removal_problem(capacity, distance):
    habitat = capacity > 0
    landscape = Landscape(
        capacity.shape, 1, {"habitat": habitat, "capacity": capacity, "resistance": np.where(habitat, 1, np.nan)}
    )
    cells = set(np.flatnonzero(habitat).tolist())
    return Problem(
        landscape,
        Units(landscape.shape),
        {"set_layers": SetLayers(cells, {"capacity": 0})},
        Budget({"selections": len(cells)}),
        ReferenceEvaluator(training_recipe(distance, 0.5, min_probability=0.5)),
    )


@pytest.mark.parametrize("distance", [3, 16])
def test_removing_dominant_capacity_preserves_remaining_score(distance, monkeypatch):
    capacity = np.zeros((1, 9))
    capacity[0, [0, 4, 8]] = [1, 2.0**-30, 2.0**-30]
    terms = Mock(wraps=adapter.updated_pixel_terms)
    monkeypatch.setattr(adapter, "updated_pixel_terms", terms)
    with closing(_removal_problem(capacity, distance)) as problem:
        previous = problem.initial_score
        assert previous.indicators.values["N"] == 1
        plan = problem.apply(previous.plan, ("set_layers", 0))
        updated = problem.score(plan, previous=previous)
        full = problem.score(plan, use_cache=False)
        terms.assert_called_once()
        assert updated.indicators.route == "reference-local"
        assert updated.indicators.values["N"] == 2.0**-59
        for name in ("N", "PC", "EC"):
            assert updated.indicators.values[name] == full.indicators.values[name]


@pytest.mark.parametrize("distance", [16, 300])
def test_successive_capacity_removals_match_fresh_scores(distance):
    capacity = np.zeros((1, 277))
    capacity[0, ::4] = [1.1 * 0.8**i for i in range(70)]
    with closing(_removal_problem(capacity, distance)) as problem:
        previous = problem.initial_score
        for step in range(60):
            plan = problem.apply(previous.plan, ("set_layers", 4 * step))
            updated = problem.score(plan, previous=previous)
            full = problem.score(plan, use_cache=False)
            assert updated.indicators.route == "reference-local"
            for name in ("N", "PC", "EC"):
                assert updated.indicators.values[name] == full.indicators.values[name], (step, name)
            previous = updated
