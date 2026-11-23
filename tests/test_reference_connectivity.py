"""Tests of the Python connectivity evaluator. They need numpy and scipy only.

Run with pytest, or directly:  python tests/test_reference_connectivity.py
"""

import json
import math
from pathlib import Path

import numpy as np

from augurl.families.connectivity import Kernel, connectivity, connectivity_change
from augurl.families.connectivity.fixed_graph import FixedGraph

FIXTURES = json.loads((Path(__file__).parent / "fixtures" / "graphab_2_8_8.json").read_text())["cases"]


def arr(rows):
    return np.array([[np.nan if v is None else v for v in row] for row in rows], float)


def close(a, b, rel=1e-9):
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-300)


def random_landscape(seed, shape=(40, 50), habitat=0.25):
    rng = np.random.default_rng(seed)
    cap = np.where(rng.random(shape) < habitat, 100.0, 0.0)
    res = np.where(cap > 0, 1.0, rng.choice([2.0, 5.0, 20.0], shape))
    return cap, res


def test_matches_stored_graphab_results():
    """Same PC (and EC) as Graphab 2.8.8 on every stored case, including barriers and supplied capacities."""
    for case in FIXTURES:
        got = connectivity(
            arr(case["capacity"]), arr(case["resistance"]), case["cell_size"], Kernel(case["d"], case["p"])
        )
        assert close(got.pc, case["pc"]), (case["name"], got.pc, case["pc"])
        if "ec" in case:
            assert close(got.ec, case["ec"]), (case["name"], got.ec, case["ec"])


def test_no_habitat_and_one_cell():
    res = np.ones((6, 8))
    k = Kernel(10, 0.5)
    assert connectivity(np.zeros((6, 8)), res, 10.0, k).numerator == 0.0
    one = np.zeros((6, 8))
    one[2, 3] = 100.0
    got = connectivity(one, res, 10.0, k)
    assert got.numerator == 100.0**2 and close(got.pc, 100.0**2 / (48 * 100.0) ** 2) and got.ec == 100.0


def test_cutoff_is_a_bounded_underestimate_and_tiles_do_not_matter():
    cap, res = random_landscape(1)
    k = Kernel(4, 0.5)
    exact = connectivity(cap, res, 10.0, k)
    for eps in (1e-2, 1e-4, 1e-8):
        cut = connectivity(cap, res, 10.0, k, min_probability=eps)
        assert cut.numerator <= exact.numerator * (1 + 1e-12)
        assert exact.numerator - cut.numerator <= cut.max_underestimate
        for tile in (5, 16, 64):
            assert close(connectivity(cap, res, 10.0, k, min_probability=eps, tile=tile).numerator, cut.numerator)
    assert close(connectivity(cap, res, 10.0, k, min_probability=1e-300).numerator, exact.numerator)


def test_change_equals_difference_of_two_full_evaluations():
    """Restoring a block (new habitat, lower resistance), with and without a cutoff."""
    k = Kernel(1.5, 0.5)  # short reach, so the cutoff cases search locally
    for seed, eps in ((2, 0.0), (3, 1e-3), (4, 1e-6)):
        cap, res = random_landscape(seed, shape=(60, 80))
        cap2, res2 = cap.copy(), res.copy()
        cap2[18:22, 20:25] = 100.0
        res2[18:22, 20:25] = 1.0
        full = (
            connectivity(cap2, res2, 10.0, k, min_probability=eps).numerator
            - connectivity(cap, res, 10.0, k, min_probability=eps).numerator
        )
        local = connectivity_change(cap, res, cap2, res2, k, min_probability=eps)
        assert full > 0 and close(local, full, 1e-9), (seed, eps, local, full)
    assert connectivity_change(cap, res, cap, res, k, min_probability=1e-3) == 0.0


def test_fixed_graph_scores_many_capacity_vectors():
    """One graph build, many plans: same numbers as full evaluations, and the parts add up."""
    cap, res = random_landscape(5, shape=(20, 24))
    k = Kernel(6, 0.5)
    graph = FixedGraph(cap > 0, res, k)
    rng = np.random.default_rng(6)
    for _ in range(4):
        protected = np.where((cap > 0) & (rng.random(cap.shape) < 0.4), cap, 0.0)
        unprotected = cap - protected
        assert close(graph.numerator(protected), connectivity(protected, res, 10.0, k).numerator)
        parts = graph.numerator(protected) + graph.numerator(unprotected) + 2 * graph.between(protected, unprotected)
        assert close(parts, graph.numerator(cap))
    for case in (c for c in FIXTURES if "nodes" in c):  # Graphab runs with capacities from a file
        g = FixedGraph(arr(case["nodes"]) > 0, arr(case["resistance"]), Kernel(case["d"], case["p"]))
        area = arr(case["capacity"]).size * case["cell_size"] ** 2
        assert close(g.numerator(arr(case["capacity"])) / area**2, case["pc"]), case["name"]


def test_bad_inputs_are_refused():
    cap = np.zeros((4, 4))
    cap[1, 1] = 1.0
    k = Kernel(5, 0.5)
    for bad in (np.zeros((4, 4)), -np.ones((4, 4))):  # Graphab also aborts on zero or negative cost
        try:
            connectivity(cap, bad, 10.0, k)
        except ValueError:
            continue
        raise AssertionError("zero or negative resistance was accepted")
    barrier = np.ones((4, 4))
    barrier[1, 1] = np.nan
    try:
        connectivity(cap, barrier, 10.0, k)
    except ValueError:
        pass
    else:
        raise AssertionError("habitat on a barrier was accepted")
    assert math.isinf(Kernel(5, 0.5).reach(0.0))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
