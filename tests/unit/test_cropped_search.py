"""Searches cropped to the cells within reach of a square of sources give the terms of whole searches."""

import numpy as np
import pytest

from augurl.families.connectivity import reference


def _grid(seed, shape, barriers, share=0.05):
    rng = np.random.default_rng(seed)
    res = rng.choice([1.0, 1.0, 3.0, 20.0], size=shape)
    if barriers:
        res[rng.random(shape) < 0.3] = np.nan
    cap = np.where((rng.random(shape) < share) & np.isfinite(res), 1.0, 0.0)
    return cap, res


def _terms_both_ways(monkeypatch, graph, cap, alpha, limit):
    sources = np.flatnonzero(cap)
    cropped = reference._source_terms(graph, cap, sources, alpha, limit)
    with monkeypatch.context() as patch:
        patch.setattr(reference, "CROP_MIN_CELLS", graph.shape[0])
        whole = reference._source_terms(graph, cap, sources, alpha, limit)
    return cropped, whole


@pytest.mark.parametrize(
    ("seed", "barriers", "limit", "share"),
    [
        (1, False, 12.0, 0.05),
        (2, True, 12.0, 0.05),
        (3, False, 40.0, 0.05),
        (4, True, 40.0, 0.05),
        (5, True, np.inf, 0.01),
    ],
)
def test_cropped_terms_equal_whole_graph_terms(monkeypatch, seed, barriers, limit, share):
    cap, res = _grid(seed, (140, 120), barriers, share)
    assert cap.size > reference.CROP_MIN_CELLS
    cropped, whole = _terms_both_ways(monkeypatch, reference.grid_graph(res), cap, 0.05, limit)
    assert np.count_nonzero(whole) > 0
    assert np.array_equal(cropped, whole)


@pytest.mark.parametrize(("shape", "marking_searches"), [((128, 128), False), ((128, 129), True)])
def test_graphs_up_to_the_limit_are_searched_whole(monkeypatch, shape, marking_searches):
    cap, res = _grid(6, shape, False)
    native = reference.dijkstra
    marking = []

    def search(*args, **kwargs):
        marking.append(kwargs.get("min_only", False))
        return native(*args, **kwargs)

    monkeypatch.setattr(reference, "dijkstra", search)
    reference._source_terms(reference.grid_graph(res), cap, np.flatnonzero(cap), 0.05, 12.0)
    assert any(marking) == marking_searches


def test_no_sources_give_no_terms():
    cap, res = _grid(7, (140, 120), False)
    terms = reference._source_terms(reference.grid_graph(res), cap, np.array([], dtype=np.intp), 0.05, 12.0)
    assert terms.shape == (0,)


def test_cropped_block_terms_keep_the_free_edges_inside_patches(monkeypatch):
    rng = np.random.default_rng(8)
    habitat = rng.random((140, 120)) < 0.35
    res = np.where(habitat, 1.0, rng.choice([2.0, 5.0, 30.0], size=habitat.shape))
    cap, patches = reference.block_inputs(habitat.astype(float), res, habitat, 5, 1.0, None)
    graph = reference.grid_graph(res, patches)
    assert np.count_nonzero(graph.data == 0) > 0
    cropped, whole = _terms_both_ways(monkeypatch, graph, cap, 0.05, 12.0)
    assert np.array_equal(cropped, whole)
