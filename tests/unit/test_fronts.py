"""Compare outcome vectors and measure how much of an exact front was found."""

from functools import partial
from math import inf, nan, nextafter

import pytest

from augurl.objective import Anchors, Aspirations
from augurl.solve import dominates, front, hypervolume, reached_share, regret, supported

PARCELS = [(10, 0), (4, 4), (0, 10)]
ASPIRATIONS = Aspirations((10, 10))
ANCHORS = Anchors((0, 0), (10, 10))


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ((2, 3), (2, 1), True),
        ((2, 3), (2, 3), False),
        ((1, 3), (2, 2), False),
        ((1, nextafter(1.0, inf)), (1, 1), True),
    ],
)
def test_dominance_requires_one_strict_gain_and_no_loss(a, b, expected):
    assert dominates(a, b) == expected


@pytest.mark.parametrize(
    ("vectors", "indices"),
    [
        ([(1, 3), (2, 2), (3, 1), (2, 2), (1, 1), (3, 0)], [0, 1, 2, 3]),
        ([], []),
    ],
)
def test_front_keeps_all_unbeaten_indices_in_input_order(vectors, indices):
    assert front(vectors) == indices


@pytest.mark.parametrize(
    ("vectors", "reference", "volume"),
    [
        ([(1, 3), (2, 2), (3, 1)], (0, 0), 6),
        ([(2, 1, 1), (1, 2, 1), (1, 1, 2)], (0, 0, 0), 4),
        ([(4, 5), (1, 9), (8, 1)], (1, 2), 9),
    ],
)
def test_hypervolume_measures_the_union_above_the_reference(vectors, reference, volume):
    assert hypervolume(vectors, reference) == volume


@pytest.mark.parametrize(
    ("vectors", "indices"),
    [
        (PARCELS, [0, 2]),
        ([(0, 2), (1, 1), (2, 0)], [0, 1, 2]),
        ([(1, 1), (0, 2), (0, 1), (2, 0), (1, 1)], [0, 1, 3, 4]),
        ([], []),
    ],
)
def test_supported_indices_keep_front_points_on_or_above_every_spanning_chord(vectors, indices):
    assert supported(vectors) == indices


@pytest.mark.parametrize(
    ("found", "exact", "share"),
    [
        ([(10, 0), (5, 5)], PARCELS, 2 / 3),
        ([(10, 0), (5, 5)], [*PARCELS, (4, 4)], 2 / 3),
        ([], PARCELS, 0.0),
    ],
)
def test_reached_share_counts_each_exact_outcome_once(found, exact, share):
    assert reached_share(found, exact) == share


@pytest.mark.parametrize(
    ("found", "expected"),
    [
        ([PARCELS[0], PARCELS[2]], pytest.approx(0.39, abs=1e-12)),
        (PARCELS, 0.0),
        ([], inf),
    ],
)
def test_regret_compares_the_best_aspiration_values(found, expected):
    assert regret(ASPIRATIONS, ANCHORS, found, PARCELS) == expected


@pytest.mark.parametrize("measure", [reached_share, partial(regret, ASPIRATIONS, ANCHORS)])
@pytest.mark.parametrize("found", [[], PARCELS])
def test_comparison_requires_a_nonempty_exact_front(measure, found):
    with pytest.raises(ValueError):
        measure(found, [])


@pytest.mark.parametrize(
    ("measure", "args"),
    [
        (dominates, ((0, 2), (1,))),
        (front, ([(0, 2), (1,)],)),
        (supported, ([(0, 2), (1,)],)),
        (hypervolume, ([(0, 2), (1,)], (0, 0))),
        (hypervolume, ([(1, 2, 3)], (0, 0))),
        (reached_share, ([(2, 2)], [(1,)])),
        (reached_share, ([], [(2, 2), (1,)])),
        (regret, (ASPIRATIONS, ANCHORS, [(1,)], PARCELS)),
    ],
)
def test_measures_reject_incompatible_outcome_dimensions(measure, args):
    with pytest.raises(ValueError):
        measure(*args)


@pytest.mark.parametrize(
    ("measure", "args"),
    [
        (supported, ([(1, 2, 3)],)),
        (hypervolume, ([(2,)], (0,))),
        (hypervolume, ([(1, 2, 3, 4)], (0, 0, 0, 0))),
    ],
)
def test_geometric_measures_require_their_supported_dimensions(measure, args):
    with pytest.raises(ValueError):
        measure(*args)


@pytest.mark.parametrize(
    ("measure", "args"),
    [
        (dominates, ((0, nan), (1, 1))),
        (dominates, ((0, 1), (1, inf))),
        (front, ([(2, -inf)],)),
        (supported, ([(2, nan)],)),
        (hypervolume, ([(0, inf)], (0, 0))),
        (hypervolume, ([], (0, nan))),
        (reached_share, ([(2, 2), (1, inf)], [(0, 0)])),
        (reached_share, ([], [(1, nan)])),
    ],
)
def test_vector_measures_reject_nonfinite_entries(measure, args):
    with pytest.raises(ValueError):
        measure(*args)
