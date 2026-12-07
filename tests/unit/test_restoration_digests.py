"""Digests of the restoration features of three made-up cases, kept to show that their values do not change."""

import hashlib
import json
from contextlib import closing

import numpy as np
import pytest

from augurl.families.connectivity import training_recipe
from augurl.families.connectivity.features import RestorationFeatures
from augurl.io import load_problem
from augurl.io.synthetic import write_synthetic_case

CASES = [
    (5, 42, 2, "starting_cost", "633741f971aa0ec3"),
    (9, 7, {"money": 1200}, "grid", "7225a5c8e2dd1dd6"),
    (15, 3, {"money": 1200, "selections": 2}, "starting_cost", "c8663c0c9efa83c0"),
]


def digest(arrays):
    """The first 16 hexadecimal digits of SHA-256 over the values, each rounded to nine significant digits."""
    sha = hashlib.sha256()
    for array in arrays:
        sha.update(json.dumps([f"{value:.9g}" for value in array.ravel().tolist()]).encode())
    return sha.hexdigest()[:16]


@pytest.mark.parametrize(("size", "seed", "budget", "metric", "expected"), CASES)
def test_restoration_feature_digests(tmp_path, size, seed, budget, metric, expected):
    case = write_synthetic_case(tmp_path / "case", size=size, seed=seed)
    with closing(load_problem(case, budget, training_recipe(6, 0.01, min_probability=0.001))) as problem:
        features = RestorationFeatures(
            attributes=("restoration_cost",) if isinstance(budget, dict) else (), neighborhood_metric=metric
        )
        prepared = features.prepare(problem)
        start = problem.initial_score
        after = problem.score(start.plan.add(problem.available_actions(start.plan)[0]), previous=start)
        arrays = [
            prepared.rows,
            *(near.toarray() for near in prepared.neighborhoods),
            np.asarray(prepared.distances, dtype=float),
            np.asarray([prepared.evaluations], dtype=float),
            *features(problem, start),
            *features(problem, after),
        ]
    assert digest(arrays) == expected
