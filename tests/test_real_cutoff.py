"""Fixed-graph cutoff bounds follow scored capacity."""

import math
from dataclasses import replace

import pytest

from augurl.core import Budget, Plan, Protect, Units
from augurl.families.connectivity import training_recipe
from augurl.families.connectivity.fixed_graph import FixedGraphEvaluator
from augurl.families.connectivity.landscape import connectivity_landscape
from augurl.problem import Problem


def test_fixed_graph_bounds_follow_scored_capacity_and_result_validation():
    landscape = connectivity_landscape([[1, 0, 1]], [[1, 500, 1]], 2)
    for mode in ("all_habitat", "protected_habitat"):
        for cutoff in (0, 0.001):
            problem = Problem(
                landscape,
                Units(landscape.shape),
                {"protect": Protect({0, 2})},
                Budget({"selections": 2}),
                FixedGraphEvaluator(training_recipe(100, 0.01, min_probability=cutoff), capacity_mode=mode),
            )
            try:
                for selected in ((), (0,), (0, 2)):
                    result = problem.score(Plan(("protect", uid) for uid in selected)).indicators
                    total = 8 if mode == "all_habitat" else 4 * len(selected)
                    bound = cutoff * total**2
                    assert result.recipe["min_probability"] == cutoff
                    assert result.error_bounds["N"] == bound
                    assert result.error_bounds["PC"] == bound / 12**2
                    assert result.error_bounds["EC"] == pytest.approx(
                        math.sqrt(result.values["N"] + bound) - result.values["EC"], abs=1e-14
                    )
                original = dict(result.error_bounds)
                snapshot = replace(result, error_bounds=original)
                original["N"] = 999
                assert snapshot.error_bounds["N"] == bound
                with pytest.raises(TypeError):
                    snapshot.error_bounds["N"] = 999
                for bad in (-1, float("nan"), float("inf")):
                    with pytest.raises(ValueError, match="error bounds"):
                        replace(result, error_bounds={**result.error_bounds, "N": bad})
                with pytest.raises(ValueError, match="error bounds"):
                    replace(result, error_bounds={**result.error_bounds, "unknown": 0})
                if cutoff:
                    for missing in ("N", "PC", "EC"):
                        with pytest.raises(ValueError, match="missing cutoff error bounds"):
                            replace(
                                result,
                                error_bounds={
                                    key: value for key, value in result.error_bounds.items() if key != missing
                                },
                            )
            finally:
                problem.close()
