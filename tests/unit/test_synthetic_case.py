from contextlib import closing

import numpy as np
import pytest

from augurl.core import Plan
from augurl.families.connectivity.recipe import training_recipe
from augurl.io import load_problem
from augurl.io.footprints import read_candidates
from augurl.io.synthetic import write_synthetic_case
from augurl.solve.baselines import greedy, random_plan


@pytest.fixture
def problem(tmp_path):
    case = write_synthetic_case(tmp_path / "case", size=5, seed=17)
    with closing(load_problem(case, 2, training_recipe(), cache_dir=tmp_path / "cache")) as case_problem:
        yield case_problem


def test_generated_case_loads_with_separate_patches_and_candidates(problem):
    assert problem.landscape.shape == (5, 5)
    _, columns = np.nonzero(problem.landscape.layers["habitat"])
    assert sorted(columns) == [0, 4]
    assert problem.units.ids == (0, 1, 2, 3)
    np.testing.assert_array_equal(problem.units.fractions, np.ones(4))
    assert len(set(problem.units.cells)) == 4
    assert not problem.landscape.layers["habitat"].flat[problem.units.cells].any()


def test_same_seed_reproduces_cells_and_polygons(tmp_path):
    folders = [write_synthetic_case(tmp_path / name, size=3, seed=29) for name in ("first", "second")]
    with (
        closing(load_problem(folders[0], 1, training_recipe(), cache_dir=tmp_path / "cache-1")) as first,
        closing(load_problem(folders[1], 1, training_recipe(), cache_dir=tmp_path / "cache-2")) as second,
    ):
        np.testing.assert_array_equal(first.landscape.layers["habitat"], second.landscape.layers["habitat"])
        np.testing.assert_array_equal(first.landscape.layers["resistance"], second.landscape.layers["resistance"])
    polygons = [read_candidates(case / f"{case.name}_candidates.shp").polygons for case in folders]
    assert polygons[0] == polygons[1]


def test_generated_case_scores_a_restoration(problem):
    plan = problem.apply(Plan(), ("restore", 0))
    score = problem.score(plan)
    assert score.plan == plan
    assert score.state.balances == {"selections": 1}
    assert np.count_nonzero(score.state.layers["habitat"]) == 3
    assert score.objective == score.indicators.values["PC"]
    assert score.objective > problem.initial_score.objective


@pytest.mark.parametrize("solver", [greedy, random_plan])
def test_baseline_uses_the_generated_case_budget(problem, solver):
    result = solver(problem)
    assert len(result.plan.choices) == 2
    assert result.score.state.balances == {"selections": 0}
    assert result.score.objective == problem.score(result.plan).objective
