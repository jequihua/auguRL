"""Plan sampling, rank statistics and dependencies of the case agreement check."""

import json
import os
import subprocess
import sys
from contextlib import closing
from math import sqrt
from unittest.mock import Mock, patch

import pytest
import yaml

from augurl.core import Budget, Plan, Units
from augurl.families.connectivity import Kernel
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.io.synthetic import write_synthetic_case
from augurl.problem import Problem
from augurl.rl.case_agreement import _random_plan, _statistics, agree_case


def test_case_agreement_import_avoids_learning_libraries(tmp_path):
    script = """
import sys
import augurl.rl.case_agreement
loaded = [name for name in sys.modules if name.partition('.')[0] in {'gymnasium', 'ray', 'torch'}]
assert not loaded, loaded
"""
    result = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "training, graphab, correlation, same_best, exchange",
    [
        ([1, 2, 3], [10, 20, 60], 1, True, 0.5),
        ([1, 2, 3], [60, 20, 10], -1, False, 0.5),
        ([1, 2, 3, 4, 5], [1, 3, 2, 4, 5], 1 - 12 / 120, True, 0.1),
        ([1, 2, 2], [1, 3, 2], sqrt(3) / 2, False, 0.5),
        ([1, 3, 2], [1, 2, 2], sqrt(3) / 2, False, 0.5),
        ([1, 1, 3], [1, 1, 3], 1, True, 0.5),
    ],
)
def test_rank_agreement_and_best_plan(training, graphab, correlation, same_best, exchange):
    stats = _statistics(training, graphab)
    assert stats["spearman"] == pytest.approx(correlation)
    assert stats["same_best_plan"] is same_best
    assert stats["one_exchange"] == exchange


@pytest.mark.parametrize("training, graphab", [([2, 2, 2], [1, 2, 3]), ([1, 2, 3], [9, 9, 9])])
def test_constant_scores_make_agreement_undefined(training, graphab):
    with pytest.raises(ValueError, match="^agreement is undefined: all plans score alike$"):
        _statistics(training, graphab)


@pytest.mark.parametrize("budget, expected", [(3, [9, 70, 42]), (6, [9, 70, 42, 20])])
def test_seeded_plan_uses_sorted_choices_until_budget_or_exhaustion(budget, expected):
    land = connectivity_landscape([[1, 0, 0, 0, 0]], [[1, 2, 2, 2, 2]], 1)
    units = Units(land.shape, ids=(5, 70, 42, 20, 9))
    with closing(
        Problem(
            land,
            units,
            {"restore": Restore(units.ids, 1)},
            Budget({"selections": budget}),
            ReferenceEvaluator(Kernel(1, 0.5)),
        )
    ) as problem:
        # With seed 42, choice draws indices 0, 2 and 1 from four, three and two choices.
        for _ in range(2):
            plan, polygons = _random_plan(problem, 42)
            assert list(polygons) == expected
            assert plan == Plan(("restore", unit) for unit in expected)
            assert not problem.available_actions(plan)


def test_constant_comparison_scores_each_plan_once_and_leaves_output_absent(tmp_path, monkeypatch):
    write_synthetic_case(tmp_path / "case", 5, 42)
    settings = tmp_path / "settings.yaml"
    settings.write_text(
        yaml.safe_dump(dict(case_folder="case", run_folder="run", budget=2, distance=6, iterations=1, hours=1))
    )
    output = tmp_path / "agreement.json"
    jar = tmp_path / "tool.jar"
    jar.touch()
    comparison = Mock()
    comparison.evaluate.return_value = Mock(values={"PC": 0.25})
    monkeypatch.setattr("augurl.rl.case_agreement.GraphabEvaluator", Mock(return_value=comparison))
    with patch.object(Problem, "score", autospec=True, side_effect=Problem.score) as score:
        with pytest.raises(ValueError, match="^agreement is undefined: all plans score alike$"):
            agree_case(settings, output, plans=3, graphab_jar=jar, java=sys.executable)
    assert score.call_count == 3
    assert all(call.kwargs["use_cache"] is False for call in score.call_args_list)
    assert comparison.evaluate.call_count == 3
    assert not output.exists()


@pytest.mark.parametrize("competing_writer", [False, True])
def test_agreement_creates_new_output_without_hard_links(tmp_path, monkeypatch, competing_writer):
    write_synthetic_case(tmp_path / "case", 5, 42)
    settings = tmp_path / "settings.yaml"
    settings.write_text(
        "case_folder: case\nrun_folder: run\nbudget: 2\ndistance: 6\nseed: 43\niterations: 1\nhours: 1\n"
    )
    output = tmp_path / "agreement.json"
    jar = tmp_path / "tool.jar"
    jar.touch()
    monkeypatch.setattr(os, "link", Mock(side_effect=OSError("hard links unavailable")))
    comparison = Mock()
    scores = iter([0.1, 0.2, 0.3])

    def evaluate(state):
        if competing_writer and not output.exists():
            output.write_bytes(b"other writer")
        return Mock(values={"PC": next(scores)})

    comparison.evaluate.side_effect = evaluate
    monkeypatch.setattr("augurl.rl.case_agreement.GraphabEvaluator", Mock(return_value=comparison))
    options = dict(plans=3, graphab_jar=jar, java=sys.executable)
    if competing_writer:
        with pytest.raises(FileExistsError):
            agree_case(settings, output, **options)
        assert output.read_bytes() == b"other writer"
    else:
        result = agree_case(settings, output, **options)
        assert json.loads(output.read_bytes()) == result
