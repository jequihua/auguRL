"""Score the same three seeded plans through the public agreement command."""

import json
import subprocess
import sys
from contextlib import closing
from dataclasses import replace

import pytest

from augurl.core import Plan
from augurl.families.connectivity import ConnectivityRecipe
from augurl.io import load_problem
from augurl.io.synthetic import write_synthetic_case
from test_graphab_binding import HAVE_GRAPHAB, JAR, JAVA


@pytest.mark.skipif(not HAVE_GRAPHAB, reason="Graphab JAR or Java not found")
def test_agree_writes_scores_and_ranks_for_the_sampled_plans(tmp_path):
    case = write_synthetic_case(tmp_path / "case", size=5, seed=42)
    config = tmp_path / "settings.yaml"
    config.write_text(
        """\
case_folder: case
run_folder: run
budget: 2
distance: 6
probability: 0.5
cutoff: 0.3
patches: block
block_size: 3
min_patch_area: 0.00005
graphab_link_set: complete
graphab_max_cost: none
graphab_threshold: none
seed: 43
iterations: 1
hours: 1
""",
        encoding="utf-8",
    )
    output = tmp_path / "agreement.json"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "augurl",
            "agree",
            config,
            "--plans",
            "3",
            "--output",
            output,
            "--graphab-jar",
            JAR,
            "--java",
            JAVA,
        ],
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(output.read_bytes())
    assert result["count"] == 3
    assert result["spearman"] == pytest.approx(1)
    assert result["same_best_plan"] is True
    assert result["one_exchange"] == 0.5
    for name in ("spearman", "same_best_plan", "one_exchange"):
        assert name in completed.stdout

    # Complete, unlimited links allow a second full reference evaluation to
    # check each Graphab score without starting another Graphab project.
    exact = ConnectivityRecipe(6, 0.5, patches="block", block_size=3, minarea=0.00005)
    training = replace(exact, min_probability=0.3)
    assert result["recipes"] == {"training": training.to_mapping(), "graphab": exact.to_mapping()}
    expected_plans = [(43, [2, 1]), (44, [2, 0]), (45, [3, 1])]
    with closing(load_problem(case, 2, training)) as trainer, closing(load_problem(case, 2, exact)) as comparison:
        for row, (seed, polygons) in zip(result["plans"], expected_plans, strict=True):
            assert row["seed"] == seed
            assert row["polygons"] == polygons
            plan = Plan(tuple(("restore", unit) for unit in polygons))
            assert row["training_pc"] == pytest.approx(trainer.score(plan, use_cache=False).objective, abs=0, rel=1e-9)
            assert row["graphab_pc"] == pytest.approx(
                comparison.score(plan, use_cache=False).objective, abs=0, rel=1e-9
            )
