"""Run the case-training problem's empty plan through the real Graphab producer."""

from contextlib import closing

import pytest

from augurl.core import Plan
from augurl.families.connectivity import study_recipe
from augurl.io.synthetic import write_synthetic_case
from augurl.rl.case_features import case_problem_factory
from augurl.rl.case_settings import CaseTrainingSettings
from test_graphab_binding import HAVE_GRAPHAB, JAR, JAVA


@pytest.mark.skipif(not HAVE_GRAPHAB, reason="Graphab JAR or Java not found")
def test_case_training_problem_scores_empty_plan_with_graphab(tmp_path):
    settings = CaseTrainingSettings(
        case_folder=write_synthetic_case(tmp_path / "case", size=4, seed=42),
        run_folder=tmp_path / "run",
        budget=2,
        distance=1,
        probability=0.2,
        iterations=1,
        hours=1,
        producer="graphab",
        graphab_jar=JAR,
        java=JAVA,
    )
    with closing(case_problem_factory(settings, settings.run_folder)()) as problem:
        empty = problem.initial_score
        assert empty.plan == Plan()
        assert empty.indicators.route == "graphab"
        assert empty.indicators.recipe == study_recipe(1, 0.2).to_mapping()
        # No link meets the distance threshold. Only two unit-area self links contribute.
        assert empty.indicators.values["PC"] == 2 / 16**2
        assert empty.objective == empty.indicators.values["PC"]
