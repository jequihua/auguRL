"""One small external-program class scores a problem and reports useful failures."""

import sys
import tempfile
from contextlib import closing

import pytest

from augurl.core import Budget, Plan, Units
from augurl.evaluate.external import ExternalToolError, ExternalToolEvaluator, tool
from augurl.families.connectivity.landscape import Restore, cell_capacity, connectivity_landscape
from augurl.objective import Objective, Term
from augurl.problem import Problem


class DummyEvaluator(ExternalToolEvaluator):
    name, provides = "dummy", ("habitat_area",)
    units = {"habitat_area": "area"}

    def __init__(self, script=None, **kwargs):
        super().__init__(**kwargs)
        self.script = script or "from pathlib import Path; Path('result.txt').write_text(Path('input.txt').read_text())"
        self.folders = []

    def write_inputs(self, state, folder):
        self.folders.append(folder)
        (folder / "input.txt").write_text(str(cell_capacity(state).sum()))

    def command(self, folder):
        return [sys.executable, "-c", self.script]

    def read_outputs(self, folder):
        return {"habitat_area": float((folder / "result.txt").read_text())}


def problem(evaluator):
    landscape = connectivity_landscape([[1, 0, 1]], [[1, 20, 1]], 2)
    return Problem(
        landscape,
        Units(landscape.shape),
        {"restore": Restore({1}, 1)},
        Budget({"selections": 1}),
        evaluator,
        objective=Objective(terms=(Term("habitat_area", weight=0.5, direction="minimise"),)),
    )


def test_dummy_program_scores_problem_objective_and_cleans_fresh_folders(tmp_path):
    evaluator = DummyEvaluator(work_dir=tmp_path)
    instance = problem(evaluator)
    try:
        assert instance.initial_score.indicators.values == {"habitat_area": 8.0}
        assert instance.initial_score.objective == -4.0
        score = instance.score(Plan({("restore", 1)}))
        assert score.indicators.values == {"habitat_area": 12.0}
        assert score.objective == -6.0
        assert score.indicators.units == {"habitat_area": "area"}
        assert score.indicators.domain_area == 12.0
        assert score.indicators.route == "dummy"
        assert score.indicators.seconds > 0
        assert len(set(evaluator.folders)) == 2
        assert all(not folder.exists() for folder in evaluator.folders)
    finally:
        instance.close()


@pytest.mark.parametrize(
    "script, message, tail, timeout",
    (
        (
            "import sys; [print(f'line-{i}', flush=True) for i in range(15)]; "
            "print('failure detail', file=sys.stderr, flush=True); sys.exit(7)",
            "exit status 7",
            "\n".join([*(f"line-{i}" for i in range(4, 15)), "failure detail"]),
            60,
        ),
        ("import time; print('waiting', flush=True); time.sleep(5)", "timed out", "waiting", 3),
        ("print('no result written', flush=True)", "result.txt", "no result written", 60),
        (
            "from pathlib import Path; Path('result.txt').write_text('nan'); print('bad value')",
            "indicator 'habitat_area' must be finite\n",
            "bad value",
            60,
        ),
    ),
    ids=("nonzero-exit", "timeout", "missing-result", "invalid-result"),
)
def test_failures_include_command_and_output_and_remove_folder(tmp_path, script, message, tail, timeout):
    evaluator = DummyEvaluator(script, timeout=timeout, work_dir=tmp_path)
    with pytest.raises(ExternalToolError) as caught:
        problem(evaluator)
    assert caught.value.command == (sys.executable, "-c", script)
    assert caught.value.output_tail == tail
    assert sys.executable in str(caught.value)
    assert message in str(caught.value)
    assert len(evaluator.folders) == 1
    assert not evaluator.folders[0].exists()


def test_work_folder_removal_is_retried_after_permission_errors(tmp_path, monkeypatch):
    evaluator = DummyEvaluator(work_dir=tmp_path)
    with closing(problem(evaluator)) as instance:
        original_cleanup = tempfile.TemporaryDirectory.cleanup
        attempts = 0
        sleeps = []

        def cleanup(temporary):
            nonlocal attempts
            attempts += 1
            if attempts <= 2:
                raise PermissionError
            original_cleanup(temporary)

        monkeypatch.setattr(tool, "sleep", sleeps.append)
        monkeypatch.setattr(tempfile.TemporaryDirectory, "cleanup", cleanup)
        indicators = evaluator.evaluate(instance.render(Plan()))
        assert indicators.values == {"habitat_area": 8.0}
        assert not evaluator.folders[-1].exists()
        assert attempts == 3
        assert sleeps == [0.1, 0.1]


def test_work_folder_removal_raises_permission_error_after_the_deadline(tmp_path, monkeypatch):
    evaluator = DummyEvaluator(work_dir=tmp_path)
    with closing(problem(evaluator)) as instance:
        original_cleanup = tempfile.TemporaryDirectory.cleanup
        attempts = []
        sleeps = []

        def cleanup(temporary):
            error = PermissionError()
            attempts.append((temporary, error))
            raise error

        monkeypatch.setattr(tool, "sleep", sleeps.append)
        monkeypatch.setattr(tool, "monotonic", iter([0.0, 1.0, 6.0]).__next__)
        monkeypatch.setattr(tempfile.TemporaryDirectory, "cleanup", cleanup)
        try:
            with pytest.raises(PermissionError) as caught:
                evaluator.evaluate(instance.render(Plan()))
            assert len(attempts) == 2
            assert caught.value is attempts[-1][1]
            assert sleeps == [0.1]
        finally:
            if attempts:
                original_cleanup(attempts[-1][0])
