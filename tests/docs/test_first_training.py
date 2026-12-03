"""Check the commands and saved outputs of the first training lesson."""

import json


def test_training_commands_succeed(first_training):
    _, results = first_training
    for result in results:
        assert result.returncode == 0, (result.args, result.stdout, result.stderr)
    assert len(results) == 4


def test_continued_training_summary(first_training):
    run, _ = first_training
    summary = json.loads((run / "summary.json").read_bytes())
    assert summary["iterations"] == 2
    assert len(summary["launches"]) == 2
    assert summary["status"] == "finished"


def test_judging_publishes_plan_file(first_training):
    run, _ = first_training
    results = json.loads((run / "results.json").read_bytes())
    assert (run / results["plan_file"]).is_file()
