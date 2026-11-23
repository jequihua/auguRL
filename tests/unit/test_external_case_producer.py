"""Use the same independently named producer in workers, first gains and judging."""

import json
import os
import pickle
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from ray.rllib.core.columns import Columns

from augurl.io.synthetic import write_synthetic_case
from augurl.rl.case_features import case_problem_factory, prepare_case
from augurl.rl.case_judging import judge_case
from augurl.rl.case_settings import CaseTrainingSettings


@pytest.fixture
def settings(tmp_path):
    return CaseTrainingSettings(
        case_folder=write_synthetic_case(tmp_path / "case", size=5, seed=42),
        run_folder=tmp_path / "run",
        budget=2,
        distance=6,
        iterations=1,
        hours=1,
        producer="case_test_producer:TestProducer",
        producer_options={"value": {"list": [True, 1, None, "worker"]}},
        feature_groups=("first_gain",),
    )


def test_external_producer_in_second_process(settings, tmp_path):
    worker = tmp_path / "worker"
    worker.mkdir()
    factory = case_problem_factory(settings, settings.run_folder)
    program = dedent("""
        import json
        import os
        import pickle
        import sys
        from contextlib import closing

        factory = pickle.load(sys.stdin.buffer)
        with closing(factory()) as problem:
            producer = problem.evaluator
            assert producer.created_pid == os.getpid()
            assert type(producer).__module__ == "case_test_producer"
            assert problem.initial_score.indicators.route == "case_test"
            print(json.dumps(producer.value, sort_keys=True))
        assert "ray" not in sys.modules and "torch" not in sys.modules
    """)
    search_path = os.pathsep.join(filter(None, (str(Path(__file__).resolve().parent), os.environ.get("PYTHONPATH"))))
    result = subprocess.run(
        [sys.executable, "-c", program],
        cwd=worker,
        env={**os.environ, "PYTHONPATH": search_path},
        input=pickle.dumps(factory),
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    assert result.stdout.decode().strip() == json.dumps(settings.producer_options["value"], sort_keys=True)


def test_external_first_gains_and_judging(settings, monkeypatch, capsys):
    run = settings.run_folder
    prepare_case(settings)
    gains = json.loads((run / "first_gains.json").read_bytes())
    # Two, three and four one-metre habitat cells on 25 cells. Widen each
    # float32 result exactly as float() does, preserving its rounding.
    empty, singleton, final = (np.float32(count**2) / 25 / 25 for count in (2, 3, 4))
    assert gains["empty_objective"] == float(empty)
    assert gains["gains"] == [float((singleton - empty) / empty)] * 4
    _, features = prepare_case(settings, reuse_gains=True)
    assert features.initial_objective == gains["empty_objective"]
    assert features.gains == tuple(gains["gains"])

    checkpoint = "checkpoints/iteration_0001"
    (run / checkpoint).mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps({"checkpoint": checkpoint, "iterations": 1}))
    (run / "iterations").mkdir()
    (run / "iterations" / "0001.json").write_text('{"iteration": 1}')
    (run / "settings.json").write_text(settings.model_dump_json())
    policy = Mock()
    policy.forward_inference.return_value = {Columns.ACTION_DIST_INPUTS: torch.arange(4)[None]}
    monkeypatch.setattr("augurl.rl.case_judging.RLModule.from_checkpoint", Mock(return_value=policy))
    judge_case(run, draws=0, random_plans=0, use_graphab=False)

    result = json.loads((run / "results.json").read_bytes())
    assert result["producer"] == settings.producer
    assert result["recipes"] == {"training": None}
    assert set(result["baseline"]) == {"training"}
    assert result["baseline"]["training"]["PC"] == gains["empty_objective"]
    (plan,) = result["plans"]
    assert plan["polygons"] == [3, 2]
    assert set(plan["scores"]) == {"training"}
    assert plan["scores"]["training"]["PC"] == float(final)
    assert plan["scores"]["training"]["gain_percent"] == 300.0
    assert plan["scores"]["training"]["route"] == "case_test"
    table = (run / result["table_file"]).read_text()
    assert table == capsys.readouterr().out
    assert table.splitlines()[-1].split("\t")[:5] == ["preferred_policy", "-", "training", f"{float(final):.8g}", "300"]
