"""Train and judge a small restoration policy with block patches."""

import json
import sys
from pathlib import Path

import yaml
from training_child import report_ray_starts, run_training_child

from augurl.io.synthetic import write_synthetic_case


def test_block_patch_training(tmp_path):
    write_synthetic_case(tmp_path / "case", size=5, seed=42)
    config = tmp_path / "train.yaml"
    config.write_text(
        yaml.safe_dump(
            dict(
                case_folder="case",
                run_folder="run",
                patches="block",
                block_size=3,
                budget=2,
                distance=6,
                iterations=2,
                hours=1,
                num_env_runners=0,
                train_batch_size=4,
                minibatch_size=4,
                num_epochs=1,
                hidden=8,
            )
        ),
        encoding="utf-8",
    )
    run_training_child([sys.executable, str(Path(__file__).resolve()), str(config)])
    folder = tmp_path / "run"
    summary = json.loads((folder / "summary.json").read_bytes())
    assert summary["status"] == "finished"
    assert summary["iterations"] == 2
    result = json.loads((folder / "results.json").read_bytes())
    assert result["graphab"]["status"] == "disabled"
    assert result["checkpoint"] == summary["checkpoint"]
    assert result["recipes"]["python_training"]["patches"] == "block"
    assert result["recipes"]["python_training"]["block_size"] == 3


if __name__ == "__main__":
    from augurl.rl.case_judging import judge_case
    from augurl.rl.case_training import train_from_yaml

    with report_ray_starts():
        settings, _ = train_from_yaml(Path(sys.argv[1]))
        judge_case(settings.run_folder, draws=0, random_plans=0, use_graphab=False)
