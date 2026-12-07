"""Train the raster policy on the tile balance exercise."""

import json
import os
import sys
from pathlib import Path

from unit.training_child import report_ray_starts, run_training_child


def test_four_workers_train_two_tile_iterations(tmp_path):
    # On Windows, Ray releases the driver's native log handles when Python exits.
    # Set the local session's thread limits before the child imports Torch or NumPy.
    env = dict(
        os.environ, RAY_USAGE_STATS_ENABLED="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    run_training_child(
        [sys.executable, "-m", "tile_balance.test_training", str(tmp_path), "4", "64", "2"],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
    )
    assert {path.name for path in tmp_path.iterdir()} == {
        ".training.lock",
        "checkpoints",
        "iterations",
        "ray",
        "s",
        "settings.json",
        "summary.json",
        "versions.json",
    }
    settings = json.loads((tmp_path / "settings.json").read_bytes())
    assert settings["tiles"] == 3
    assert settings["num_env_runners"] == 4
    summary = json.loads((tmp_path / "summary.json").read_bytes())
    assert summary["status"] == "finished"
    assert summary["stop_reason"] == "iteration_limit"
    assert summary["iterations"] == 2
    assert len(summary["launches"]) == 1
    launch = summary["launches"][0]
    assert launch["settings"]["num_env_runners"] == 4
    assert launch["processors"] == 64
    for iteration in (1, 2):
        row = json.loads((tmp_path / "iterations" / f"{iteration:04d}.json").read_bytes())
        assert row["iteration"] == iteration
        assert row["launch"] == 1
        # Each of the four workers returns one whole episode of two steps.
        assert row["returned_episodes"] == 4
        assert row["steps_sampled_iteration"] == 8
        assert row["scores"] == 8
        assert sum(row["scores_by_route"].values()) == row["scores"]
        assert row["dropped_episodes"] == 0
        assert row["rllib_steps_trained"] > 0
        assert 0 < row["scoring_seconds"] < 3 * row["seconds"]
    assert summary["scores_first_gains"] == 0
    assert summary["scores_best_policy"] == 0
    # Each worker scores the empty plan once.
    assert summary["scores_empty_plan"] == 4
    assert summary["scores_total"] == 20


if __name__ == "__main__":
    from ray.rllib.core.rl_module.rl_module import RLModule

    from augurl.io import RunSettings, config
    from augurl.rl.models import RasterContextModule
    from augurl.rl.run_training import train_run

    from .family import build_problem

    class TileSettings(RunSettings):
        tiles: int

    def prepare(settings, continuing, summary):
        return build_problem, None

    folder = Path(sys.argv[1])
    if len(sys.argv) > 3:
        processors = int(sys.argv[3])
        config.available_processors = lambda: processors
    settings = TileSettings(
        run_folder=folder,
        iterations=int(sys.argv[4]) if len(sys.argv) > 4 else 2,
        hours=1,
        tiles=3,
        num_env_runners=int(sys.argv[2]) if len(sys.argv) > 2 else 0,
        train_batch_size=8,
        minibatch_size=4,
        num_epochs=1,
        hidden=8,
    )
    with report_ray_starts():
        summary = train_run(settings, prepare)
    assert isinstance(RLModule.from_checkpoint((folder / summary["checkpoint"]).as_posix()), RasterContextModule)
