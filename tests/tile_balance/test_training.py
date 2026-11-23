"""Train the raster policy on the tile balance exercise."""

import os
import sys
from pathlib import Path

from unit.training_child import report_ray_starts, run_training_child


def test_two_ppo_iterations_on_tile_raster(tmp_path):
    # On Windows, Ray releases the driver's native log handles when Python exits.
    # Set the local session's thread limits before the child imports Torch or NumPy.
    env = dict(
        os.environ, RAY_USAGE_STATS_ENABLED="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    run_training_child(
        [sys.executable, "-m", "tile_balance.test_training", str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
    )


if __name__ == "__main__":
    from augurl.rl.models import RasterContextModule
    from augurl.rl.train import build_ppo_config, ppo_session

    from .family import build_problem

    config = build_ppo_config(
        build_problem, num_env_runners=0, train_batch_size=8, minibatch_size=4, num_epochs=1, hidden=8
    )
    with report_ray_starts(), ppo_session(config, Path(sys.argv[1])) as algo:
        assert isinstance(algo.get_module(), RasterContextModule)
        for iteration in (1, 2):
            result = algo.train()
            assert result["training_iteration"] == iteration
            assert result["learners"]["__all_modules__"]["num_env_steps_trained"] > 0
            assert result["scenario_sampling"]["dropped"] == 0
