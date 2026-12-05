"""One small real PPO update, including Windows scratch/process cleanup."""

import math
import os
import pickle
import pickletools
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import pytest
import ray
import torch
from ray.rllib.core.rl_module.rl_module import RLModule

from augurl.core import Budget, Units
from augurl.families.connectivity import Kernel
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.io import RunConfig, RunLog, TrainingMethod, TrainingSettings
from augurl.problem import Problem
from augurl.rl.callbacks import DropFailedEpisodes, DroppedEpisodeLimit, runner_episode_counts
from augurl.rl.ray_compat import capture_learner_episodes, local_runtime_processes
from augurl.rl.sampling import scenario_id_at
from augurl.rl.train import (
    ProblemEnv,
    build_training_config,
    ray_work_directory,
    runner_layout_episodes,
    training_session,
)
from unit.training_child import report_ray_starts, run_training_child


def tiny_problem(limit=1):
    landscape = connectivity_landscape([[1, 0, 0], [0, 0, 1]], [[1, 20, 20], [20, 20, 1]], 1)
    return Problem(
        landscape,
        Units(landscape.shape),
        {"restore": Restore({1, 2, 4}, 1)},
        Budget({"selections": limit}),
        ReferenceEvaluator(Kernel(5, 0.5)),
    )


def test_default_scoring_and_reward_scale_without_explicit_settings():
    from augurl.rl.env import AugurlEnv

    settings = TrainingSettings()
    config = build_training_config(tiny_problem)
    previous_threads = torch.get_num_threads()
    try:
        for env in (AugurlEnv(tiny_problem()), ProblemEnv({"problem_factory": tiny_problem})):
            try:
                assert env.scoring == "every_step"
                assert env.reward_scale == "static"
            finally:
                env.close()
        assert settings.scoring == "every_step"
        assert settings.reward_scale == "static"
        assert config.env_config["scoring"] == "every_step"
        assert config.env_config["reward_scale"] == "static"
    finally:
        torch.set_num_threads(previous_threads)


def test_scoring_and_reward_scale_settings_reach_the_environment():
    previous_threads = torch.get_num_threads()
    try:
        for overrides in ({}, {"scoring": "end_only", "reward_scale": "initial_objective"}):
            settings = TrainingSettings(**overrides)
            config = build_training_config(lambda: tiny_problem(limit=2), **settings.model_dump())
            assert config.env_config["scoring"] == overrides.get("scoring", "every_step")
            assert config.env_config["reward_scale"] == overrides.get("reward_scale", "static")
            env = ProblemEnv(config.env_config)
            try:
                _, info = env.reset()
                assert "scores" not in info
                initial = env.score.objective
                _, first_reward, _, _, info = env.step(1)
                assert "scores" not in info
                assert (first_reward == 0.0) is (settings.scoring == "end_only")
                _, final_reward, _, _, info = env.step(2)
                assert info["scores"] == (1 if settings.scoring == "end_only" else 2)
                scale = initial if settings.reward_scale == "initial_objective" else env.problem.reward_scale
                assert first_reward + final_reward == pytest.approx((env.score.objective - initial) / scale, rel=1e-9)
                env.reset()
                assert env.episode_score_requests == 0
            finally:
                env.close()
        for key, value in (
            ("scoring", "every_other_step"),
            ("scoring", True),
            ("reward_scale", "episode_gain"),
            ("reward_scale", 1.0),
        ):
            with pytest.raises(ValueError, match=key):
                TrainingSettings(**{key: value})
            with pytest.raises(ValueError, match=key):
                build_training_config(tiny_problem, **{key: value})
            with pytest.raises(ValueError, match=key):
                ProblemEnv({"problem_factory": tiny_problem, key: value})
    finally:
        torch.set_num_threads(previous_threads)


def test_rllib_runners_sample_all_five_layouts_across_sampling_calls(monkeypatch):
    from ray.rllib.env.single_agent_env_runner import SingleAgentEnvRunner

    layout_ids = ("C1", "C2", "C3", "C4", "C5")

    def build_layouts():
        layouts = {}
        for end, layout_id in enumerate(layout_ids, start=2):
            habitat = [1, 0, 0, 0, 0, 0, 0]
            habitat[end] = 1
            landscape = connectivity_landscape([habitat], [[1] * 7], 1)
            layouts[layout_id] = Problem(
                landscape,
                Units(landscape.shape),
                {"restore": Restore({1}, 1)},
                Budget({"selections": 1}),
                ReferenceEvaluator(Kernel(5, 0.5)),
            )
        return layouts

    config = build_training_config(build_layouts, num_env_runners=2, hidden=8)
    original_reset = ProblemEnv.reset

    def record_reset_seed(env, *, seed=None, options=None):
        env.reset_seeds = getattr(env, "reset_seeds", []) + [seed]
        return original_reset(env, seed=seed, options=options)

    monkeypatch.setattr(ProblemEnv, "reset", record_reset_seed)
    sequences = []
    previous_threads = torch.get_num_threads()
    try:
        # The real complete-episode path repeatedly calls sample() with no
        # episode count. Exercise both runner seeds, then reproduce both.
        for worker_index in (1, 2, 1, 2):
            runner = SingleAgentEnvRunner(config=config, worker_index=worker_index)
            try:
                ids = []
                for number in range(25):
                    episodes = runner.sample()
                    assert len(episodes) == 1
                    assert episodes[0].is_done
                    info = episodes[0].get_infos(0)
                    assert info["episode_number"] == number
                    expected = scenario_id_at(42, worker_index, number, layout_ids)
                    assert info["scenario_id"] == expected
                    assert info["problem_id"] == expected
                    assert episodes[0].get_infos(-1)["scenario_id"] == expected
                    ids.append(expected)
                (seeds,) = runner.env.unwrapped.get_attr("reset_seeds")
                assert seeds == [42 + worker_index] * 25
                counts = Counter(ids)
                assert set(counts) == {"C1", "C2", "C3", "C4", "C5"}
                # Retain the 200-draw concentration guard without running the
                # environment/model for each draw. Live samples above bind the
                # runner's sequence to this same deterministic selector.
                long_counts = Counter(scenario_id_at(42, worker_index, number, layout_ids) for number in range(200))
                assert all(20 <= count <= 60 for count in long_counts.values()), long_counts
                assert runner_layout_episodes(runner) == {"runner": worker_index, "layouts": counts}
                print(f"runner {worker_index} layout episodes: {dict(counts)}")
                sequences.append(ids)
            finally:
                runner.stop()
    finally:
        torch.set_num_threads(previous_threads)
    assert sequences[0] != sequences[1]
    assert sequences[0] == sequences[2]
    assert sequences[1] == sequences[3]


class FailingEvaluator:
    """Fail on the second action of every fourth episode, after a scored step."""

    name = "injected_failure"
    provides = ("PC", "EC", "N")

    def __init__(self):
        self.delegate = ReferenceEvaluator(Kernel(5, 0.5))
        self.episodes = 0

    def prepare(self, problem):
        self.delegate.prepare(problem)

    def evaluate(self, state):
        if state.balances["selections"] == 1:
            self.episodes += 1
        if state.balances["selections"] == 0 and self.episodes % 4 == 0:
            raise RuntimeError("deliberate evaluator failure")
        return self.delegate.evaluate(state)

    def close(self):
        self.delegate.close()


def failing_problem():
    template = tiny_problem()
    return Problem(
        template.landscape, template.units, template.interventions, Budget({"selections": 2}), FailingEvaluator()
    )


def run_smoke(directory):
    config = build_training_config(failing_problem, train_batch_size=16, minibatch_size=8, num_epochs=1, hidden=8)
    run_directory = directory / "ray"  # Regression: this is a valid study run name.
    ray_directory = ray_work_directory(run_directory)
    with (
        RunLog(run_directory, RunConfig(name="smoke", methods=[TrainingMethod()])) as log,
        training_session(config, ray_directory) as algo,
    ):
        assert not ray_directory.is_relative_to(run_directory)
        assert ray.is_initialized()
        assert torch.get_num_threads() == 1
        module = algo.get_module()
        weights = {name: value.detach().clone() for name, value in module.state_dict().items()}
        seen, rejected, results = [], [], []
        original_sample = DropFailedEpisodes.on_sample_end
        original_result = DropFailedEpisodes.on_train_result

        def inspect_sample(callback, *, samples, **kwargs):
            for episode in samples:
                if episode.get_infos(-1).get("evaluator_failed"):
                    rejected.append(episode.id_)
                    assert len(episode) == 2
                    assert math.isfinite(episode.get_rewards(0))
                    assert math.isnan(episode.get_rewards(-1))
            return original_sample(callback, samples=samples, **kwargs)

        def inspect_result(callback, *, result, **kwargs):
            results.append(result)
            return original_result(callback, result=result, **kwargs)

        with capture_learner_episodes(algo, seen), pytest.MonkeyPatch.context() as patch:
            patch.setattr(DropFailedEpisodes, "on_sample_end", inspect_sample)
            patch.setattr(DropFailedEpisodes, "on_train_result", inspect_result)
            with pytest.raises(DroppedEpisodeLimit, match=r"Dropped 2/8.*25.00%.*5.00%"):
                algo.train()
        (result,) = results
        assert result["training_iteration"] == 1
        log.write_iteration("training", 1, {"training_iteration": result["training_iteration"]})
        runner = result["env_runners"]
        assert runner["num_episodes_lifetime"] == 8
        assert math.isfinite(runner["episode_return_mean"])
        assert len(rejected) == 2
        assert len(seen) == 6
        assert sum(len(episode) for episode in seen) == 12
        assert not set(rejected).intersection(episode.id_ for episode in seen)
        assert all(math.isfinite(value) for episode in seen for value in episode.get_rewards())
        counts = runner_episode_counts(algo.env_runner_group.local_env_runner)
        assert counts == {"runner": 0, "completed": {0: 8}, "dropped": {0: 2}}
        assert result["scenario_sampling"] == {"completed": 8, "dropped": 2, "drop_share": 0.25, "runners": [counts]}
        assert any(not torch.equal(weights[name], value) for name, value in module.state_dict().items())
        # Algorithm state includes source/configuration paths, so remains with
        # Ray output. The portable module checkpoint is what both judges load.
        algo.save_to_path((ray_directory / "checkpoints/final").as_posix())
        checkpoint = log.folder / "checkpoints/module_final"
        module.save_to_path(checkpoint.as_posix())
        restored = RLModule.from_checkpoint(checkpoint.as_posix())
        for name, value in module.state_dict().items():
            assert torch.equal(value, restored.state_dict()[name])
        # Capture owned handles before native shutdown reaps the processes.
        owned = local_runtime_processes()
    assert not ray.is_initialized()
    assert all(process.poll() is not None for process in owned), "Ray child still running"
    assert (ray_directory / "checkpoints/final").is_dir()
    for path in run_directory.rglob("*"):
        if path.is_file():
            assert not contains_machine_path(path), path.name


def contains_machine_path(path):
    pattern = re.compile(rb"[A-Za-z]:[\\/]|/(?:home|Users|tmp)/")
    if path.suffix.lower() not in {".pkl", ".pickle"}:
        return pattern.search(path.read_bytes()) is not None
    with path.open("rb") as stream:
        # Unicode operands hold Python text. Byte strings and integer payloads are opaque.
        return any(
            pattern.search(value.encode("utf-8", errors="surrogatepass"))
            for opcode, value, _ in pickletools.genops(stream)
            if opcode.name in {"UNICODE", "BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8"}
        )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (r"C:\work\checkpoint", True),
        ("/tmp/checkpoint", True),
        (rb"C:\work\checkpoint", False),
        (int.from_bytes(b"/tmp/checkpoint", "little"), False),
    ],
)
def test_checkpoint_path_check_reads_pickle_text(tmp_path, value, expected):
    path = tmp_path / "checkpoint.pkl"
    path.write_bytes(pickle.dumps({"state": value}))
    assert contains_machine_path(path) is expected


def test_ppo_configuration_and_one_update_leave_no_runtime_or_scratch(tmp_path):
    for name in ("ray", "example", "example.ray"):
        run_directory = tmp_path / name
        assert not ray_work_directory(run_directory).is_relative_to(run_directory)
    with pytest.raises(ValueError, match="outside the run directory"):
        ray_work_directory(tmp_path / ".ray")
    config = build_training_config(tiny_problem)
    assert config.gamma == 1.0
    assert config.batch_mode == "complete_episodes"
    assert config.num_env_runners == 0
    assert config.num_envs_per_env_runner == 1
    assert config.num_learners == 0
    assert config.num_gpus_per_learner == 0
    assert config.train_batch_size_per_learner == 4000
    assert config.lr == 5e-4
    assert config.num_epochs == 6
    assert config.minibatch_size == 500
    assert config.env_config["max_drop_fraction"] == 0.05
    for invalid in (-1, 4097, True):
        with pytest.raises(ValueError, match="^num_env_runners must be from 0 to 4096$"):
            build_training_config(tiny_problem, num_env_runners=invalid)
    for invalid in (-0.01, 1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="max_drop_fraction"):
            build_training_config(tiny_problem, max_drop_fraction=invalid)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="augurl-ppo-", dir=os.environ.get("VERIFICATION_SCRATCH")) as scratch:
        directory = Path(scratch)
        # On Windows Ray's driver keeps a native event-log handle until Python
        # exits, even after all Ray subprocesses have been joined. Isolate the
        # driver so the parent can remove the entire verification scratch.
        child_env = os.environ.copy()
        child_env.update(
            {
                "RAY_USAGE_STATS_ENABLED": "0",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            }
        )
        run_training_child(
            [sys.executable, str(Path(__file__).resolve()), str(directory)],
            env=child_env,
        )
    assert not directory.exists()
    print(f"PPO smoke seconds: {time.perf_counter() - started:.3f}")


if __name__ == "__main__":
    with report_ray_starts():
        run_smoke(Path(sys.argv[1]))
