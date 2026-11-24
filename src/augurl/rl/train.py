"""CPU PPO configuration and the lifetime of one local Ray runtime."""

import math
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import get_args

import ray
import torch
from ray.rllib.algorithms.ppo import PPO, PPOConfig
from ray.rllib.core.rl_module.rl_module import RLModuleSpec

from augurl.io.config import MAX_ENV_RUNNERS, LogLevel, validate_sample_timeout
from augurl.objective.reward import DEFAULT_REWARD_SCALE, DEFAULT_SCORING

from .callbacks import DropFailedEpisodes, EvaluationFailed, runner_episode_counts
from .env import AugurlEnv, validate_scoring_settings
from .models import RasterContextModule, UnitScorerModule
from .ray_compat import ppo_storage, windows_ray_start_ports
from .sampling import scenario_id_at

DEFAULT_PPO_SETTINGS = {
    "num_env_runners": 0,
    "seed": 42,
    "train_batch_size": 4000,
    "lr": 5e-4,
    "num_epochs": 6,
    "minibatch_size": 500,
    "hidden": 32,
    "max_drop_fraction": 0.05,
}


def ray_work_directory(run_directory):
    """Keep Ray logs and resumable algorithm state outside portable run output."""
    run_directory = Path(run_directory).resolve()
    directory = (run_directory.parent / ".ray" / run_directory.name).resolve()
    if directory.is_relative_to(run_directory):
        raise ValueError("Ray working directory must be outside the run directory")
    return directory


class ProblemEnv(AugurlEnv):
    """One scenario per (run seed, runner index, zero-based reset number).

    A failed scoring call ends the episode at its last successful step, with
    indicators and objective from the last scored plan. NaN is
    an explicitly unscored transport marker, never a learned reward: this env
    must be used with DropFailedEpisodes and complete-episode sampling.
    """

    def __init__(self, config):
        torch.set_num_threads(1)
        self.run_seed = config.get("run_seed", 42)
        self.runner_index = getattr(config, "worker_index", 0)
        self.episode_number = -1
        factory = config.get("problem_factory")
        super().__init__(
            factory() if factory is not None else None,
            feature_function=config.get("feature_function"),
            max_units=config.get("max_units"),
            scenario_factory=config.get("scenario_factory"),
            scenario_ids=config.get("scenario_ids"),
            scoring=config.get("scoring", DEFAULT_SCORING),
            reward_scale=config.get("reward_scale", DEFAULT_REWARD_SCALE),
        )
        self._pending_empty_plan_scores = len(self.problems) if factory is not None else 0

    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        number = self.episode_number + 1
        if "scenario_id" not in options and "problem_id" not in options:
            options["scenario_id"] = scenario_id_at(self.run_seed, self.runner_index, number, self.problem_ids)
        observation, info = super().reset(seed=seed, options=options)
        self.episode_number = number
        return observation, self._scenario_info(info)

    def _scenario_info(self, info):
        details = dict(info, scenario_id=self.problem_id, episode_number=self.episode_number)
        if self._episode_done:
            details["scores"] = self.episode_score_requests
            if self._pending_empty_plan_scores:
                details["scores_empty_plan"] = self._pending_empty_plan_scores
                self._pending_empty_plan_scores = 0
        return details

    def _score_plan(self, plan):
        try:
            return super()._score_plan(plan)
        except Exception as error:
            raise EvaluationFailed("evaluation failed for the validated plan") from error

    def step(self, action):
        try:
            observation, earned, terminated, truncated, info = super().step(action)
        except EvaluationFailed as error:
            assert self.problem is not None and self.score is not None
            self._episode_done = True
            self.scenario_episodes[self.problem_id] += 1
            self.dropped_episodes[self.problem_id] += 1
            return (
                self._observation(self.problem, self.score),
                float("nan"),
                False,
                True,
                self._scenario_info(
                    {
                        "problem_id": self.problem_id,
                        "evaluator_failed": True,
                        "evaluation_error_type": type(error.__cause__).__name__,
                    }
                ),
            )
        return observation, earned, terminated, truncated, self._scenario_info(info)


def runner_layout_episodes(runner):
    """Completed episodes only, excluding resets that never produced a sample."""
    counts = runner_episode_counts(runner)
    (ids,) = runner.env.unwrapped.get_attr("problem_ids")
    return {"runner": counts["runner"], "layouts": {key: counts["completed"].get(key, 0) for key in ids}}


def build_ppo_config(
    problem_factory=None,
    *,
    num_env_runners=0,
    seed=42,
    train_batch_size=4000,
    lr=5e-4,
    num_epochs=6,
    minibatch_size=500,
    hidden=32,
    max_drop_fraction=0.05,
    scenario_factory=None,
    scenario_ids=None,
    feature_function=None,
    max_units=None,
    scoring=DEFAULT_SCORING,
    reward_scale=DEFAULT_REWARD_SCALE,
    sample_timeout_s=60.0,
    log_level="ERROR",
):
    """Build synchronous PPO with one CPU learner.

    ``problem_factory`` is a zero-argument callable returning the problems for
    one AugurlEnv. Alternatively, ``scenario_factory(id)`` builds a problem only
    when needed, from ``scenario_ids`` (which may be a large range). The first
    ID establishes the spaces; generated problems must fit them. Unit features
    select UnitScorerModule; ``max_units`` bounds generated unit counts.
    Each runner has one environment and one computation thread. The drop limit
    is checked across all runners' completed episodes after each iteration.
    Gymnasium's random-action checker is disabled because it ignores the mask;
    unavailable actions intentionally raise in AugurlEnv.
    ``scoring`` and ``reward_scale`` select AugurlEnv's scoring schedule and
    fixed reward denominator; the defaults retain scoring at every step and
    the problem's static scale.
    ``sample_timeout_s`` limits the wait for a remote sampling worker
    to 1 through 604800 seconds (default 60).
    """
    validate_scoring_settings(scoring, reward_scale)
    if (
        isinstance(num_env_runners, bool)
        or not isinstance(num_env_runners, int)
        or not 0 <= num_env_runners <= MAX_ENV_RUNNERS
    ):
        raise ValueError(f"num_env_runners must be from 0 to {MAX_ENV_RUNNERS}")
    validate_sample_timeout(sample_timeout_s)
    if log_level not in get_args(LogLevel):
        raise ValueError("log_level must be a standard logging level")
    if isinstance(max_drop_fraction, bool) or not math.isfinite(max_drop_fraction) or not 0 <= max_drop_fraction < 1:
        raise ValueError("max_drop_fraction must be finite and in [0, 1)")
    scenario_id_at(seed, 0, 0)  # Validate the run seed before starting Ray.
    if (problem_factory is None) == (scenario_factory is None):
        raise ValueError("provide exactly one problem_factory or scenario_factory")
    if scenario_factory is not None and (scenario_ids is None or not len(scenario_ids)):
        raise ValueError("scenario_factory requires nonempty scenario_ids")
    if scenario_factory is None and scenario_ids is not None:
        raise ValueError("scenario_ids requires a scenario_factory")
    return (
        PPOConfig()
        .framework("torch")
        .environment(
            env=ProblemEnv,
            env_config={
                "problem_factory": problem_factory,
                "scenario_factory": scenario_factory,
                "scenario_ids": scenario_ids,
                "feature_function": feature_function,
                "max_units": max_units,
                "run_seed": seed,
                "max_drop_fraction": max_drop_fraction,
                "scoring": scoring,
                "reward_scale": reward_scale,
            },
            disable_env_checking=True,
        )
        .callbacks(DropFailedEpisodes)
        .env_runners(
            num_env_runners=num_env_runners,
            num_envs_per_env_runner=1,
            num_cpus_per_env_runner=1,
            num_gpus_per_env_runner=0,
            batch_mode="complete_episodes",
            sample_timeout_s=sample_timeout_s,
        )
        .learners(num_learners=0, num_cpus_per_learner=1, num_gpus_per_learner=0)
        .resources(num_cpus_for_main_process=1, num_gpus=0)
        .rl_module(
            rl_module_spec=RLModuleSpec(
                module_class=(UnitScorerModule if feature_function else RasterContextModule),
                model_config={"hidden": hidden},
            )
        )
        .training(
            gamma=1.0,
            lr=lr,
            train_batch_size_per_learner=train_batch_size,
            num_epochs=num_epochs,
            minibatch_size=minibatch_size,
        )
        .debugging(seed=seed, log_level=log_level, log_sys_usage=False)
    )


@contextmanager
def ppo_session(config, temp_dir, *, log_to_driver=False, on_runtime_error=None):
    """Build PPO, then stop it and wait for this runtime's processes to exit.

    Ray is always started locally; an already initialized runtime is refused.
    Tune output stays under ``temp_dir``. Ray uses a fresh short temporary
    directory, retained on error and passed to ``on_runtime_error`` if supplied.
    Process-local environment and thread settings are restored afterwards.
    Native shutdown owns process cleanup.
    """
    if ray.is_initialized():
        raise RuntimeError("ppo_session needs its own local Ray runtime")
    directory = Path(temp_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    settings = {
        "RAY_USAGE_STATS_ENABLED": "0",
        "RAY_CHDIR_TO_TRIAL_DIR": "0",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    previous = {name: os.environ.get(name) for name in settings}
    previous_threads = torch.get_num_threads()
    algo = None
    try:
        os.environ.update(settings)
        torch.set_num_threads(1)
        with ray_runtime_directory(on_runtime_error) as runtime_dir:
            try:
                with windows_ray_start_ports():
                    ray.init(
                        address="local",
                        num_cpus=config.num_env_runners + 1,
                        include_dashboard=False,
                        log_to_driver=log_to_driver,
                        _temp_dir=runtime_dir,
                        runtime_env={"env_vars": settings},
                    )
                algo = PPO(config=config, storage=ppo_storage(directory))
                yield algo
            finally:
                try:
                    if algo is not None:
                        algo.stop()
                finally:
                    ray.shutdown(wait_for_processes=True)
    finally:
        torch.set_num_threads(previous_threads)
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextmanager
def ray_runtime_directory(on_error=None):
    """Keep native Ray diagnostics on failure and release scratch on success."""
    parent = "/tmp" if sys.platform.startswith("linux") else tempfile.gettempdir()
    directory = tempfile.mkdtemp(prefix="ar-", dir=parent)
    try:
        yield directory
    except BaseException:
        if on_error is not None:
            on_error(directory)
        raise
    else:
        # Windows may keep a native log handle open until the driver exits.
        shutil.rmtree(directory, ignore_errors=os.name == "nt")
