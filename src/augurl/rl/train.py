"""CPU PPO configuration and the lifetime of one local Ray runtime."""

import math
import os
import re
import shutil
import sys
import tempfile
import time
from collections import UserDict
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import get_args

import ray
import torch
from ray.rllib.algorithms.ppo import PPO, PPOConfig
from ray.rllib.core.rl_module.rl_module import RLModuleSpec

from augurl.io.config import MAX_ENV_RUNNERS, LogLevel, validate_sample_timeout
from augurl.objective.reward import DEFAULT_REWARD_SCALE, DEFAULT_SCORING

from .callbacks import DropFailedEpisodes, EvaluationFailed, runner_episode_counts
from .env import AugurlEnv, _EpisodeInfo, validate_scoring_settings
from .models import RasterContextModule, UnitScorerModule
from .ray_compat import ppo_storage, windows_ray_start_ports
from .sampling import scenario_id_at

DEFAULT_PPO_SETTINGS = {
    "num_env_runners": 0,
    "seed": 42,
    "train_batch_size": 4000,
    "lr": 5e-4,
    "gamma": 1.0,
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
        # Gymnasium reserves underscore-prefixed keys in nested dicts. Carry the routes as one mapping.
        self._score_routes: UserDict[str, int] = UserDict()
        self._scoring_seconds = 0.0
        return observation, self._scenario_info(info)

    def _scenario_info(self, info):
        details: _EpisodeInfo = dict(info, scenario_id=self.problem_id, episode_number=self.episode_number)
        if self._episode_done:
            details["scores"] = self.episode_score_requests
            details["score_routes"] = self._score_routes
            details["scoring_seconds"] = self._scoring_seconds
            if self._pending_empty_plan_scores:
                details["scores_empty_plan"] = self._pending_empty_plan_scores
                self._pending_empty_plan_scores = 0
        return details

    def _score_plan(self, plan):
        started = time.perf_counter()
        try:
            score = super()._score_plan(plan)
        except Exception as error:
            raise EvaluationFailed("evaluation failed for the validated plan") from error
        finally:
            self._scoring_seconds += time.perf_counter() - started
        route = score.indicators.route
        self._score_routes[route] = self._score_routes.get(route, 0) + 1
        return score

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
    gamma=1.0,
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
    """Configure synchronous PPO with a local CPU learner.

    Each sampling worker uses one environment and one computation thread.
    Sampling collects complete episodes and drops those that fail during
    scoring. Supply one of the two problem factories.

    Parameters
    ----------
    problem_factory : callable or None
        Zero-argument factory returning the fixed problem, sequence or
        mapping accepted by `AugurlEnv`.
    num_env_runners : int
        Remote sampling workers, from 0 to 4096. Zero samples locally.
    seed : int
        Nonnegative run seed for RLlib and for picking scenarios on
        each sampling worker.
    train_batch_size : int
        Target number of sampled steps in each training batch.
    lr : float
        Learning rate.
    gamma : float
        Weight of a reward one step later, above 0 and at most 1. At 1, every reward counts in full.
    num_epochs : int
        Passes over each training batch.
    minibatch_size : int
        Steps in each learner minibatch.
    hidden : int
        Width of the policy module's hidden layers.
    max_drop_fraction : float
        Maximum share of completed episodes that may fail scoring across
        workers, checked after each iteration. At least zero and below one.
    scenario_factory : callable or None
        Factory taking a scenario ID and returning a problem that fits the
        observation and action spaces established by the first ID.
    scenario_ids : sequence or None
        Nonempty ordered IDs for `scenario_factory`. A range is sufficient.
    feature_function : callable or None
        Function returning feature rows per unit and a global vector for
        a problem and score. Supply it for the unit model. Omit it for the
        raster model, which needs one action per cell.
    max_units : int or None
        Number of action slots for unit features, including padding. At
        least the largest unit count used in an episode.
    scoring : str
        `"every_step"` scores each choice. `"end_only"` scores the
        completed plan and gives zero reward on preceding steps.
    reward_scale : str
        `"static"` uses the problem's fixed scale. `"initial_objective"`
        uses the positive objective of the empty plan.
    sample_timeout_s : float
        Maximum wait for remote sampling, in seconds, from 1 to 604800
        inclusive. The default is 60.
    log_level : str
        RLlib logging level, one of `DEBUG`, `INFO`, `WARN`, `WARNING`,
        `ERROR` and `CRITICAL`.

    Returns
    -------
    PPOConfig
        CPU configuration with the policy model, environment and failed
        episode handling set up for the supplied problems.

    Raises
    ------
    ValueError
        The two factory settings or scenario IDs are inconsistent, or the
        worker count, seed, discount, scoring mode, reward scale, timeout, logging
        level or drop fraction is invalid.
    """
    validate_scoring_settings(scoring, reward_scale)
    if (
        isinstance(num_env_runners, bool)
        or not isinstance(num_env_runners, int)
        or not 0 <= num_env_runners <= MAX_ENV_RUNNERS
    ):
        raise ValueError(f"num_env_runners must be from 0 to {MAX_ENV_RUNNERS}")
    validate_sample_timeout(sample_timeout_s)
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or not 0 < gamma <= 1:
        raise ValueError("gamma must be above 0 and at most 1")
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
            gamma=gamma,
            lr=lr,
            train_batch_size_per_learner=train_batch_size,
            num_epochs=num_epochs,
            minibatch_size=minibatch_size,
        )
        .debugging(seed=seed, log_level=log_level, log_sys_usage=False)
    )


@contextmanager
def ppo_session(config, temp_dir, *, log_to_driver=False, on_runtime_error=None):
    """Run PPO in a local Ray runtime for the duration of the context.

    On exit, stop the algorithm and shut down Ray, waiting for its
    processes. Restore the process's thread and environment settings.

    Parameters
    ----------
    config : PPOConfig
        PPO configuration, including the number of remote sampling workers.
    temp_dir : str or Path
        Directory for Tune output. Ray uses a separate temporary directory
        for runtime logs.
    log_to_driver : bool
        Forward Ray worker logs to the driver.
    on_runtime_error : callable or None
        Call with the path of the retained runtime directory when an error
        escapes the runtime context.

    Yields
    ------
    PPO
        Algorithm available inside the context manager.

    Raises
    ------
    RuntimeError
        Ray already has an initialised runtime in this process, or the
        Windows temporary folder path is longer than 108 characters.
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


_ENDED = "augurl-ended"
_RUNTIME_FOLDER = re.compile(r"ar-[a-z0-9_]{8}")


def _remove_marked(folder):
    """Keep the mark until the contents are gone so a later launch can retry."""
    for name in os.listdir(folder):
        if name != _ENDED:
            path = os.path.join(folder, name)
            shutil.rmtree(path, ignore_errors=True)
            with suppress(OSError):
                os.unlink(path)
    if os.listdir(folder) == [_ENDED]:
        mark = Path(folder, _ENDED)
        mark.unlink()
        try:
            os.rmdir(folder)
        except OSError:
            mark.touch()
            raise


def _remove_ended_folders(parent):
    """Remove runtime folders that an earlier training marked as ended."""
    try:
        with os.scandir(parent) as entries:
            candidates = list(entries)
    except OSError:
        return
    for entry in candidates:
        name = entry.name.removesuffix(".gone")
        try:
            if (
                not _RUNTIME_FOLDER.fullmatch(name)
                or not entry.is_dir(follow_symlinks=False)
                or getattr(entry.stat(follow_symlinks=False), "st_reparse_tag", 0)
                or not os.path.isfile(os.path.join(entry.path, _ENDED))
            ):
                continue
            path = entry.path
            if name == entry.name:
                path += ".gone"
                os.rename(entry.path, path)
            _remove_marked(path)
        except OSError:
            continue


@contextmanager
def ray_runtime_directory(on_error=None):
    """Keep failed Ray diagnostics and retry cleanup of successful runs on Windows."""
    parent = "/tmp" if sys.platform.startswith("linux") else tempfile.gettempdir()
    if sys.platform == "win32":
        if len(parent) > 108:
            raise RuntimeError(
                f"temporary folder too long for Ray on Windows ({len(parent)} characters, at most 108): {parent}"
            )
        _remove_ended_folders(parent)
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
        if sys.platform == "win32" and os.path.isdir(directory):
            with suppress(OSError):
                Path(directory, _ENDED).touch()
