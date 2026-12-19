"""CPU training configuration and the lifetime of one local Ray runtime."""

import inspect
import math
import os
import re
import shutil
import sys
import tempfile
import time
from collections import UserDict
from collections.abc import Mapping
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import get_args

import ray
import torch
from ray.rllib.algorithms.algorithm_config import AlgorithmConfig
from ray.rllib.algorithms.impala import IMPALAConfig
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.core.rl_module.rl_module import RLModuleSpec

from augurl.io.config import MAX_ENV_RUNNERS, LogLevel, validate_sample_timeout
from augurl.objective.reward import DEFAULT_REWARD_SCALE, DEFAULT_SCORING

from .callbacks import DropFailedEpisodes, EvaluationFailed, _SessionEpisodes, runner_episode_counts
from .env import AugurlEnv, _close_refused, _EpisodeInfo, validate_scoring_settings
from .models import RasterContextModule, UnitScorerModule
from .ray_compat import check_local_node, training_storage, windows_ray_start_ports
from .sampling import scenario_id_at
from .worker_errors import ReportingEnvRunner, deliver_worker_errors, raise_worker_error_in_context, reporting_block


def ray_work_directory(run_directory):
    """Keep Ray logs and resumable algorithm state outside portable run output."""
    run_directory = Path(run_directory).resolve()
    directory = (run_directory.parent / ".ray" / run_directory.name).resolve()
    if directory.is_relative_to(run_directory):
        raise ValueError("Ray working directory must be outside the run directory")
    return directory


class ProblemEnv(AugurlEnv):
    """One scenario per (run seed, runner index, zero-based reset number).

    The environment owns the problems its factories return. If construction
    fails, it tries to close each distinct problem once.

    A failed scoring call ends the episode at its last successful step, with
    indicators and objective from the last scored plan. NaN is
    an explicitly unscored transport marker, never a learned reward: this env
    must be used with DropFailedEpisodes and complete-episode sampling.

    An error of a reset carries a note with the number of the reset, the
    runner's index and the ID of the problem that was asked for.
    """

    def __init__(self, config):
        torch.set_num_threads(1)
        self.run_seed = config.get("run_seed", 42)
        self.runner_index = getattr(config, "worker_index", 0)
        self.episode_number = -1
        factory = config.get("problem_factory")
        owned = factory() if factory is not None else None
        try:
            super().__init__(
                owned,
                feature_function=config.get("feature_function"),
                max_units=config.get("max_units"),
                scenario_factory=config.get("scenario_factory"),
                scenario_ids=config.get("scenario_ids"),
                scoring=config.get("scoring", DEFAULT_SCORING),
                reward_scale=config.get("reward_scale", DEFAULT_REWARD_SCALE),
            )
            # AugurlEnv handles the first generated problem until its constructor returns.
            owned = self.problems
            for problem in self.problems.values():
                self._check_raster_units(problem)
        except BaseException as error:
            if owned is not None:
                # Once registered, use our copy. A feature function can change the factory's collection.
                _close_refused(getattr(self, "problems", owned), error)
            raise
        self._pending_empty_plan_scores = len(self.problems) if factory is not None else 0

    def _check_raster_units(self, problem):
        # RasterContextModule accepts one intervention with one action for each grid cell, and rates the action
        # at position i by cell i. A choice that the empty plan does not offer is offered by no later plan.
        cells = self.shape[0] * self.shape[1]
        if self.feature_function is not None or len(self.actions) != cells or self.actions[0][0] != self.actions[-1][0]:
            return
        available = set(problem.available_actions(problem.initial_score.plan))
        for index, action in enumerate(self.actions):
            if action in available:
                row, column = problem.units.cell(action[1])
                if row * self.shape[1] + column != index:
                    raise ValueError(
                        f"raster training rates action {index} by grid cell {index}: unit {action[1]} must be that cell"
                    )

    def _validate_generated_problem(self, problem):
        super()._validate_generated_problem(problem)
        self._check_raster_units(problem)

    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        number = self.episode_number + 1
        if "scenario_id" not in options and "problem_id" not in options:
            options["scenario_id"] = scenario_id_at(self.run_seed, self.runner_index, number, self.problem_ids)
        try:
            observation, info = super().reset(seed=seed, options=options)
        except Exception as error:
            scenario = options.get("scenario_id", options.get("problem_id"))
            with suppress(Exception):
                # An error class may refuse a note; the error is raised without it then.
                error.add_note(f"Raised by reset {number} of runner {self.runner_index}, for the problem {scenario!r}.")
            raise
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


_ALGORITHM_CONFIGS = {"ppo": PPOConfig, "impala": IMPALAConfig}
_OPTION_SETTINGS = {
    "lr": "lr",
    "gamma": "gamma",
    "train_batch_size": "train_batch_size",
    "train_batch_size_per_learner": "train_batch_size",
    "num_epochs": "num_epochs",
    "num_sgd_iter": "num_epochs",
    "minibatch_size": "minibatch_size",
}
_UNSUPPORTED_COMMON_OPTIONS = {
    "learner_class",
    "learner_connector",
    "add_default_connectors_to_learner_pipeline",
    "num_aggregator_actors_per_learner",
    "max_requests_in_flight_per_aggregator_actor",
    "max_requests_in_flight_per_sampler_worker",
    "lr_schedule",
    "entropy_coeff_schedule",
    "model",
    "optimizer",
}
_UNSUPPORTED_OPTIONS = {
    "ppo": _UNSUPPORTED_COMMON_OPTIONS | {"vf_share_layers"},
    "impala": _UNSUPPORTED_COMMON_OPTIONS
    | {
        "vtrace",
        "replay_proportion",
        "num_gpu_loader_threads",
        "num_multi_gpu_tower_stacks",
        "opt_type",
        "decay",
        "momentum",
        "epsilon",
        "minibatch_buffer_size",
        "replay_buffer_num_slots",
        "learner_queue_timeout",
        "timeout_s_aggregator_manager",
        "_separate_vf_optimizer",
        "_lr_vf",
        "num_aggregation_workers",
        "max_requests_in_flight_per_aggregator_worker",
        "broadcast_interval",
        "learner_queue_size",
        "shuffle_batch_per_epoch",
    },
}
_TRAINING_OPTIONS = {
    name: {
        param.name
        for method in (config.training, AlgorithmConfig.training)
        for param in inspect.signature(method).parameters.values()
        if param.name != "self" and param.kind != inspect.Parameter.VAR_KEYWORD
    }
    for name, config in _ALGORITHM_CONFIGS.items()
}


def check_algorithm_options(options: Mapping[str, object] | None, algorithm: str = "ppo") -> None:
    """Check the names of additional training options of the chosen algorithm.

    Parameters
    ----------
    options : mapping or None
        RLlib training options keyed by name. With `None` there are no names to check.
    algorithm : str
        RLlib's algorithm that trains the policy, `"ppo"` or `"impala"`.

    Raises
    ------
    ValueError
        A name has its own setting, is unavailable in this training or is unknown to RLlib for the chosen algorithm,
        or the algorithm is neither `ppo` nor `impala`.
    """
    if algorithm not in _ALGORITHM_CONFIGS:
        raise ValueError("algorithm must be ppo or impala")
    for name in sorted(options or {}):
        if name in _OPTION_SETTINGS:
            raise ValueError(f"algorithm_options cannot set {name}: use the setting {_OPTION_SETTINGS[name]}")
        if name in _UNSUPPORTED_OPTIONS[algorithm]:
            raise ValueError(f"algorithm_options cannot set {name}: this training does not take it")
        if name not in _TRAINING_OPTIONS[algorithm]:
            raise ValueError(
                f"algorithm_options holds {name}, which is no training option of RLlib's {algorithm.upper()}"
            )


def build_training_config(
    problem_factory=None,
    *,
    num_env_runners=0,
    seed=42,
    train_batch_size=4000,
    lr=5e-4,
    gamma=1.0,
    num_epochs=6,
    minibatch_size=500,
    algorithm="ppo",
    algorithm_options=None,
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
    """Configure PPO or IMPALA with a local CPU learner.

    Each sampling worker uses one environment and one computation thread.
    Sampling collects complete episodes and drops those that fail during
    scoring. Supply one of the two problem factories. A Python error
    reported by a sampling worker ends training with that error.
    Use `training_session` with the standard callback to count completed
    episodes across replacements of remote workers.

    Parameters
    ----------
    problem_factory : callable or None
        Zero-argument factory returning the fixed problem, sequence or
        mapping accepted by `AugurlEnv`. The training environment takes
        ownership even if it rejects the problems.
    num_env_runners : int
        Remote sampling workers, from 0 to 4096. Zero samples locally.
    seed : int
        Nonnegative run seed for RLlib and for picking scenarios on
        each sampling worker.
    train_batch_size : int
        Target number of sampled steps in each training batch. With `impala`, the least number of steps sampled in an
        iteration, and the learner is updated once for every `train_batch_size / 50` episodes.
    lr : float
        Learning rate.
    gamma : float
        Weight of a reward one step later, above 0 and at most 1. At 1, every reward counts in full.
    num_epochs : int
        Passes over each training batch.
    minibatch_size : int
        Steps in each learner minibatch. With `impala`, a multiple of 50.
    algorithm : str
        RLlib's algorithm that trains the policy, `"ppo"` or `"impala"`.
    algorithm_options : mapping or None
        Training options of the chosen algorithm in RLlib, passed on as written. `None` and an empty mapping mean
        no options.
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
        raster model, which needs one action per cell. Each unit with an
        available choice must then be the cell at the row-major position
        of its action. `Units(shape)` gives that order where every problem
        holds the same identifiers in the same order. With one action per
        cell, all of one intervention, and such a unit on another cell,
        the training environment raises `ValueError` when it is built, or
        when it is reset to a generated problem.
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
        inclusive. The default is 60. Not used with `impala`.
    log_level : str
        RLlib logging level, one of `DEBUG`, `INFO`, `WARN`, `WARNING`,
        `ERROR` and `CRITICAL`.

    Returns
    -------
    PPOConfig or IMPALAConfig
        CPU configuration with the policy model, environment and failed
        episode handling set up for the supplied problems.

    Raises
    ------
    ValueError
        The two factory settings or scenario IDs are inconsistent, or the
        worker count, seed, discount, scoring mode, reward scale, timeout, logging
        level, drop fraction or algorithm is invalid. The package refuses an algorithm option name
        or RLlib refuses its value.
    TypeError
        RLlib refuses the type of an algorithm option's value.
    """
    validate_scoring_settings(scoring, reward_scale)
    if (
        isinstance(num_env_runners, bool)
        or not isinstance(num_env_runners, int)
        or not 0 <= num_env_runners <= MAX_ENV_RUNNERS
    ):
        raise ValueError(f"num_env_runners must be from 0 to {MAX_ENV_RUNNERS}")
    validate_sample_timeout(sample_timeout_s)
    check_algorithm_options(algorithm_options, algorithm)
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
    config = (
        _ALGORITHM_CONFIGS[algorithm]()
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
            env_runner_cls=ReportingEnvRunner,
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
                module_class=(UnitScorerModule if feature_function is not None else RasterContextModule),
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
        # A worker that raised an error has reported it; RLlib's wait before it ends the worker would only hold it back.
        .fault_tolerance(delay_between_env_runner_restarts_s=0.0)
    )
    if algorithm == "impala":
        from ._impala import SuccessorIMPALALearner, next_observations

        config.learners(learner_class=SuccessorIMPALALearner, learner_connector=next_observations)
        config.reporting(min_time_s_per_iteration=None, min_sample_timesteps_per_iteration=train_batch_size)
    if algorithm_options:
        config.training(**algorithm_options)
    return config


def _uses_successor_bootstrap(algo, algorithm):
    """Identify the rule only when the configured and local IMPALA learners agree."""
    if algorithm != "impala":
        return False
    from ._impala import SuccessorIMPALALearner

    config = getattr(algo, "config", None)
    if getattr(config, "learner_class", None) is not SuccessorIMPALALearner:
        return False
    (result,) = algo.learner_group.foreach_learner(type)
    actual = result.get()
    if isinstance(actual, Exception):
        raise actual
    return actual is SuccessorIMPALALearner


def _session_config(config):
    if not config.num_env_runners or getattr(config, "callbacks_class", None) is not DropFailedEpisodes:
        return config
    return config.copy(copy_frozen=False).callbacks(_SessionEpisodes)


@deliver_worker_errors
@contextmanager
def training_session(config, temp_dir, *, log_to_driver=False, on_runtime_error=None):
    """Run the configured algorithm in a local Ray runtime for the duration of the context.

    On exit, stop the algorithm and shut down Ray, waiting for its
    processes. After a `KeyboardInterrupt`, shut down Ray without stopping
    the algorithm, whose stop would wait for every sampling worker.
    Restore the process's thread and environment settings.

    A Python error reported by a sampling worker ends the session with
    that error. This can be an error of the problem
    factory, the environment, the feature function, the policy module or
    a callback. The session raises it when the algorithm is built, and
    `Algorithm.train` raises it when a worker is back or the iteration
    ends, with the worker's traceback as a note; the callbacks of
    `build_training_config` look for it there. It is the first error
    that a worker reported, and the session raises no second. While it
    waits, it replaces another error that leaves the block and names
    that one as its cause; if the block ends without an error, it is
    dropped. With sampling workers, a process of Ray loads the
    configuration before the algorithm is built; if it cannot, as when
    a factory lies in a module that only the main process can import,
    the session raises Ray's error. If a process ends without a report,
    RLlib may replace it. The session cannot recover an unreported error.

    With remote workers and the standard `DropFailedEpisodes` callback,
    each worker sends one extra message per completed episode and waits
    for the session to record it. A replacement resumes at the next
    draw after that worker's last recorded completion, or at zero if
    there was none. An interrupted draw can repeat. The session copies
    the configuration and leaves the caller's configuration unchanged.
    Evaluation workers do not share the training counts or draws.
    A separate algorithm built from a saved checkpoint uses the
    ordinary callback and reads counts from its own current workers.

    Each `Algorithm.train` result gives the counts by worker and scenario
    in `scenario_sampling`. These counts include earlier workers and can
    include episodes still on their way to the learner. A dropped episode
    counts as both completed and dropped. After checking for worker errors,
    the callback raises `DroppedEpisodeLimit` above `max_drop_fraction`,
    then checks for a positive finite number of sampled steps. A missing
    count or an empty sample fails the call. IMPALA can sample without a
    learner update. A failure need not undo an update already made.

    Parameters
    ----------
    config : AlgorithmConfig
        Configuration from `build_training_config`, including the number of remote sampling workers.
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
    Algorithm
        Algorithm available inside the context manager.

    Raises
    ------
    RuntimeError
        Ray already has an initialised runtime in this process, its local
        node is missing, the driver joined a different node, or the Windows
        temporary folder path is longer than 108 characters. Also
        an error of a sampling worker that cannot be sent between
        processes; the message gives its type and message.
    ray.exceptions.RayError
        A process of Ray cannot load the configuration.
    Exception
        The first error that a sampling worker reported.
    """
    if ray.is_initialized():
        raise RuntimeError("training_session needs its own local Ray runtime")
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
    interrupted = False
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
                        # Ray would hold this call, with no limit, until a worker for every processor has registered.
                        _system_config={"prestart_worker_first_driver": False},
                    )
                check_local_node(ray.get_runtime_context().get_node_id())
                config = _session_config(config)
                with reporting_block(config):
                    algo = config.algo_class(config=config, storage=training_storage(directory))
                    # RLlib goes on without a worker that failed while it was built.
                    raise_worker_error_in_context()
                    yield algo
            except KeyboardInterrupt:
                # Stopping the algorithm waits for every sampling worker; a stuck one would hold it for ever.
                interrupted = True
                raise
            finally:
                try:
                    if algo is not None and not interrupted:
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
        except (OSError, RecursionError):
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
