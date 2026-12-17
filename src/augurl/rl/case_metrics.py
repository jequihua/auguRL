"""Per-iteration records for training on a case folder."""

import math
from collections import Counter

import numpy as np
import ray.exceptions

from .callbacks import DropFailedEpisodes, record_drop_share
from .worker_errors import raise_worker_error

_COUNTER_NAME = "augurl-case-episode-counts"
_COUNTER_START_TIMEOUT_S = 300


def launch_seed(seed, launch, spacing):
    """Preserve the first seed and reserve room for all worker-index offsets.

    Parameters
    ----------
    seed : int
        Unsigned 32-bit run seed.
    launch : int
        Launch number, starting at one.
    spacing : int
        Space between launch seeds, including room for the main process.

    Returns
    -------
    int
        Seed for this launch.
    """
    if launch == 1:
        return seed
    return (seed + (launch - 1) * spacing) % (2**32 - (spacing - 1))


def configure_case_callbacks(config, last_record=None):
    """Start a new Ray runtime with counts from the last published iteration."""
    if last_record is not None:
        completed = last_record["episodes"]
        dropped = last_record["dropped_episodes"]
        replies = last_record["rllib_worker_answers_dropped_lifetime"]
        if any(type(value) is not int or value < 0 for value in (completed, dropped, replies)) or dropped > completed:
            raise ValueError("invalid saved episode or worker reply counts")
        config.env_config.update(previous_episode_counts=(completed, dropped), previous_dropped_replies=replies)
    return config.callbacks(CaseTrainingCallbacks)


class EpisodeCounts:
    """A serial Ray actor shared by all sampling workers in one training session."""

    def __init__(self, completed=0, dropped=0):
        self.completed = completed
        self.dropped = dropped

    def record(self, failed):
        self.completed += 1
        self.dropped += int(failed)

    def snapshot(self):
        return self.completed, self.dropped


class CaseTrainingCallbacks(DropFailedEpisodes):
    """Count completed episodes independently of the answers delivered to the algorithm."""

    _counts = None

    def on_algorithm_init(self, *, algorithm, **kwargs):
        # training_session starts a private local runtime for each run. The driver
        # owns this actor, so a replacement sampling worker finds the same counts.
        counter = ray.remote(  # pyright: ignore[reportCallIssue]  # Ray's remote overload omits the actor name option.
            num_cpus=0, name=_COUNTER_NAME
        )(EpisodeCounts)
        counts = algorithm.config.env_config.get("previous_episode_counts", (0, 0))
        self._counts = counter.remote(*counts)
        self._completed = counts[0]
        try:
            ray.get(self._counts.snapshot.remote(), timeout=_COUNTER_START_TIMEOUT_S)
        except ray.exceptions.GetTimeoutError:
            raise RuntimeError(
                f"Ray's helper processes did not start within {_COUNTER_START_TIMEOUT_S} seconds. "
                "Starting training through uv run is a known cause. The Ray log folder is kept."
            ) from None

    def on_episode_end(  # pyright: ignore[reportIncompatibleMethodOverride]  # RLlib's new stack supplies env_runner.
        self, *, env_runner, episode, **kwargs
    ):
        if self._counts is None:
            self._counts = ray.get_actor(_COUNTER_NAME)
        failed = episode.get_infos(-1).get("evaluator_failed", False)
        ray.get(self._counts.record.remote(failed))

    def on_sample_end(self, *, env_runner, samples, metrics_logger, **kwargs):
        steps = sum(len(episode) for episode in samples)
        scores = scores_empty_plan = 0
        score_routes = Counter()
        scoring_seconds = 0.0
        for episode in samples:
            info = episode.get_infos(-1)
            scores += info.get("scores", 0)
            score_routes.update(info.get("score_routes", {}))
            scoring_seconds += info.get("scoring_seconds", 0.0)
            scores_empty_plan += info.get("scores_empty_plan", 0)
        completed = len(samples)
        super().on_sample_end(env_runner=env_runner, samples=samples, **kwargs)
        returns = [float(episode.get_return()) for episode in samples]
        if not all(math.isfinite(value) for value in returns):
            raise ValueError("nonfinite return in a successfully scored episode")

        # RLlib joins checkpoint path segments with "--". Escape literal percent signs before that separator.
        route_keys = {route.replace("%", "%25").replace("--", "%2D%2D"): count for route, count in score_routes.items()}
        metrics_logger.log_dict(
            {
                "steps": steps,
                "scores": scores,
                "score_routes": route_keys,
                "scoring_seconds": scoring_seconds,
                "scores_empty_plan": scores_empty_plan,
                "count": len(returns),
                "sum": sum(returns),
                "dropped": completed - len(returns),
            },
            key="case_returns",
            reduce="sum",
        )
        if returns:
            metrics_logger.log_value(("case_returns", "min"), min(returns), reduce="min")
            metrics_logger.log_value(("case_returns", "max"), max(returns), reduce="max")

    def on_train_result(self, *, algorithm, result, **kwargs):
        raise_worker_error()
        config = algorithm.config
        completed, dropped = ray.get(
            self._counts.snapshot.remote()  # pyright: ignore[reportOptionalMemberAccess]  # on_algorithm_init set it.
        )
        # RLlib reports the lifetime of this new EnvRunnerGroup, even after
        # restoring the Algorithm checkpoint into it.
        previous_replies = config.env_config.get("previous_dropped_replies", 0)
        if previous_replies:
            result["fault_tolerance"]["num_env_runners_dropped_lifetime"] += previous_replies
        # Episodes the workers finished in this round but whose replies did not arrive.
        returns = (result.get("env_runners") or {}).get("case_returns") or {}
        delivered = sum(int(value) for key in ("count", "dropped") if math.isfinite(value := returns.get(key, 0)))
        undelivered = completed - self._completed - delivered
        self._completed = completed
        record_drop_share(result, config.env_config["max_drop_fraction"], completed, dropped, undelivered=undelivered)


def iteration_record(result, iteration, seconds):
    """Record delivered samples, RLlib's learner statistic and the run-wide drop counts.

    `rllib_steps_trained` stores the integer value of `num_env_steps_trained`
    under `learners` and `__all_modules__`, or zero for a missing or nonfinite
    value. Zero alone cannot tell you whether the learner updated the policy.
    The statistic does not measure sampled steps, rows contributing to the
    loss, calls to the loss function or learner updates.

    Sampled steps include failed episodes within delivered worker answers. RLlib
    reports dropped worker answers separately as a lifetime count. The case
    callback counts completed episodes across all worker incarnations and, for
    each round, those whose answers did not arrive.
    """
    runners = result.get("env_runners") or {}
    returns = runners.get("case_returns") or {}
    count = returns.get("count")
    if count is None or not math.isfinite(count):
        raise RuntimeError(
            f"iteration {iteration} received no episode: every sampling worker failed or was restarting "
            "during the round"
        )
    count = int(count)
    if count == 0:
        raise ValueError("iteration produced no successfully scored episodes")
    scores_by_route = {
        route.replace("%2D%2D", "--").replace("%25", "%"): int(value)
        for route, value in returns.get("score_routes", {}).items()
        if isinstance(value, (int, float, np.integer, np.floating)) and value > 0
    }
    steps_trained = result.get("learners", {}).get("__all_modules__", {}).get("num_env_steps_trained", 0)
    return {
        "iteration": iteration,
        "seconds": seconds,
        "steps_sampled_iteration": int(returns["steps"]),
        "scores": int(returns.get("scores", 0)),
        "scores_by_route": scores_by_route,
        "scoring_seconds": float(returns.get("scoring_seconds", 0.0)) if scores_by_route else 0.0,
        "scores_empty_plan": int(returns.get("scores_empty_plan", 0)),
        "returned_episodes": count,
        "episode_return_min": float(returns["min"]),
        "episode_return_mean": float(returns["sum"]) / count,
        "episode_return_max": float(returns["max"]),
        "rllib_steps_sampled": int(runners["num_env_steps_sampled"]),
        "rllib_steps_trained": int(steps_trained) if math.isfinite(steps_trained) else 0,
        "rllib_worker_answers_dropped_lifetime": int(result["fault_tolerance"]["num_env_runners_dropped_lifetime"]),
        "dropped_episodes_iteration": int(returns["dropped"]),
        "undelivered_episodes_iteration": int(result["scenario_sampling"]["undelivered"]),
        "episodes": int(result["scenario_sampling"]["completed"]),
        "dropped_episodes": int(result["scenario_sampling"]["dropped"]),
    }
