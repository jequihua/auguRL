"""Per-iteration records for PPO training on a case folder."""

import math

import ray.exceptions

from augurl.io.config import MAX_ENV_RUNNERS

from .callbacks import DropFailedEpisodes, record_drop_share

_COUNTER_NAME = "augurl-case-episode-counts"
_COUNTER_START_TIMEOUT_S = 300


def launch_seed(seed, launch):
    """Preserve the first seed and reserve room for all worker-index offsets."""
    if launch == 1:
        return seed
    return (seed + (launch - 1) * (MAX_ENV_RUNNERS + 1)) % (2**32 - MAX_ENV_RUNNERS)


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
    """A serial Ray actor shared by all sampling workers in one PPO session."""

    def __init__(self, completed=0, dropped=0):
        self.completed = completed
        self.dropped = dropped

    def record(self, failed):
        self.completed += 1
        self.dropped += int(failed)

    def snapshot(self):
        return self.completed, self.dropped


class CaseTrainingCallbacks(DropFailedEpisodes):
    """Count completed episodes independently of the answers delivered to PPO."""

    _counts = None

    def on_algorithm_init(self, *, algorithm, **kwargs):
        # ppo_session starts a private local runtime for each run. The driver
        # owns this actor, so a replacement sampling worker finds the same counts.
        counter = ray.remote(  # pyright: ignore[reportCallIssue]  # Ray's remote overload omits the actor name option.
            num_cpus=0, name=_COUNTER_NAME
        )(EpisodeCounts)
        self._counts = counter.remote(*algorithm.config.env_config.get("previous_episode_counts", (0, 0)))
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
        for episode in samples:
            info = episode.get_infos(-1)
            scores += info.get("scores", 0)
            scores_empty_plan += info.get("scores_empty_plan", 0)
        completed = len(samples)
        super().on_sample_end(env_runner=env_runner, samples=samples, **kwargs)
        returns = [float(episode.get_return()) for episode in samples]
        if not all(math.isfinite(value) for value in returns):
            raise ValueError("nonfinite return in a successfully scored episode")

        metrics_logger.log_dict(
            {
                "steps": steps,
                "scores": scores,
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
        config = algorithm.config
        completed, dropped = ray.get(
            self._counts.snapshot.remote()  # pyright: ignore[reportOptionalMemberAccess]  # on_algorithm_init set it.
        )
        # RLlib reports the lifetime of this new EnvRunnerGroup, even after
        # restoring the Algorithm checkpoint into it.
        previous_replies = config.env_config.get("previous_dropped_replies", 0)
        if previous_replies:
            result["fault_tolerance"]["num_env_runners_dropped_lifetime"] += previous_replies
        record_drop_share(result, config.env_config["max_drop_fraction"], completed, dropped)


def iteration_record(result, iteration, seconds):
    """Record delivered samples, learner step visits, and the run-wide drop counts.

    Sampled steps include failed episodes within delivered worker answers. RLlib
    reports dropped worker answers separately as a lifetime count. The case
    callback counts completed episodes across all worker incarnations.
    """
    runners = result["env_runners"]
    returns = runners["case_returns"]
    count = int(returns["count"])
    if count == 0:
        raise ValueError("iteration produced no successfully scored episodes")
    return {
        "iteration": iteration,
        "seconds": seconds,
        "steps_sampled_iteration": int(returns["steps"]),
        "scores": int(returns.get("scores", 0)),
        "scores_empty_plan": int(returns.get("scores_empty_plan", 0)),
        "returned_episodes": count,
        "episode_return_min": float(returns["min"]),
        "episode_return_mean": float(returns["sum"]) / count,
        "episode_return_max": float(returns["max"]),
        "rllib_steps_sampled": int(runners["num_env_steps_sampled"]),
        "rllib_steps_trained": int(result["learners"]["__all_modules__"]["num_env_steps_trained"]),
        "rllib_worker_answers_dropped_lifetime": int(result["fault_tolerance"]["num_env_runners_dropped_lifetime"]),
        "dropped_episodes_iteration": int(returns["dropped"]),
        "episodes": int(result["scenario_sampling"]["completed"]),
        "dropped_episodes": int(result["scenario_sampling"]["dropped"]),
    }
