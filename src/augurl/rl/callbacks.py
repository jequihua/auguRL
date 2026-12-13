"""Drop whole failed episodes, then check the run-wide share each iteration."""

import math
from typing import cast

import ray
from ray.rllib.callbacks.callbacks import RLlibCallback

from .ray_compat import discard_failed_episode_metrics
from .worker_errors import raise_worker_error, worker_store


class EvaluationFailed(RuntimeError):
    """Scoring failed after a validated action; there is no reward."""


class DroppedEpisodeLimit(RuntimeError):
    """The run's fraction of dropped completed episodes exceeded its limit."""

    def __init__(self, statistics, limit):
        self.statistics = statistics
        super().__init__(
            f"Dropped {statistics['dropped']}/{statistics['completed']} completed episodes "
            f"({statistics['drop_share']:.2%}); configured limit is {limit:.2%}"
        )

    def __reduce__(self):
        # The message in args cannot reconstruct the statistics and limit.
        return type(self).__new__, (type(self), *self.args), self.__dict__


def runner_episode_counts(runner):
    """Read counts for the current environment only, via Gymnasium's vector API."""
    (completed,) = runner.env.unwrapped.get_attr("scenario_episodes")
    (dropped,) = runner.env.unwrapped.get_attr("dropped_episodes")
    return {"runner": runner.worker_index, "completed": dict(completed), "dropped": dict(dropped)}


def record_drop_share(result, limit, completed, dropped, **details):
    """Attach run-wide counts and enforce the strict configured threshold."""
    share = dropped / completed if completed else 0.0
    statistics = {"completed": completed, "dropped": dropped, "drop_share": share, **details}
    result["scenario_sampling"] = statistics
    if share > limit:
        raise DroppedEpisodeLimit(statistics, limit)


class DropFailedEpisodes(RLlibCallback):
    def on_sample_end(  # pyright: ignore[reportIncompatibleMethodOverride]  # RLlib's new stack supplies env_runner.
        self, *, env_runner, samples, **kwargs
    ):
        # Pieces from a failed episode cannot be recalled after an earlier
        # sample call, so refuse any configuration which could emit pieces.
        if env_runner.config.batch_mode != "complete_episodes" or any(
            not episode.is_done or episode.t_started != 0 for episode in samples
        ):
            raise ValueError("dropping failed episodes requires complete_episodes")
        failed = {episode.id_ for episode in samples if episode.get_infos(-1).get("evaluator_failed", False)}
        samples[:] = [episode for episode in samples if episode.id_ not in failed]
        # Ray 2.60 keeps a separate queue for return statistics. Do not report
        # an unscored NaN as an episode return or let it poison later means.
        discard_failed_episode_metrics(env_runner, failed)

    def on_env_runners_recreated(self, **kwargs):
        # RLlib has brought a failed worker back. If the worker reported an error, the training ends with it here.
        raise_worker_error()

    def _runner_counts(self, algorithm):
        return algorithm.env_runner_group.foreach_env_runner(
            runner_episode_counts, local_env_runner=algorithm.config.num_env_runners == 0
        )

    def on_train_result(self, *, algorithm, result, **kwargs):
        raise_worker_error()
        runners = self._runner_counts(algorithm)
        completed = sum(sum(row["completed"].values()) for row in runners)
        dropped = sum(sum(row["dropped"].values()) for row in runners)
        limit = algorithm.config.env_config["max_drop_fraction"]
        record_drop_share(result, limit, completed, dropped, runners=runners)


class _SessionEpisodes(DropFailedEpisodes):
    """Count acknowledged episodes even if the worker that sampled them has gone."""

    _store = None

    def on_algorithm_init(self, *, algorithm, **kwargs):
        # RLlib has built the callbacks and given the runner group its own configuration for restarts.
        # A checkpoint takes constructor arguments from algorithm.config, even on this same node.
        config = algorithm.config.copy(copy_frozen=False).callbacks(DropFailedEpisodes)
        config.freeze()
        algorithm.config = config

    def on_environment_created(self, *, env_runner, env, **kwargs):
        # Evaluation has its own runners with the same indices. Only training resumes a draw.
        if env_runner.config.in_evaluation or not env_runner.worker_index:
            return
        self._store = worker_store()
        next_draw = cast(int, ray.get(self._store.next_episode.remote(env_runner.worker_index)))
        env.set_attr("episode_number", next_draw - 1)

    def on_episode_end(  # pyright: ignore[reportIncompatibleMethodOverride]  # RLlib's new stack supplies env_runner.
        self, *, env_runner, episode, **kwargs
    ):
        if self._store is None:
            return
        info = episode.get_infos(-1)
        ray.get(
            self._store.complete.remote(
                env_runner.worker_index,
                info["scenario_id"],
                info["episode_number"],
                info.get("evaluator_failed", False),
            )
        )

    def _runner_counts(self, algorithm):
        return ray.get(worker_store().snapshot.remote(algorithm.config.num_env_runners))

    def on_train_result(self, *, algorithm, result, **kwargs):
        super().on_train_result(algorithm=algorithm, result=result, **kwargs)
        steps = (result.get("env_runners") or {}).get("num_env_steps_sampled")
        if steps is None or not math.isfinite(steps) or steps <= 0:
            raise RuntimeError("training iteration received no valid sampled steps from the sampling workers")
