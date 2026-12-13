"""Delivered returns and run-wide episode failures have distinct scopes."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from ray.rllib.env.single_agent_episode import SingleAgentEpisode
from ray.rllib.utils.metrics.metrics_logger import MetricsLogger

from augurl.io.config import MAX_ENV_RUNNERS
from augurl.rl.callbacks import DroppedEpisodeLimit
from augurl.rl.case_metrics import (
    CaseTrainingCallbacks,
    EpisodeCounts,
    configure_case_callbacks,
    iteration_record,
    launch_seed,
)


def episode(rewards, *, failed=False, **counts):
    last_info = {"evaluator_failed": failed, **counts}
    return SingleAgentEpisode(
        observations=[0] * (len(rewards) + 1),
        actions=[0] * len(rewards),
        rewards=rewards,
        infos=[{} for _ in rewards] + [last_info],
        terminated=not failed,
        truncated=failed,
        len_lookback_buffer=0,
    )


def test_iteration_uses_only_delivered_samples_and_excludes_failed_returns():
    callback = CaseTrainingCallbacks()
    learner = MetricsLogger(root=True)
    loggers = [MetricsLogger(), MetricsLogger()]
    runner = SimpleNamespace(config=SimpleNamespace(batch_mode="complete_episodes"), _done_episodes_for_metrics=[])
    for iteration, (samples, dropped_answer, expected) in enumerate(
        [
            (
                [
                    episode([1.0, 2.0], scores=2, scores_empty_plan=1),
                    episode([5.0]),
                    episode([float("nan")], failed=True, scores=1, scores_empty_plan=1),
                ],
                [episode([90.0], scores=1, scores_empty_plan=1)],
                (4, 3, 2, 2, 3.0, 4.0, 5.0, 1),
            ),
            ([episode([-4.0])], [episode([70.0], scores=1)], (1, 0, 0, 1, -4.0, -4.0, -4.0, 0)),
        ],
        start=1,
    ):
        answers = []
        for logger, batch in zip(loggers, (samples, dropped_answer), strict=False):
            callback.on_sample_end(env_runner=runner, samples=batch, metrics_logger=logger)
            answers.append(logger.reduce())
        learner.aggregate(answers[:1], key="env_runners")
        result = learner.reduce(compile=True)
        steps, scores, empty_plan_scores, count, low, mean, high, dropped = expected
        result["env_runners"]["num_env_steps_sampled"] = steps
        result["learners"] = {"__all_modules__": {"num_env_steps_trained": 10}}
        result["fault_tolerance"] = {"num_env_runners_dropped_lifetime": iteration}
        result["scenario_sampling"] = {"completed": 4 + iteration, "dropped": 1, "undelivered": iteration - 1}
        row = iteration_record(result, iteration, 0.25)
        assert len(samples) == count
        assert row["steps_sampled_iteration"] == steps
        assert row["scores"] == scores
        assert row["scores_empty_plan"] == empty_plan_scores
        assert row["returned_episodes"] == count
        assert row["episode_return_min"] == low
        assert row["episode_return_mean"] == mean
        assert row["episode_return_max"] == high
        assert row["rllib_steps_trained"] == 10
        assert row["rllib_worker_answers_dropped_lifetime"] == iteration
        assert row["dropped_episodes_iteration"] == dropped
        assert row["dropped_episodes"] == 1
        assert row["undelivered_episodes_iteration"] == iteration - 1

    del result["env_runners"]["case_returns"]["scores_empty_plan"]
    assert iteration_record(result, iteration, 0.25)["scores_empty_plan"] == 0


def test_iteration_records_steps_when_the_learner_has_no_update():
    runner = SimpleNamespace(config=SimpleNamespace(batch_mode="complete_episodes"), _done_episodes_for_metrics=[])
    worker, learner = MetricsLogger(), MetricsLogger(root=True)
    sample = episode([1, 2], scores=2, scores_empty_plan=1, score_routes={"full": 2}, scoring_seconds=0.25)
    CaseTrainingCallbacks().on_sample_end(env_runner=runner, samples=[sample], metrics_logger=worker)
    learner.aggregate([worker.reduce()], key="env_runners")
    result = learner.reduce(compile=True)
    result["env_runners"]["num_env_steps_sampled"] = 2
    result["fault_tolerance"] = {"num_env_runners_dropped_lifetime": 0}
    result["scenario_sampling"] = {"completed": 1, "dropped": 0, "undelivered": 0}

    other_fields = []
    for metrics, expected_steps in [
        ({}, 0),
        ({"learners": {}}, 0),
        ({"learners": {"__all_modules__": {"num_env_steps_trained": float("nan")}}}, 0),
        ({"learners": {"__all_modules__": {"num_env_steps_trained": 10}}}, 10),
    ]:
        row = iteration_record({**result, **metrics}, 1, 0.25)
        assert row.pop("rllib_steps_trained") == expected_steps
        other_fields.append(row)
    assert other_fields[0] == other_fields[1] == other_fields[2] == other_fields[3]


def test_iteration_score_routes_and_scoring_seconds():
    callback = CaseTrainingCallbacks()
    runner = SimpleNamespace(config=SimpleNamespace(batch_mode="complete_episodes"), _done_episodes_for_metrics=[])
    worker, learner = MetricsLogger(), MetricsLogger(root=True)
    for iteration, (samples, routes, seconds) in enumerate(
        [
            (
                [
                    episode([1, 2], scores=2, score_routes={"full": 1, "full--local": 1}, scoring_seconds=0.25),
                    episode(
                        [1, 2, float("nan")],
                        failed=True,
                        scores=3,
                        score_routes={"full": 1, "full%2D%2Dlocal": 1},
                        scoring_seconds=0.5,
                    ),
                ],
                {"full": 2, "full--local": 1, "full%2D%2Dlocal": 1},
                0.75,
            ),
            (
                [episode([3], scores=1, score_routes={"full--local": 1}, scoring_seconds=0.125)],
                {"full--local": 1},
                0.125,
            ),
        ],
        start=1,
    ):
        callback.on_sample_end(env_runner=runner, samples=samples, metrics_logger=worker)
        learner.aggregate([worker.reduce()], key="env_runners")
        if iteration == 1:
            state = learner.get_state()
            prefix = "env_runners--case_returns--score_routes--"
            keys = [key.removeprefix(prefix) for key in state["stats"] if key.startswith(prefix)]
            assert len(keys) == len(routes)
            assert all("--" not in key for key in keys)
            learner = MetricsLogger(root=True)
            learner.set_state(state)
        result = learner.reduce(compile=True)
        result["env_runners"]["num_env_steps_sampled"] = result["env_runners"]["case_returns"]["steps"]
        result["learners"] = {"__all_modules__": {"num_env_steps_trained": 1}}
        result["fault_tolerance"] = {"num_env_runners_dropped_lifetime": 0}
        result["scenario_sampling"] = {"completed": iteration + 1, "dropped": 1, "undelivered": 0}
        row = iteration_record(result, iteration, 1)
        assert row["scores_by_route"] == routes
        assert row["scoring_seconds"] == seconds

    returns = result["env_runners"]["case_returns"]
    returns["score_routes"] = {"reference": float("nan"), "unused": 0, "reference-local": 2}
    assert iteration_record(result, iteration, 1)["scores_by_route"] == {"reference-local": 2}
    del returns["score_routes"], returns["scoring_seconds"]
    row = iteration_record(result, iteration, 1)
    assert row["scores_by_route"] == {}
    assert row["scoring_seconds"] == 0.0


@pytest.fixture
def case_run(request):
    config = Mock(env_config={"max_drop_fraction": 0.05})
    configure_case_callbacks(config, getattr(request, "param", None))
    config.callbacks.assert_called_once_with(CaseTrainingCallbacks)
    algorithm = SimpleNamespace(config=config)
    driver = CaseTrainingCallbacks()
    handle = Mock()

    def create(completed, dropped):
        counts = EpisodeCounts(completed, dropped)
        handle.record.remote.side_effect = counts.record
        handle.snapshot.remote.side_effect = counts.snapshot
        return handle

    with patch("augurl.rl.case_metrics.ray") as runtime:
        runtime.remote.return_value.return_value.remote.side_effect = create
        runtime.get_actor.return_value = handle
        runtime.get.side_effect = lambda answer, *, timeout=None: answer
        driver.on_algorithm_init(algorithm=algorithm)
        assert runtime.get.call_count == 1
        assert runtime.get.call_args.kwargs == {"timeout": 300}
        yield algorithm, driver, handle
        assert all(call.kwargs.get("timeout") is None for call in runtime.get.call_args_list[1:])


@pytest.mark.parametrize(
    "case_run", [{"episodes": 39, "dropped_episodes": 1, "rllib_worker_answers_dropped_lifetime": 3}], indirect=True
)
def test_continued_session_starts_at_the_last_committed_counts(case_run):
    algorithm, driver, _ = case_run
    worker = CaseTrainingCallbacks()
    worker.on_episode_end(env_runner=None, episode=episode([float("nan")], failed=True))
    result = {"fault_tolerance": {"num_env_runners_dropped_lifetime": 2}}
    driver.on_train_result(algorithm=algorithm, result=result)
    assert result["scenario_sampling"] == {"completed": 40, "dropped": 2, "drop_share": 0.05, "undelivered": 1}
    assert result["fault_tolerance"]["num_env_runners_dropped_lifetime"] == 5


@pytest.mark.parametrize(
    "case_run",
    [None, {"episodes": 39, "dropped_episodes": 1, "rllib_worker_answers_dropped_lifetime": 0}],
    indirect=True,
)
def test_undelivered_episodes_are_finished_minus_delivered_in_each_round(case_run):
    algorithm, driver, _ = case_run
    worker = CaseTrainingCallbacks()
    nan = float("nan")
    for finished, returns, undelivered in [
        (5, {"count": 3, "dropped": 1}, 1),
        (2, {"count": 2, "dropped": 0}, 0),
        (4, {"count": nan, "dropped": nan}, 4),
        (0, None, 0),
    ]:
        for _ in range(finished):
            worker.on_episode_end(env_runner=None, episode=episode([1.0]))
        result = {"env_runners": {"case_returns": returns}}
        driver.on_train_result(algorithm=algorithm, result=result)
        assert result["scenario_sampling"]["undelivered"] == undelivered


def test_late_replies_can_make_the_delivery_difference_negative(case_run):
    algorithm, driver, _ = case_run
    worker = CaseTrainingCallbacks()
    for iteration, (finished, total, difference) in enumerate([(3, 3, 1), (1, 4, -1)], start=1):
        for _ in range(finished):
            worker.on_episode_end(env_runner=None, episode=episode([1.0]))
        returns = {"count": 2, "dropped": 0, "steps": 2, "min": 1, "sum": 2, "max": 1}
        result = {
            "env_runners": {"case_returns": returns, "num_env_steps_sampled": 2},
            "fault_tolerance": {"num_env_runners_dropped_lifetime": 0},
        }
        driver.on_train_result(algorithm=algorithm, result=result)
        row = iteration_record(result, iteration, 0.25)
        assert row["returned_episodes"] == 2
        assert row["undelivered_episodes_iteration"] == difference
        assert row["episodes"] == total


@pytest.mark.parametrize(
    "spacing, seed, launch, expected",
    [
        (17, 42, 1, 42),
        (17, 42, 2, 59),
        (17, 42, 3, 76),
        (17, 2**32 - 1, 2, 32),
        (4097, 42, 2, 4139),
        (4097, 2**32 - 1, 2, 8192),
    ],
)
def test_launch_seed(spacing, seed, launch, expected):
    assert launch_seed(seed, launch, spacing) == expected


@pytest.mark.parametrize("spacing", [17, 4097])
@pytest.mark.parametrize("seed", [42, 2**32 - 8192, 2**32 - 1])
def test_full_sets_of_worker_seeds_do_not_overlap(seed, spacing):
    second = launch_seed(seed, 2, spacing)
    third = launch_seed(seed, 3, spacing)
    assert set(range(second, second + spacing)).isdisjoint(range(third, third + spacing))


@pytest.mark.parametrize(("seed", "original_workers"), [(42, 4), (2**32 - 1, 0)])
def test_launch_seeds_make_room_for_changed_worker_counts(seed, original_workers):
    spacing = MAX_ENV_RUNNERS + 1
    first = launch_seed(seed, 1, spacing)
    second = launch_seed(seed, 2, spacing)
    assert first == seed
    assert 0 <= second <= 2**32 - MAX_ENV_RUNNERS - 1
    assert set(range(first, first + original_workers + 1)).isdisjoint(range(second, second + MAX_ENV_RUNNERS + 1))
    assert launch_seed(seed, 3, spacing) != second


def test_drop_limit_includes_timed_out_and_recreated_runners(case_run):
    algorithm, driver, _ = case_run
    # There is deliberately no runner group to contact. The driver cannot
    # wait on an actor after Ray has already dropped its sample answer.
    runner = SimpleNamespace(config=algorithm.config, worker_index=1)
    healthy = CaseTrainingCallbacks()
    for _ in range(19):
        healthy.on_episode_end(env_runner=runner, episode=episode([1.0]))

    runner = SimpleNamespace(config=algorithm.config, worker_index=2)
    stalled = CaseTrainingCallbacks()
    stalled.on_episode_end(env_runner=runner, episode=episode([float("nan")], failed=True))
    result = {}
    driver.on_train_result(algorithm=algorithm, result=result)
    assert result["scenario_sampling"] == {"completed": 20, "dropped": 1, "drop_share": 0.05, "undelivered": 20}

    # The stalled actor dies without an on_sample_end. Its replacement uses
    # the same worker index and returns one failure and ten successful plans.
    del stalled
    replacement = CaseTrainingCallbacks()
    for _ in range(10):
        replacement.on_episode_end(env_runner=runner, episode=episode([1.0]))
    replacement.on_episode_end(env_runner=runner, episode=episode([float("nan")], failed=True))
    with pytest.raises(DroppedEpisodeLimit) as error:
        driver.on_train_result(algorithm=algorithm, result={})
    assert error.value.statistics == {"completed": 31, "dropped": 2, "drop_share": 2 / 31, "undelivered": 11}


def test_run_wide_counts_are_one_snapshot_while_another_worker_finishes(case_run):
    algorithm, driver, handle = case_run
    worker = CaseTrainingCallbacks()
    runner = SimpleNamespace(config=algorithm.config)
    good, failed = episode([1.0]), episode([float("nan")], failed=True)
    for _ in range(37):
        worker.on_episode_end(env_runner=runner, episode=good)
    worker.on_episode_end(env_runner=runner, episode=failed)

    snapshot = handle.snapshot.remote.side_effect

    def delayed_snapshot_answer():
        answer = snapshot()
        # Two new actor messages arrive after it made its snapshot but before
        # the driver receives the answer. Neither can change the earlier pair.
        worker.on_episode_end(env_runner=runner, episode=good)
        worker.on_episode_end(env_runner=runner, episode=failed)
        return answer

    with patch.object(handle.snapshot, "remote", new=delayed_snapshot_answer):
        result = {}
        driver.on_train_result(algorithm=algorithm, result=result)
    assert result["scenario_sampling"] == {"completed": 38, "dropped": 1, "drop_share": 1 / 38, "undelivered": 38}

    driver.on_train_result(algorithm=algorithm, result=result)
    assert result["scenario_sampling"] == {"completed": 40, "dropped": 2, "drop_share": 0.05, "undelivered": 2}
