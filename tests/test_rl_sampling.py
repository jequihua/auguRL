"""Lazy scenario construction and failure accounting without a Ray runtime."""

from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ray.rllib.env.env_context import EnvContext

from augurl.core import Budget, SetLayers, Units
from augurl.families.connectivity import Kernel
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.families.designation.features import designation_features
from augurl.families.designation.habitat import HabitatEvaluator
from augurl.families.designation.problem import designation_problem, toy_designation_problem
from augurl.problem import Problem
from augurl.rl.callbacks import DropFailedEpisodes, DroppedEpisodeLimit, runner_episode_counts
from augurl.rl.env import AugurlEnv
from augurl.rl.sampling import scenario_id_at
from augurl.rl.train import ProblemEnv, build_training_config


@pytest.fixture(autouse=True)
def restore_torch_threads():
    previous = torch.get_num_threads()
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("problem_count", [1, 2])
def test_fixed_problems_report_empty_plan_scores_at_the_first_episode_end(problem_count):
    def factory():
        return [designation_problem([[1], [1]], [1, 1], {"a": 2}, {"a": 1}, 2) for _ in range(problem_count)]

    with closing(ProblemEnv({"problem_factory": factory})) as env:
        for episode_number in range(2):
            _, info = env.reset()
            assert "scores_empty_plan" not in info
            _, _, done, _, info = env.step(0)
            assert not done
            assert "scores_empty_plan" not in info
            _, _, done, _, info = env.step(1)
            assert done
            if episode_number == 0:
                assert info["scores_empty_plan"] == problem_count
            else:
                assert "scores_empty_plan" not in info


def raster_problem(ids, cells, eligible, fractions=(1, 1, 1, 1, 1, 1), starts=(0, 1, 2, 3, 4, 5, 6), set_layers=False):
    landscape = connectivity_landscape([[1, 0, 0], [0, 0, 1]], [[1, 20, 20], [20, 20, 1]], 1)
    units = Units(
        landscape.shape, ids=ids, cells=np.asarray(cells), fractions=np.asarray(fractions), starts=np.asarray(starts)
    )
    intervention = SetLayers(eligible, {"resistance": 5}) if set_layers else Restore(eligible, 1)
    return Problem(
        landscape,
        units,
        {intervention.name: intervention},
        Budget({"selections": 1}),
        ReferenceEvaluator(Kernel(5, 0.5)),
    )


IN_ORDER = ((0, 1, 2, 3, 4, 5), (0, 1, 2, 3, 4, 5))
SWAPPED = ((0, 1, 2, 3, 4, 5), (0, 2, 1, 3, 4, 5))
REVERSED = ((15, 14, 13, 12, 11, 10), (5, 4, 3, 2, 1, 0), {11, 12, 13, 14})
THREE_UNITS = ((1, 1, 1), (0, 1, 2, 3))
REFUSAL = "^raster training rates action {0} by grid cell {0}: unit {1} must be that cell$"
NOT_ONE_CELL = "^unit does not have a single full-cell footprint$"
AT_RESET = r"\nRaised by reset {} of runner 0, for the problem {}\.$"


def unit_rows(problem, score):
    return np.ones((len(problem.units.ids), 1)), np.ones(1)


@pytest.mark.parametrize(
    ("problems", "message"),
    [
        ([REVERSED], REFUSAL.format(1, 14)),
        ([(*SWAPPED, {2, 3})], REFUSAL.format(2, 2)),
        ([(*SWAPPED, {1}), (*IN_ORDER, {1, 2})], REFUSAL.format(1, 1)),
        (
            [(*IN_ORDER, {1, 2}), (*IN_ORDER, {1, 2}), ((0, 2, 1, 3, 4, 5), (0, 1, 2, 3, 4, 5), {1})],
            REFUSAL.format(1, 1),
        ),
        ([(*IN_ORDER, {1, 2}), ((0, 1, 4), (0, 4, 2), {4}, *THREE_UNITS)], REFUSAL.format(4, 4)),
        ([(*IN_ORDER, {1, 3}, (1, 1, 1, 0.5, 1, 1))], NOT_ONE_CELL),
        (
            [((0, 1, 2, 3, 4, 5), (0, 1, 2, 2, 3, 4, 5), {1}, (1, 1, 0.5, 0.5, 1, 1, 1), (0, 1, 3, 4, 5, 6, 7))],
            NOT_ONE_CELL,
        ),
    ],
    ids=[
        "reversed",
        "two_swapped",
        "first_problem",
        "third_problem",
        "second_problem_of_three_units",
        "half_a_cell",
        "two_cells",
    ],
)
def test_raster_training_refuses_a_unit_that_is_not_the_cell_of_its_action(problems, message):
    config = build_training_config(lambda: [raster_problem(*problem) for problem in problems])
    with pytest.raises(ValueError, match=message):
        ProblemEnv(config.env_config)


@pytest.mark.parametrize(
    ("problems", "options", "mask"),
    [
        ([((10, 11, 12, 13, 14, 15), (0, 1, 2, 3, 4, 5), {11, 12, 13, 14})], {}, [0, 1, 1, 1, 1, 0]),
        ([(*SWAPPED, {3, 4})], {}, [0, 0, 0, 1, 1, 0]),
        ([((0, 1, 2, 3, 4, 5), (5, 1, 2, 3, 4, 0), {0, 3})], {}, [0, 0, 0, 1, 0, 0]),
        ([(*IN_ORDER, {1, 2}), ((20, 21, 22, 23, 24, 25), (5, 4, 3, 2, 1, 0), {21, 22})], {}, [0, 1, 1, 0, 0, 0]),
        ([((7, 9), (1, 4), {7, 9}, (1, 1), (0, 1, 2))], {}, [1, 1]),
        (
            [((0, 1, 2, 3, 4, 5, 6), (0, 0, 1, 2, 3, 4, 5), {3}, (0.5, 0.5, 1, 1, 1, 1, 1), (0, 1, 2, 3, 4, 5, 6, 7))],
            {},
            [0, 0, 0, 1, 0, 0, 0],
        ),
        (
            [((0, 1, 2), (0, 1, 2), {1, 2}, *THREE_UNITS), ((0, 1, 2), (0, 1, 2), {1}, *THREE_UNITS, True)],
            {},
            [0, 1, 1, 0, 0, 0],
        ),
        ([REVERSED], {"feature_function": unit_rows}, [0, 1, 1, 1, 1, 0]),
    ],
    ids=[
        "other_identifiers",
        "swapped_units_not_allowed",
        "swapped_unit_without_a_choice",
        "second_problem_without_actions",
        "fewer_units_than_cells",
        "more_units_than_cells",
        "two_interventions",
        "unit_rows",
    ],
)
def test_raster_training_builds_every_other_environment(problems, options, mask):
    config = build_training_config(lambda: [raster_problem(*problem) for problem in problems], **options)
    with closing(ProblemEnv(config.env_config)) as env:
        observation, _ = env.reset(options={"problem_id": 0})
        np.testing.assert_array_equal(observation["action_mask"], mask)


def test_the_environment_itself_accepts_units_in_any_order():
    with closing(AugurlEnv(raster_problem(*REVERSED))) as env:
        observation, _ = env.reset()
        np.testing.assert_array_equal(observation["action_mask"], [0, 1, 1, 1, 1, 0])


def test_fixed_problem_ownership_on_refusal(monkeypatch):
    closed = []
    monkeypatch.setattr(ReferenceEvaluator, "close", lambda evaluator: closed.append(evaluator))
    problem = raster_problem(*REVERSED)
    with pytest.raises(ValueError, match="^max_units requires a feature function$"):
        AugurlEnv(problem, max_units=6)
    assert closed == []
    with pytest.raises(ValueError, match=REFUSAL.format(1, 14)):
        ProblemEnv({"problem_factory": lambda: problem})
    assert len(closed) == 1
    assert closed[0] is problem.evaluator


@pytest.mark.parametrize(
    ("collection", "options", "message"),
    [
        (lambda a, b: [a, a, b], {"scoring": "bad"}, "scoring must be 'every_step' or 'end_only'"),
        (lambda a, b: {"a": a, "alias": a, "b": b}, {"max_units": 6}, "max_units requires a feature function"),
        (lambda a, b: [a, None, b, b], {}, "provide at least one core Problem"),
    ],
)
def test_fixed_factory_refusal_tries_each_distinct_close_once(monkeypatch, collection, options, message):
    first, second = (raster_problem(*IN_ORDER, {1, 2}) for _ in range(2))
    closed = []

    def close(evaluator):
        closed.append(evaluator)
        if evaluator is first.evaluator:
            raise OSError("close failed")

    monkeypatch.setattr(ReferenceEvaluator, "close", close)
    with pytest.raises(ValueError) as caught:
        ProblemEnv({"problem_factory": lambda: collection(first, second), **options})
    assert str(caught.value) == message
    assert caught.value.__notes__ == ["Closing a refused problem also failed: OSError."]
    assert len(closed) == 2
    assert closed[0] is first.evaluator
    assert closed[1] is second.evaluator


@pytest.mark.parametrize("as_mapping", [False, True])
def test_feature_refusal_closes_registered_problems_after_the_factory_collection_changes(monkeypatch, as_mapping):
    first, second = (raster_problem(*IN_ORDER, {1, 2}) for _ in range(2))
    supplied = {"a": first, "b": second, "alias": first} if as_mapping else [first, second, first]
    closed = []
    monkeypatch.setattr(ReferenceEvaluator, "close", lambda evaluator: closed.append(evaluator))
    failure = ValueError("features unavailable")

    def features(problem, score):
        supplied.clear()
        raise failure

    with pytest.raises(ValueError) as caught:
        ProblemEnv({"problem_factory": lambda: supplied, "feature_function": features})
    assert caught.value is failure
    assert len(closed) == 2
    assert closed[0] is first.evaluator
    assert closed[1] is second.evaluator


@pytest.mark.parametrize(
    ("first_id", "options", "error", "message"),
    [
        ([], {}, TypeError, "^unhashable type: 'list'$"),
        (0, {"max_units": 6}, ValueError, "^max_units requires a feature function$"),
        (0, {}, ValueError, REFUSAL.format(1, 14)),
    ],
)
def test_refused_first_scenario_closes_its_problem(monkeypatch, first_id, options, error, message):
    built, closed = [], []
    monkeypatch.setattr(ReferenceEvaluator, "close", lambda evaluator: closed.append(evaluator))

    def factory(scenario_id):
        assert scenario_id is first_id
        built.append(raster_problem(*REVERSED))
        return built[-1]

    with pytest.raises(error, match=message):
        ProblemEnv({"scenario_factory": factory, "scenario_ids": [first_id], **options})
    assert len(built) == 1
    assert len(closed) == 1
    assert closed[0] is built[0].evaluator


def test_failure_to_close_the_previous_problem_also_closes_the_replacement(monkeypatch):
    first, second = (raster_problem(*IN_ORDER, {1, 2}) for _ in range(2))
    failure = OSError("previous close failed")
    closed = []

    def close(evaluator):
        closed.append(evaluator)
        if evaluator is first.evaluator:
            raise failure
        raise RuntimeError("fresh close failed")

    monkeypatch.setattr(ReferenceEvaluator, "close", close)
    env = ProblemEnv({"scenario_factory": (first, second).__getitem__, "scenario_ids": range(2)})
    env.reset(options={"scenario_id": 0})
    with pytest.raises(OSError) as caught:
        env.reset(options={"scenario_id": 1})
    assert caught.value is failure
    assert failure.__notes__ == [
        "Closing a refused problem also failed: RuntimeError.",
        "Raised by reset 1 of runner 0, for the problem 1.",
    ]
    assert len(closed) == 2
    assert closed[0] is first.evaluator
    assert closed[1] is second.evaluator
    assert env.problem is first
    assert env.episode_number == 0


def test_rejected_scenario_that_reuses_the_current_problem_keeps_it_open(monkeypatch):
    closed = []
    monkeypatch.setattr(ReferenceEvaluator, "close", lambda evaluator: closed.append(evaluator))
    problem = raster_problem(*IN_ORDER, {1, 2})
    reject = False

    def features(problem, score):
        if reject:
            raise ValueError("features unavailable")
        return unit_rows(problem, score)

    env = AugurlEnv(scenario_factory=lambda _: problem, scenario_ids=range(2), feature_function=features)
    with closing(env):
        env.reset(options={"scenario_id": 0})
        reject = True
        with pytest.raises(ValueError, match="^features unavailable$"):
            env.reset(options={"scenario_id": 1})
        assert closed == []
        reject = False
        assert env.step(1)[2]
    assert len(closed) == 1
    assert closed[0] is problem.evaluator


def test_raster_training_refuses_a_generated_problem_and_keeps_the_episode(monkeypatch):
    closed = []
    monkeypatch.setattr(ReferenceEvaluator, "close", lambda evaluator: closed.append(evaluator))
    variants = [(*IN_ORDER, {1, 2}), (*SWAPPED, {1, 2}), ((0, 2, 1, 3, 4, 5), (0, 1, 2, 3, 4, 5), {1, 2})]
    built = []

    def factory(scenario_id):
        built.append(raster_problem(*variants[scenario_id]))
        return built[-1]

    env = ProblemEnv(build_training_config(scenario_factory=factory, scenario_ids=range(3)).env_config)
    with pytest.raises(ValueError, match=REFUSAL.format(1, 1)[:-1] + AT_RESET.format(0, 1)):
        env.reset(options={"scenario_id": 1})
    env.reset(options={"scenario_id": 0})
    with pytest.raises(ValueError, match=REFUSAL.format(1, 1)[:-1] + AT_RESET.format(1, 1)):
        env.reset(options={"scenario_id": 1})
    with pytest.raises(
        ValueError, match="^generated problem must match the raster shape and actions" + AT_RESET.format(1, 2)
    ):
        env.reset(options={"scenario_id": 2})
    assert closed == [problem.evaluator for problem in built[1:]]
    assert all(evaluator is problem.evaluator for evaluator, problem in zip(closed, built[1:], strict=True))
    assert len(built) == 4
    assert env.problem is built[0]
    assert env.episode_number == 0
    assert env.step(1)[2]
    with pytest.raises(ValueError, match=REFUSAL.format(1, 1)[:-1] + AT_RESET.format(1, 1)):
        env.reset(options={"scenario_id": 1})
    with pytest.raises(ValueError, match=REFUSAL.format(1, 1)):
        ProblemEnv(build_training_config(scenario_factory=factory, scenario_ids=(1, 0)).env_config)


def test_the_note_of_a_reset_names_its_number_its_runner_and_the_problem_that_was_asked_for():
    built = []

    def factory(scenario_id):
        built.append(scenario_id)
        if len(built) == 1:
            return raster_problem(*IN_ORDER, {1, 2})
        error = OSError("no layer")
        error.add_note("the factory's own note")
        raise error

    ids = ("a", "b", "c")
    config = build_training_config(scenario_factory=factory, scenario_ids=ids, seed=6)
    env = ProblemEnv(EnvContext(config.env_config, worker_index=2))
    assert scenario_id_at(6, 2, 0, ids) == "b"
    with pytest.raises(OSError, match="^no layer\n") as caught:
        env.reset()
    assert caught.value.__notes__ == ["the factory's own note", "Raised by reset 0 of runner 2, for the problem 'b'."]
    assert built == ["a", "b"]
    with pytest.raises(
        ValueError, match=r"^unknown problem ID: 'd'\nRaised by reset 0 of runner 2, for the problem 'd'\.$"
    ):
        env.reset(options={"problem_id": "d"})


class RefusesNotes(Exception):
    __notes__ = ()


def test_an_error_of_a_reset_that_refuses_a_note_is_raised_as_itself():
    def factory(scenario_id):
        if scenario_id:
            raise RefusesNotes("no layer")
        return raster_problem(*IN_ORDER, {1, 2})

    env = ProblemEnv(build_training_config(scenario_factory=factory, scenario_ids=range(2)).env_config)
    with pytest.raises(RefusesNotes, match="^no layer$") as caught:
        env.reset(options={"scenario_id": 1})
    assert caught.value.__notes__ == ()


def test_million_ids_are_lazy_explicit_resets_and_completed_counts(monkeypatch):
    built, closed = [], []
    evaluator_ids = {}
    monkeypatch.setattr(HabitatEvaluator, "close", lambda evaluator: closed.append(evaluator_ids[id(evaluator)]))

    def factory(scenario_id):
        built.append(scenario_id)
        problem = toy_designation_problem(scenario_id, 40, 2)
        evaluator_ids[id(problem.evaluator)] = scenario_id
        return problem

    ids = range(1_000_000)
    config = build_training_config(
        scenario_factory=factory, scenario_ids=ids, feature_function=designation_features, max_units=40
    )
    env = ProblemEnv(EnvContext(config.env_config, worker_index=2))
    assert env.problem_ids is ids
    assert built == [0]
    assert not env.scenario_episodes
    for number, explicit in enumerate((999_999, None, 7)):
        expected = explicit if explicit is not None else scenario_id_at(42, 2, number, ids)
        obs, info = env.reset(seed=44, options={} if explicit is None else {"scenario_id": explicit})
        assert info == {"problem_id": expected, "scenario_id": expected, "episode_number": number}
        assert built[-1] == expected
        assert len(env.problems) == 1
        while True:
            assert env.observation_space.contains(obs)
            obs, earned, done, truncated, info = env.step(int(np.flatnonzero(obs["action_mask"])[0]))
            assert "scores_empty_plan" not in info
            assert np.isfinite(earned)
            assert not truncated
            if done:
                break
        assert env.scenario_episodes[expected] == 1
        with pytest.raises(ValueError, match="ended"):
            env.step(0)
    assert sum(env.scenario_episodes.values()) == 3
    assert not env.dropped_episodes
    assert len(built) == 4
    for options in ({"scenario_id": 1_000_000}, {"scenario_id": 1, "problem_id": 2}):
        with pytest.raises(ValueError):
            env.reset(options=options)
    assert len(built) == 4
    assert env.episode_number == 2
    env.close()
    assert closed == built
    for key in ((-1, 0, 0), (0, True, 0), (0, 0, 1.5)):
        with pytest.raises(ValueError, match="nonnegative integers"):
            scenario_id_at(*key)


def test_all_failed_first_steps_leave_no_samples_and_sampling_still_finishes(monkeypatch):
    from ray.rllib.env.single_agent_env_runner import SingleAgentEnvRunner
    from ray.rllib.execution.rollout_ops import synchronous_parallel_sample

    original = HabitatEvaluator.evaluate

    def fail_after_initial(evaluator, state):
        if state.protected_units:
            raise RuntimeError("deliberate first-step evaluation failure")
        return original(evaluator, state)

    monkeypatch.setattr(HabitatEvaluator, "evaluate", fail_after_initial)
    config = build_training_config(
        lambda: toy_designation_problem(42),
        feature_function=designation_features,
        hidden=8,
        train_batch_size=4,
        minibatch_size=4,
    )
    runner = SingleAgentEnvRunner(config=config, worker_index=0)
    try:
        group = SimpleNamespace(
            num_remote_workers=lambda: 0,
            local_env_runner=runner,
            foreach_env_runner=lambda function, **kwargs: [function(runner)],
        )
        episodes, stats = synchronous_parallel_sample(
            worker_set=group, max_env_steps=4, _uses_new_env_runners=True, _return_metrics=True
        )
        assert episodes == []
        assert len(stats) == 4
        assert runner_episode_counts(runner) == {"runner": 0, "completed": {0: 4}, "dropped": {0: 4}}
        (score,) = runner.env.unwrapped.get_attr("score")
        assert not score.plan.choices
        with pytest.raises(DroppedEpisodeLimit, match=r"Dropped 4/4.*100.00%.*5.00%"):
            DropFailedEpisodes().on_train_result(
                algorithm=SimpleNamespace(config=config, env_runner_group=group), result={}
            )
    finally:
        runner.stop()


def test_end_only_failure_drops_all_unscored_steps_and_counts_one_episode(monkeypatch):
    from ray.rllib.env.single_agent_env_runner import SingleAgentEnvRunner

    calls, failed_rewards = [], []
    original_evaluate = HabitatEvaluator.evaluate
    original_sample = DropFailedEpisodes.on_sample_end

    def fail_at_end(evaluator, state):
        calls.append(len(state.protected_units))
        if len(state.protected_units) == 3:
            raise RuntimeError("deliberate final evaluation failure")
        return original_evaluate(evaluator, state)

    def inspect_failed_episode(callback, *, samples, **kwargs):
        (episode,) = samples
        assert episode.is_done
        assert bool(episode.get_infos(-1)["evaluator_failed"]) is True
        assert episode.get_infos(-1)["scores"] == 1
        assert episode.get_infos(-1)["scores_empty_plan"] == 1
        failed_rewards.extend(episode.get_rewards())
        return original_sample(callback, samples=samples, **kwargs)

    monkeypatch.setattr(HabitatEvaluator, "evaluate", fail_at_end)
    monkeypatch.setattr(DropFailedEpisodes, "on_sample_end", inspect_failed_episode)
    config = build_training_config(
        lambda: designation_problem([[1], [1], [1]], [1, 1, 1], {"a": 3}, {"a": 1}, 3),
        feature_function=designation_features,
        scoring="end_only",
        hidden=8,
    )
    runner = SingleAgentEnvRunner(config=config, worker_index=0)
    try:
        assert runner.sample(num_episodes=1) == []
        assert calls == [0, 3]
        assert len(failed_rewards) == 3
        assert failed_rewards[0] == 0.0
        assert failed_rewards[1] == 0.0
        assert np.isnan(failed_rewards[2])
        assert runner_episode_counts(runner) == {"runner": 0, "completed": {0: 1}, "dropped": {0: 1}}
        (score,) = runner.env.unwrapped.get_attr("score")
        assert len(score.plan.choices) == 2
        assert score.state.balances["money"] == 1
        assert score.indicators.values["habitat:a"] == 0.0
        assert score.objective == -1.0
    finally:
        runner.stop()


def test_drop_limit_uses_global_completed_counts_and_strict_boundary():
    rows = [
        {"runner": 1, "completed": {"a": 1}, "dropped": {"a": 1}},
        {"runner": 2, "completed": {"b": 19}, "dropped": {}},
    ]
    algorithm = SimpleNamespace(
        config=SimpleNamespace(num_env_runners=2, env_config={"max_drop_fraction": 0.05}),
        env_runner_group=SimpleNamespace(foreach_env_runner=lambda function, **kwargs: rows),
    )
    callback = DropFailedEpisodes()
    result = {}
    callback.on_train_result(algorithm=algorithm, result=result)
    assert result["scenario_sampling"]["completed"] == 20
    assert result["scenario_sampling"]["dropped"] == 1
    assert result["scenario_sampling"]["drop_share"] == 0.05
    rows[1]["completed"]["b"] = 18
    with pytest.raises(DroppedEpisodeLimit, match="Dropped 1/19") as stopped:
        callback.on_train_result(algorithm=algorithm, result={})
    assert stopped.value.statistics["completed"] == 19
    assert stopped.value.statistics["dropped"] == 1
    algorithm.config.env_config["max_drop_fraction"] = 0.1
    callback.on_train_result(algorithm=algorithm, result={})
    with pytest.raises(ValueError, match="complete_episodes"):
        callback.on_sample_end(
            env_runner=SimpleNamespace(config=SimpleNamespace(batch_mode="truncate_episodes")), samples=[]
        )
