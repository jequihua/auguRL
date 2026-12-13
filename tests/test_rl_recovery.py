"""Direct training counts completed episodes across sampling worker replacements."""

import copy
import json
import os
import pickle
import sys
from collections import Counter
from contextlib import closing
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import ray
import torch
from ray import cloudpickle
from ray.rllib.algorithms.algorithm import Algorithm
from ray.rllib.algorithms.algorithm_config import AlgorithmConfig
from ray.rllib.env.env_context import EnvContext

from augurl.core import Budget, Units
from augurl.families.connectivity import Kernel
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.problem import Problem
from augurl.rl.callbacks import DropFailedEpisodes, DroppedEpisodeLimit
from augurl.rl.case_metrics import CaseTrainingCallbacks
from augurl.rl.sampling import scenario_id_at
from augurl.rl.train import ProblemEnv, _session_config, build_training_config, training_session
from augurl.rl.worker_errors import WorkerErrors
from unit.training_child import report_ray_starts, run_training_child

IDS = ("west", "east", "north")


def problem(scenario):
    landscape = connectivity_landscape([[1, 0, 0], [0, 0, 1]], [[1, 20, 20], [20, 20, 1]], 1)
    return Problem(
        landscape,
        Units(landscape.shape),
        {"restore": Restore({1, 2, 3, 4}, 1)},
        Budget({"selections": 2}),
        ReferenceEvaluator(Kernel(5, 0.5)),
    )


def configuration(workers=2):
    return build_training_config(
        scenario_factory=problem,
        scenario_ids=IDS,
        seed=42,
        num_env_runners=workers,
        train_batch_size=16,
        minibatch_size=8,
        num_epochs=1,
        hidden=8,
    )


@pytest.fixture
def session(monkeypatch):
    # A remote call has no effect until the callback waits for it.
    actor = WorkerErrors()
    handle = Mock()
    for name in ("complete", "next_episode", "snapshot", "take"):
        method = getattr(actor, name)
        getattr(handle, name).remote.side_effect = lambda *args, method=method: lambda: method(*args)
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(ray, "get_actor", {"augurl-worker-errors": handle}.__getitem__)
    monkeypatch.setattr(ray, "get", lambda pending: pending())
    config = _session_config(configuration())
    return SimpleNamespace(config=config, driver=config.callbacks_class(), actor=actor, handle=handle)


def worker_for(config, index, env=None):
    worker = SimpleNamespace(config=config, worker_index=index, callback=config.callbacks_class())
    vector = SimpleNamespace(set_attr=partial(setattr, env)) if env is not None else Mock()
    worker.callback.on_environment_created(
        env_runner=worker, env=vector, env_context=EnvContext(config.env_config, index)
    )
    return worker


def finish(worker, number, scenario, failed=False):
    info = {"scenario_id": scenario, "episode_number": number, "evaluator_failed": failed}
    episode = SimpleNamespace(get_infos={-1: info}.__getitem__)
    worker.callback.on_episode_end(env_runner=worker, episode=episode, env_index=0)


def result_of(session, steps=1):
    result = {"env_runners": {"num_env_steps_sampled": steps}}
    session.driver.on_train_result(algorithm=session, result=result)
    return result["scenario_sampling"]


@pytest.mark.parametrize("workers, callback", [(0, DropFailedEpisodes), (2, CaseTrainingCallbacks), (2, Mock)])
def test_only_standard_remote_sessions_change_callbacks(workers, callback):
    config = configuration(workers).callbacks(callback)
    assert _session_config(config) is config
    assert config.callbacks_class is callback


def test_evaluation_at_the_same_index_neither_reads_nor_changes_training_counts(session):
    training = worker_for(session.config, 1)
    finish(training, 4, "west")
    config = session.config.copy().evaluation(evaluation_num_env_runners=2).get_evaluation_config_object()
    assert config.in_evaluation
    env = SimpleNamespace(episode_number=-1)
    evaluation = worker_for(config, 1, env)
    assert env.episode_number == -1
    finish(evaluation, 0, "east", failed=True)
    session.handle.next_episode.remote.assert_called_once_with(1)
    assert session.actor.next_episode(1) == 5
    assert result_of(session)["runners"][0] == {"runner": 1, "completed": {"west": 1}, "dropped": {}}


@pytest.mark.parametrize("node, same_namespace", [("local", True), ("local", False), ("fresh", False)])
def test_checkpoint_constructor_uses_its_own_live_runners(session, monkeypatch, node, same_namespace):
    # Round-trip the constructor arguments saved by Algorithm.save_to_path without starting a second runtime.
    monkeypatch.setattr(ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: "local"))
    group_config = session.config
    group_config.freeze()
    session.driver.on_algorithm_init(algorithm=session)
    finish(worker_for(group_config, 1), 4, "west")
    saved = Algorithm.get_ctor_args_and_kwargs(session)
    monkeypatch.setattr(ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: node))
    lookup = Mock(return_value=session.handle) if same_namespace else Mock(side_effect=ValueError("no managed session"))
    monkeypatch.setattr(ray, "get_actor", lookup)
    (state,), _ = cloudpickle.loads(cloudpickle.dumps(saved))
    restored = AlgorithmConfig.from_state(state)
    assert restored.env_config == configuration().env_config
    env = SimpleNamespace(episode_number=-1)
    worker = worker_for(restored, 1, env)
    assert type(worker.callback) is DropFailedEpisodes
    assert env.episode_number == -1
    finish(worker, 0, "east", failed=True)
    lookup.assert_not_called()
    rows = [{"runner": 2, "completed": {"east": 7}, "dropped": {}}]
    group = SimpleNamespace(foreach_env_runner=Mock(return_value=rows))
    algorithm = SimpleNamespace(config=restored, env_runner_group=group)
    result = {}
    restored.callbacks_class().on_train_result(algorithm=algorithm, result=result)
    assert result["scenario_sampling"] == {"completed": 7, "dropped": 0, "drop_share": 0, "runners": rows}
    session.handle.snapshot.remote.assert_not_called()
    assert session.actor.next_episode(1) == 5
    assert session.actor.snapshot(2)[0] == {"runner": 1, "completed": {"west": 1}, "dropped": {}}


def test_a_replacement_reads_the_next_draw_and_keeps_reset_options(session):
    previous = torch.get_num_threads()
    try:
        config = EnvContext(session.config.env_config, worker_index=2)
        with closing(ProblemEnv(config)) as first:
            worker = worker_for(session.config, 2, first)
            _, info = first.reset(options={"problem_id": "west"})
            assert info == {"problem_id": "west", "scenario_id": "west", "episode_number": 0}
            finish(worker, 0, "west")
            _, interrupted = first.reset()
        with closing(ProblemEnv(config)) as replacement:
            worker = worker_for(session.config, 2, replacement)
            _, resumed = replacement.reset(seed=999)
            assert resumed == interrupted
            assert resumed["episode_number"] == 1
            assert resumed["scenario_id"] == scenario_id_at(42, 2, 1, IDS)
            _, chosen = replacement.reset(options={"scenario_id": "east"})
            assert chosen["scenario_id"] == "east"
            assert chosen["episode_number"] == 2
            finish(worker, 2, "east", failed=True)
        with closing(ProblemEnv(config)) as another:
            worker_for(session.config, 2, another)
            _, next_info = another.reset()
            assert next_info["episode_number"] == 3
            assert next_info["scenario_id"] == scenario_id_at(42, 2, 3, IDS)
    finally:
        torch.set_num_threads(previous)


def test_one_snapshot_includes_unused_workers_and_earlier_incarnations(session):
    worker = worker_for(session.config, 2)
    finish(worker, 0, "east")
    first = result_of(session)
    assert first == {
        "completed": 1,
        "dropped": 0,
        "drop_share": 0,
        "runners": [
            {"runner": 1, "completed": {}, "dropped": {}},
            {"runner": 2, "completed": {"east": 1}, "dropped": {}},
        ],
    }
    session.handle.snapshot.remote.assert_called_once_with(2)
    finish(worker, 1, "west", failed=True)
    finish(worker_for(session.config, 2), 2, "east")
    other = worker_for(session.config, 1)
    for number in range(17):
        finish(other, number, "north")
    assert result_of(session) == {
        "completed": 20,
        "dropped": 1,
        "drop_share": 0.05,
        "runners": [
            {"runner": 1, "completed": {"north": 17}, "dropped": {}},
            {"runner": 2, "completed": {"east": 2, "west": 1}, "dropped": {"west": 1}},
        ],
    }
    assert session.handle.snapshot.remote.call_count == 2
    assert first["runners"][1]["completed"] == {"east": 1}


def test_the_limit_after_replacing_both_workers_precedes_an_empty_result(session):
    for batch in range(2):
        for runner, scenario in enumerate(IDS[:2], 1):
            worker = worker_for(session.config, runner)
            failures = 2 if batch == 1 and runner == 1 else 1
            for number in range(20):
                finish(worker, 20 * batch + number, scenario, failed=number < failures)
        if batch == 0:
            assert result_of(session) == {
                "completed": 40,
                "dropped": 2,
                "drop_share": 0.05,
                "runners": [
                    {"runner": 1, "completed": {"west": 20}, "dropped": {"west": 1}},
                    {"runner": 2, "completed": {"east": 20}, "dropped": {"east": 1}},
                ],
            }
    with pytest.raises(DroppedEpisodeLimit) as caught:
        session.driver.on_train_result(algorithm=session, result={})
    assert caught.value.statistics == {
        "completed": 80,
        "dropped": 5,
        "drop_share": 5 / 80,
        "runners": [
            {"runner": 1, "completed": {"west": 40}, "dropped": {"west": 3}},
            {"runner": 2, "completed": {"east": 40}, "dropped": {"east": 2}},
        ],
    }
    assert session.handle.snapshot.remote.call_count == 2
    error = caught.value
    error.add_note("trial")
    assert str(error) == "Dropped 5/80 completed episodes (6.25%); configured limit is 5.00%"
    for other in (
        copy.copy(error),
        copy.deepcopy(error),
        pickle.loads(pickle.dumps(error)),
        cloudpickle.loads(cloudpickle.dumps(error)),
    ):
        assert other is not error
        assert type(other) is DroppedEpisodeLimit
        assert other.args == error.args
        assert str(other) == str(error)
        assert other.statistics == error.statistics
        assert other.__notes__ == ["trial"]


def test_a_worker_error_precedes_the_limit_and_the_snapshot(session):
    finish(worker_for(session.config, 1), 0, "west", failed=True)
    session.actor.record((1, pickle.dumps(ValueError("refused")), "ValueError", "trace"))
    with pytest.raises(ValueError, match="refused"):
        result_of(session)
    session.handle.snapshot.remote.assert_not_called()


def test_a_lost_snapshot_ends_training(session):
    session.handle.snapshot.remote.side_effect = OSError("store lost")
    with pytest.raises(OSError, match="store lost"):
        result_of(session)
    session.handle.snapshot.remote.assert_called_once_with(2)


@pytest.mark.parametrize("steps", [None, 0, -1, float("nan"), float("inf"), -float("inf")])
def test_a_result_needs_positive_finite_sampled_steps(session, steps):
    finish(worker_for(session.config, 1), 0, "west")
    with pytest.raises(RuntimeError, match="sampled steps"):
        if steps is None:
            session.driver.on_train_result(algorithm=session, result={})
        else:
            result_of(session, steps)


def _records(directory, runner):
    return [json.loads(line) for line in (directory / f"worker-{runner}").read_text(encoding="utf-8").splitlines()]


def _replace_worker(directory):
    driver = os.getpid()
    stop = directory / "stop"

    class ObservedEnv(ProblemEnv):
        def step(self, action):
            pid = os.getpid()
            if self.runner_index == 1 and pid != driver and stop.exists() and stop.read_text() == str(pid):
                stop.rename(directory / "exited")
                os._exit(1)
            outcome = super().step(action)
            if outcome[2] or outcome[3]:
                with (directory / f"worker-{self.runner_index}").open("a", encoding="utf-8") as log:
                    print(json.dumps([pid, self.episode_number, self.problem_id]), file=log)
            return outcome

    config = configuration().environment(env=ObservedEnv)
    original = config.env_config.copy()
    with report_ray_starts(), training_session(config, directory / "tune") as algorithm:
        (state,), _ = algorithm.get_ctor_args_and_kwargs()
        assert state["callbacks_class"] is DropFailedEpisodes
        algorithm.train()
        first = _records(directory, 1)
        assert first and _records(directory, 2)
        pid = first[0][0]
        assert pid != driver
        stop.write_text(str(pid))
        for _ in range(15):
            result = algorithm.train()
            if _records(directory, 1)[-1][0] != pid:
                break
        else:
            raise AssertionError("worker 1 did not resume sampling")
        assert (directory / "exited").read_text() == str(pid)
    assert config.callbacks_class is DropFailedEpisodes
    assert config.env_config == original
    assert config.env is ObservedEnv
    runners = []
    total = 0
    for runner in (1, 2):
        rows = _records(directory, runner)
        if runner == 1:
            assert rows[: len(first)] == first
            assert len({row[0] for row in rows}) == 2
        expected = [(number, scenario_id_at(42, runner, number, IDS)) for number in range(len(rows))]
        assert [(number, scenario) for _, number, scenario in rows] == expected
        total += len(rows)
        runners.append({"runner": runner, "completed": dict(Counter(row[2] for row in rows)), "dropped": {}})
    assert result["scenario_sampling"] == {"completed": total, "dropped": 0, "drop_share": 0, "runners": runners}


def test_ppo_replaces_one_sampling_worker_and_resumes_its_draws(tmp_path):
    run_training_child([sys.executable, str(Path(__file__).resolve()), str(tmp_path)], timeout=180)


if __name__ == "__main__":
    _replace_worker(Path(sys.argv[1]))
