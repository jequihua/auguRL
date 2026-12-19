"""Check the configured IMPALA loss against a countdown and a scalar V-trace recurrence."""

import inspect
import math
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from ray.rllib.algorithms.impala.torch.vtrace_torch_v2 import vtrace_torch
from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from ray.rllib.connectors.learner import AddNextObservationsFromEpisodesToTrainBatch, AddOneTsToEpisodesAndTruncate
from ray.rllib.core.columns import Columns
from ray.rllib.core.distribution.torch.torch_distribution import TorchCategorical
from ray.rllib.env.single_agent_episode import SingleAgentEpisode

from augurl.rl.models import RasterContextModule, UnitScorerModule
from augurl.rl.train import build_training_config


@pytest.mark.parametrize(
    "layout, shape, model", [("raster", (1, 1, 2), RasterContextModule), ("units", (2, 1), UnitScorerModule)]
)
def test_impala_learner_and_episode_successors(layout, shape, model):
    from augurl.rl._impala import SuccessorIMPALALearner

    features = None if layout == "raster" else Mock()
    config = build_training_config(dict, algorithm="impala", feature_function=features)
    assert config.rl_module_spec.module_class is model
    assert config.learner_class is SuccessorIMPALALearner
    assert config.shuffle_batch_per_epoch is False
    assert config.batch_mode == "complete_episodes"
    pipeline = config.build_learner_connector(None, None)
    assert isinstance(pipeline[0], AddOneTsToEpisodesAndTruncate)
    (connector,) = pipeline[AddNextObservationsFromEpisodesToTrainBatch]

    episodes = []
    expected = {}
    for start in (1, 10):
        observations = [
            {
                layout: np.full(shape, start + i, dtype=np.float64),
                "global": np.array([start - i]),
                "action_mask": np.array([i == 0, i < 2], dtype=np.float32),
                "unit_valid_mask": np.ones(2, dtype=np.float32),
            }
            for i in range(3)
        ]
        episode = SingleAgentEpisode(
            observations=observations, actions=[0, 1], rewards=[1, 1], terminated=True, len_lookback_buffer=0
        )
        episodes.append(episode)
        expected[(episode.id_,)] = observations[1:]
    batch = connector(rl_module=None, batch={}, episodes=episodes, shared_data={})
    np.testing.assert_equal(batch[Columns.NEXT_OBS], expected)


def test_ppo_keeps_its_learner_and_pipeline():
    config = build_training_config(dict, algorithm="ppo")
    assert config.learner_class is PPOTorchLearner
    assert not config.build_learner_connector(None, None)[AddNextObservationsFromEpisodesToTrainBatch]


def _close(actual, expected):
    torch.testing.assert_close(actual, torch.tensor(expected, dtype=torch.float32), atol=2e-6, rtol=2e-5)


@pytest.fixture
def kernel_calls(monkeypatch):
    """Observe the real kernel where the configured learner calls it."""
    calls = []

    def observe(**inputs):
        targets, advantages = vtrace_torch(**inputs)
        calls.append((inputs, targets, advantages))
        return targets, advantages

    learner = build_training_config(dict, algorithm="impala").learner_class
    monkeypatch.setattr(inspect.getmodule(learner.compute_loss_for_module), "vtrace_torch", observe)
    return calls


def _loss(
    *,
    length,
    states,
    successors,
    rewards,
    terminal,
    mask,
    target,
    behaviour,
    gamma,
    vf_coeff,
    entropy_coeff,
    value_clip=1.0,
    policy_clip=1.0,
):
    """Supply the public loss inputs with a linear critic and a two-action policy."""
    config = build_training_config(
        dict,
        algorithm="impala",
        algorithm_options={
            "vtrace_clip_rho_threshold": value_clip,
            "vtrace_clip_pg_rho_threshold": policy_clip,
            "vf_loss_coeff": vf_coeff,
        },
    )
    config.rollout_fragment_length = length
    config.gamma = gamma  # Zero is a loss-only control.
    weight = torch.tensor(1.0, requires_grad=True)
    calls = []

    def critic(batch, embeddings=None):
        obs = batch[Columns.OBS]
        calls.append((obs, torch.is_grad_enabled()))
        return obs["global"][:, 0] * weight

    def observations(xs):
        column = torch.tensor(xs, dtype=torch.float32).unsqueeze(1)
        return {"global": column, "units": torch.stack((column, -column), dim=1)}

    module = SimpleNamespace(compute_values=critic, get_train_action_dist_cls=lambda: TorchCategorical)
    learner = SimpleNamespace(
        module={"plan": SimpleNamespace(unwrapped=lambda: module)},
        entropy_coeff_schedulers_per_module={"plan": SimpleNamespace(get_current_value=lambda: entropy_coeff)},
        metrics=Mock(),
    )
    actions = [i % 2 for i in range(len(states))]
    probabilities = [[p, 1 - p] if a == 0 else [1 - p, p] for p, a in zip(target, actions, strict=True)]
    logits = torch.tensor(probabilities).log().requires_grad_()
    batch = {
        Columns.OBS: observations(states),
        Columns.ACTIONS: torch.tensor(actions),
        Columns.ACTION_LOGP: torch.tensor(behaviour).log(),
        Columns.REWARDS: torch.tensor(rewards, dtype=torch.float32),
        Columns.TERMINATEDS: torch.tensor(terminal, dtype=torch.bool),
        Columns.LOSS_MASK: torch.tensor(mask, dtype=torch.bool),
    }
    if successors is not None:
        batch[Columns.NEXT_OBS] = observations(successors)
    loss = config.learner_class.compute_loss_for_module(
        learner, module_id="plan", config=config, batch=batch, fwd_out={Columns.ACTION_DIST_INPUTS: logits}
    )
    loss.backward()
    assert len(calls) == (1 if successors is None else 2)
    assert calls[0][1] is True
    if successors is not None:
        assert calls[1][1] is False
        torch.testing.assert_close(calls[1][0], observations(successors[-1:]), atol=0, rtol=0)
    learner.metrics.log_dict.assert_called_once()
    logged = learner.metrics.log_dict.call_args
    assert logged.kwargs == {"key": "plan", "window": 1}
    return loss, logits.grad, weight.grad, logged.args[0]


@pytest.mark.parametrize("states, successors, expected", [([3, 2], [2, 1], [3, 2]), ([1, 0], None, [1])])
def test_exact_countdown(kernel_calls, states, successors, expected):
    last = successors is None
    loss, policy_grad, value_grad, _ = _loss(
        length=2,
        states=states,
        successors=successors,
        rewards=[1, int(not last)],
        terminal=[last, False],
        mask=[True, not last],
        target=[0.5, 0.5],
        behaviour=[0.5, 0.5],
        gamma=1,
        vf_coeff=1,
        entropy_coeff=0,
    )
    ((_, targets, advantages),) = kernel_calls
    _close(targets[: len(expected), 0], expected)
    _close(advantages[: len(expected), 0], [0] * len(expected))
    _close(loss, 0)
    _close(policy_grad, [[0, 0], [0, 0]])
    _close(value_grad, 0)


def test_missing_successor_fails_before_vtrace(kernel_calls):
    with pytest.raises(KeyError) as error:
        _loss(
            length=2,
            states=[3, 2],
            successors=None,
            rewards=[1, 1],
            terminal=[False, False],
            mask=[True, True],
            target=[0.5, 0.5],
            behaviour=[0.5, 0.5],
            gamma=1,
            vf_coeff=1,
            entropy_coeff=0,
        )
    assert error.value.args == (Columns.NEXT_OBS,)
    assert not kernel_calls


def _reference(states, successors, rewards, discounts, target, behaviour, mask):
    """Work backwards per trace, then differentiate the masked loss by hand."""
    targets = [0.0] * 6
    advantages = [0.0] * 6
    for end in (2, 5):
        correction = 0.0
        for i in range(end, end - 3, -1):
            ratio = target[i] / behaviour[i]
            error = rewards[i] + discounts[i] * successors[i] - states[i]
            following = discounts[i] * correction
            advantages[i] = min(ratio, 0.7) * (error + following)
            correction = min(ratio, 1.2) * error + min(1, ratio) * following
            targets[i] = states[i] + correction

    count = sum(mask)
    pi = vf = entropy = value_grad = 0.0
    policy_grad = []
    for i, p in enumerate(target):
        h = -p * math.log(p) - (1 - p) * math.log(1 - p)
        residual = states[i] - targets[i]
        pi -= mask[i] * math.log(p) * advantages[i]
        vf += mask[i] * residual**2 / 2
        entropy += mask[i] * h
        value_grad += mask[i] * 0.37 * residual * states[i] / count
        selected = mask[i] * (-(1 - p) * advantages[i] + 0.13 * p * (math.log(p) + h)) / count
        policy_grad.append([selected, -selected] if i % 2 == 0 else [-selected, selected])
    metrics = dict(pi_loss=pi, mean_pi_loss=pi / count, vf_loss=vf, mean_vf_loss=vf / count, entropy=entropy / count)
    return targets, advantages, (pi + 0.37 * vf - 0.13 * entropy) / count, metrics, policy_grad, value_grad


@pytest.mark.parametrize("ending", ["active", "terminal", "masked"])
@pytest.mark.parametrize("gamma", [1, 0.83, 0])
def test_two_traces(kernel_calls, ending, gamma):
    states = [2, 0.4, -1, 3, 1.5, -0.5]
    successors = [0.4, -1, 3, 1.5, -0.5, 4]
    rewards = [1, -2, 0.5, 1.25, -0.75, 2]
    target = [0.3, 0.65, 0.8, 0.45, 0.2, 0.75]
    behaviour = [0.6, 0.4, 0.5, 0.5, 0.6, 0.3]
    terminal = [True, False, False, False, ending == "masked", ending == "terminal"]
    mask = [True, False, True, True, True, ending != "masked"]
    discounts = [gamma if valid and not done else 0 for valid, done in zip(mask, terminal, strict=True)]
    expected, adv, total, metrics, policy_grad, value_grad = _reference(
        states, successors, rewards, discounts, target, behaviour, mask
    )
    loss, logits_grad, weight_grad, logged = _loss(
        length=3,
        states=states,
        successors=successors if discounts[-1] else None,
        rewards=rewards,
        terminal=terminal,
        mask=mask,
        target=target,
        behaviour=behaviour,
        gamma=gamma,
        vf_coeff=0.37,
        entropy_coeff=0.13,
        value_clip=1.2,
        policy_clip=0.7,
    )

    def traces(rows):
        return [[rows[i], rows[i + 3]] for i in range(3)]

    ((inputs, targets, advantages),) = kernel_calls
    assert inputs["clip_rho_threshold"] == 1.2
    assert inputs["clip_pg_rho_threshold"] == 0.7
    torch.testing.assert_close(inputs["rewards"], torch.tensor(traces(rewards)), atol=0, rtol=0)
    _close(inputs["values"], traces(states))
    _close(inputs["discounts"], traces(discounts))
    _close(inputs["bootstrap_values"], [3, 4 if discounts[-1] else 0])
    _close(inputs["target_action_log_probs"], traces(list(map(math.log, target))))
    _close(inputs["behaviour_action_log_probs"], traces(list(map(math.log, behaviour))))
    assert not targets.requires_grad and not advantages.requires_grad
    _close(targets, traces(expected))
    _close(advantages, traces(adv))
    _close(loss, total)
    assert logged.keys() == metrics.keys()
    for name in metrics:
        _close(logged[name], metrics[name])
    _close(logits_grad, policy_grad)
    _close(weight_grad, value_grad)
