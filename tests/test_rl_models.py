"""Exercise raster policies directly, without starting a Ray runtime."""

import numpy as np
import torch
from ray.rllib.core.columns import Columns

from augurl.core import Budget, Plan, Units
from augurl.families.connectivity import Kernel
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.problem import Problem
from augurl.rl.env import AugurlEnv
from augurl.rl.models import RasterContextModule


def make_env(limit=6, resistance=20):
    habitat = np.zeros((3, 4), dtype=bool)
    habitat[0, 0] = habitat[-1, -1] = True
    landscape = connectivity_landscape(habitat, np.where(habitat, 1, resistance), 1)
    problem = Problem(
        landscape,
        Units(landscape.shape),
        {"restore": Restore(range(12), 1)},
        Budget({"selections": limit}),
        ReferenceEvaluator(Kernel(5, 0.5)),
    )
    return AugurlEnv(problem)


def batch(observations):
    return {
        Columns.OBS: {name: torch.from_numpy(np.stack([obs[name] for obs in observations])) for name in observations[0]}
    }


def test_every_forward_mode_masks_preferred_and_sampled_actions_and_trains():
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    observations = []
    env = make_env()
    for _ in range(6):
        obs, _ = env.reset(seed=42)
        done = False
        while not done:
            observations.append(obs)
            action = int(rng.choice(np.flatnonzero(obs["action_mask"])))
            obs, _, done, _, _ = env.step(action)
    wide_env = make_env(resistance=1e40)
    wide_obs, _ = wide_env.reset(seed=42)
    assert wide_env.observation_space.contains(wide_obs)
    observations.append(wide_obs)
    wide_env.close()
    # Keep at least one legal action while independently exercising the real-
    # unit mask. These copies cannot alter the observations used by the env.
    for index, obs in enumerate(observations):
        legal = np.flatnonzero(obs["action_mask"])
        obs["unit_valid_mask"][legal[index % len(legal)]] = 0
    inputs = batch(observations)
    legal = (inputs[Columns.OBS]["action_mask"] > 0) & (inputs[Columns.OBS]["unit_valid_mask"] > 0)
    assert legal.any(dim=1).all()
    module = RasterContextModule(
        observation_space=env.observation_space, action_space=env.action_space, model_config={"hidden": 16}
    )
    for forward in (module.forward_inference, module.forward_exploration, module.forward_train):
        logits = forward(inputs)[Columns.ACTION_DIST_INPUTS]
        assert logits.shape == legal.shape
        assert torch.isfinite(logits).all()
        assert (logits[~legal] == torch.finfo(logits.dtype).min).all()
        preferred = logits.argmax(dim=-1)
        assert legal.gather(1, preferred[:, None]).all()
        sampled = torch.distributions.Categorical(logits=logits).sample((128,))
        assert legal.unsqueeze(0).expand(128, -1, -1).gather(2, sampled.unsqueeze(-1)).all()
    values = module.compute_values(inputs)
    assert values.shape == (len(observations),)
    assert torch.isfinite(values).all()
    # PPO must be able to differentiate the train scores and value predictions.
    train_logits = module.forward_train(inputs)[Columns.ACTION_DIST_INPUTS]
    loss = train_logits[legal].square().mean() + values.square().mean()
    loss.backward()
    gradients = [parameter.grad for parameter in module.parameters() if parameter.requires_grad]
    assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)
    assert any(torch.count_nonzero(gradient) > 0 for gradient in gradients)
    env.close()


def test_preferred_action_episodes_produce_valid_core_plans_for_configured_sizes():
    parameter_counts = []
    for hidden in (8, 16):
        torch.manual_seed(42)
        env = make_env()
        module = RasterContextModule(
            observation_space=env.observation_space, action_space=env.action_space, model_config={"hidden": hidden}
        )
        parameter_counts.append(sum(parameter.numel() for parameter in module.parameters()))
        for limit in (1, 3, 6):
            episode = make_env(limit)
            obs, _ = episode.reset(seed=42)
            choices, rewards, done = [], [], False
            while not done:
                with torch.no_grad():
                    logits = module.forward_inference(batch([obs]))[Columns.ACTION_DIST_INPUTS][0]
                action = int(logits.argmax())
                assert obs["action_mask"][action] == 1
                choices.append(episode.actions[action])
                obs, earned, done, truncated, _ = episode.step(action)
                assert not truncated
                rewards.append(earned)
            assert len(choices) == limit
            assert len(set(choices)) == limit
            scored = episode.problem.score(Plan(choices))
            assert scored.plan == episode.plan
            assert scored.objective == episode.score.objective
            assert scored.state.balances == {"selections": 0}
            np.testing.assert_allclose(
                sum(rewards),
                (scored.objective - episode.problem.initial_score.objective) / episode.problem.reward_scale,
                rtol=1e-12,
                atol=1e-12,
            )
            episode.close()
        env.close()
    assert parameter_counts[0] < parameter_counts[1]
