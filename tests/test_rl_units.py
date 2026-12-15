"""Unit features and shared scoring, exercised without starting Ray."""

import numpy as np
import pytest
import torch
from ray.rllib.core.columns import Columns

from augurl.core import Budget, Plan, Protect, Units
from augurl.families.connectivity.landscape import connectivity_landscape
from augurl.families.designation.features import designation_features
from augurl.families.designation.habitat import HabitatEvaluator
from augurl.families.designation.problem import designation_problem, toy_designation_problem
from augurl.families.designation.shortfall import ShortfallObjective
from augurl.problem import Problem
from augurl.rl.env import AugurlEnv
from augurl.rl.models import RasterContextModule, UnitScorerModule
from augurl.rl.train import build_training_config


class EmptyCallable:
    def __len__(self):
        return 0

    __call__ = staticmethod(designation_features)


@pytest.mark.parametrize("algorithm", ["ppo", "impala"])
@pytest.mark.parametrize(
    "features, module, key",
    [
        (EmptyCallable(), UnitScorerModule, "units"),
        (designation_features, UnitScorerModule, "units"),
        (None, RasterContextModule, "raster"),
    ],
)
def test_training_module_matches_reset_observation(algorithm, features, module, key):
    config = build_training_config(lambda: toy_designation_problem(42), algorithm=algorithm, feature_function=features)
    assert config.rl_module_spec.module_class is module
    env = config.env(config.env_config)
    try:
        observation, _ = env.reset()
        assert observation.keys() == {key, "global", "action_mask", "unit_valid_mask"}
        assert env.observation_space.contains(observation)
    finally:
        env.close()


def polygon_problem(order=(0, 1, 2)):
    order = np.asarray(order)
    ids = np.asarray([99, 7, 42])[order]
    units = Units(
        (2, 3),
        ids=tuple(ids),
        cells=np.arange(6).reshape(3, 2)[order].ravel(),
        fractions=np.ones(6),
        starts=[0, 2, 4, 6],
        attributes={"cost": np.asarray([1, 2, 3])[order]},
    )
    return Problem(
        connectivity_landscape(np.ones((2, 3), dtype=bool), np.ones((2, 3)), 1),
        units,
        {"protect": Protect(ids, costs={"money": "cost"})},
        Budget({"money": 3}),
        HabitatEvaluator(np.asarray([[2, 0], [0, 3], [2, 2]])[order], ("a", "b")),
        objective=ShortfallObjective({"a": 3, "b": 4}, {"a": 1, "b": 2}),
    )


def make_env(problem, max_units=None):
    return AugurlEnv(problem, feature_function=designation_features, max_units=max_units)


def batch(*observations):
    return {
        Columns.OBS: {key: torch.from_numpy(np.stack([obs[key] for obs in observations])) for key in observations[0]}
    }


def make_module(env, hidden=16):
    return UnitScorerModule(
        observation_space=env.observation_space, action_space=env.action_space, model_config={"hidden": hidden}
    )


def test_designation_feature_values_weights_zero_targets_free_units_and_initial_protection():
    problem = designation_problem(
        [[2, 1, 9], [1, 0, 4], [3, 2, 8], [0, 0, 2], [4, 4, 1]],
        [2, 0, 3, 1, 6],
        {"a": 4, "b": 4, "ignored": 0},
        {"a": 1, "b": 3, "ignored": 100},
        4,
        initially_protected=[0],
        excluded=[2],
    )
    env = make_env(problem, 7)
    obs, _ = env.reset(seed=42)
    rows = obs["units"][:5]
    np.testing.assert_array_equal(rows[:, 0], [1, 0, 0, 0, 0])
    np.testing.assert_array_equal(rows[:, 1], [0, 1, 0, 1, 0])
    np.testing.assert_array_equal(rows[:, 2], [0.5, 0, 0.75, 0.25, 1.5])
    np.testing.assert_array_equal(rows[:, 3], [0, 1 / 16, 1 / 2, 0, 11 / 16])
    np.testing.assert_allclose(rows[:, 4], [0, 1 / 16, 2 / 15, 0, 11 / 120])
    np.testing.assert_array_equal(rows[:, 5:8], [[0.5, 0.25, 0], [0.25, 0, 0], [0.75, 0.5, 0], [0, 0, 0], [1, 1, 0]])
    np.testing.assert_array_equal(rows[:, 8:], [[0, 0, 0], [0.25, 0, 0], [0.5, 0.5, 0], [0, 0, 0], [0.5, 0.75, 0]])
    np.testing.assert_array_equal(obs["global"], [0.5, 0.75, 0, 1, 0.2])
    assert env.observation_space.contains(obs)
    for index in np.flatnonzero(obs["action_mask"]):
        scored = problem.score(problem.apply(env.plan, env.actions[index]))
        assert rows[index, 3] == pytest.approx(scored.objective - env.score.objective)
    obs, earned, done, _, _ = env.step(1)
    assert earned == pytest.approx(1 / 16, rel=1e-12, abs=1e-12)
    assert not done
    np.testing.assert_array_equal(obs["global"], [0.25, 0.75, 0, 1, 0.4])
    assert obs["units"][1, 0] == 1
    assert obs["units"][1, 3] == 0
    assert obs["action_mask"][3] == 1  # Zero gain is still a legal action.
    env.close()

    free = make_env(designation_problem([[1], [0]], [0, 2], {"a": 1}, {"a": 1}, 0))
    obs, _ = free.reset(seed=42)
    np.testing.assert_array_equal(obs["units"][:, 2], [0, 2])
    np.testing.assert_array_equal(obs["units"][:, 4], [1, 0])
    np.testing.assert_array_equal(obs["global"], [1, 0, 0])
    obs, _, done, _, _ = free.step(0)
    assert done
    assert free.observation_space.contains(obs)
    free.close()


def test_unit_observations_ignore_padding_and_decode_each_problems_ids():
    family = {"polygon": polygon_problem(), "table": toy_designation_problem(42, 8, 2)}
    compact, padded = make_env(family), make_env(family, 12)
    for key, problem in family.items():
        left, _ = compact.reset(options={"problem_id": key})
        right, _ = padded.reset(options={"problem_id": key})
        count = len(problem.units.ids)
        assert compact.actions == tuple(("protect", unit_id) for unit_id in problem.units.ids)
        assert padded.actions == compact.actions
        done = False
        while True:
            assert compact.observation_space.contains(left)
            assert padded.observation_space.contains(right)
            np.testing.assert_array_equal(left["global"], right["global"])
            for field in ("units", "action_mask", "unit_valid_mask"):
                np.testing.assert_array_equal(left[field], right[field][:8])
                assert not right[field][count:].any()
            np.testing.assert_array_equal(right["unit_valid_mask"][:count], np.ones(count))
            before = padded.score
            with pytest.raises(ValueError, match="padded"):
                padded.step(count)
            assert padded.score is before
            if done:
                break
            action = int(np.flatnonzero(left["action_mask"])[0])
            left, _, done, _, _ = compact.step(action)
            right, _, right_done, _, _ = padded.step(action)
            assert done == right_done
            assert compact.plan == padded.plan
    # A true polygon footprint is never converted through Units.cell().
    permutation = [2, 0, 1]
    ordered, shuffled = make_env(polygon_problem()), make_env(polygon_problem(permutation))
    left, _ = ordered.reset()
    right, _ = shuffled.reset()
    np.testing.assert_array_equal(right["units"], left["units"][permutation])
    ordered.step(0)
    shuffled.step(1)
    assert ordered.plan == shuffled.plan == Plan([("protect", 99)])
    for env in (compact, padded, ordered, shuffled):
        env.close()


def test_feature_dimensions_padding_limits_and_failed_observations_are_validated():
    problem = polygon_problem()
    for maximum in (0, 2, True, 3.5):
        with pytest.raises(ValueError, match="max_units"):
            make_env(problem, maximum)
    with pytest.raises(ValueError, match="feature function"):
        AugurlEnv(problem, max_units=3)

    def fixed_features(rows, glob):
        return lambda p, s: (rows, glob)

    for rows, glob in (
        (np.zeros((2, 1)), np.zeros(2)),
        (np.full((3, 1), np.nan), np.zeros(2)),
        (np.zeros((3, 1)), np.zeros((1, 2))),
    ):
        with pytest.raises(ValueError, match="finite unit rows"):
            AugurlEnv(problem, feature_function=fixed_features(rows, glob))

    def changing_width(problem, score):
        rows, glob = designation_features(problem, score)
        return rows[:, :-1] if score.plan.choices else rows, glob

    env = AugurlEnv(problem, feature_function=changing_width)
    obs, _ = env.reset()
    before = env.score
    with pytest.raises(ValueError, match="widths"):
        env.step(0)
    assert env.score is before
    for key, values in env._observation(problem, before).items():
        np.testing.assert_array_equal(values, obs[key])
    env.close()


def test_e3_unit_scores_and_values_ignore_row_order_and_padding_in_every_mode():
    torch.manual_seed(42)
    env = make_env(polygon_problem())
    large = make_env(polygon_problem(), 9)
    original, _ = env.reset()
    padded, _ = large.reset()
    # Nonzero invalid rows cannot enter the context even if their action mask
    # is accidentally true. One real unavailable row still belongs in the mean.
    original["action_mask"][1] = padded["action_mask"][1] = 0
    padded["units"][3:] = 1e40
    padded["action_mask"][3:] = 1
    permutation = np.asarray([7, 2, 4, 0, 5, 1, 8, 3, 6])
    shuffled = {key: values.copy() if key == "global" else values[permutation] for key, values in padded.items()}
    module, larger_module = make_module(env), make_module(large)
    larger_module.load_state_dict(module.state_dict())
    all_available = {key: values.copy() for key, values in original.items()}
    all_available["action_mask"][:] = 1
    # A real row remains context when selected or unaffordable: changing only
    # its action availability changes neither the other scores nor the value.
    with_mask = module.forward_inference(batch(original))[Columns.ACTION_DIST_INPUTS]
    without_mask = module.forward_inference(batch(all_available))[Columns.ACTION_DIST_INPUTS]
    torch.testing.assert_close(with_mask[:, [0, 2]], without_mask[:, [0, 2]], atol=1e-6, rtol=0)
    torch.testing.assert_close(
        module.compute_values(batch(original)), module.compute_values(batch(all_available)), atol=1e-6, rtol=0
    )
    for mode in ("forward_inference", "forward_exploration", "forward_train"):
        reference = getattr(module, mode)(batch(original))[Columns.ACTION_DIST_INPUTS]
        larger = getattr(larger_module, mode)(batch(padded))[Columns.ACTION_DIST_INPUTS]
        reordered = getattr(larger_module, mode)(batch(shuffled))[Columns.ACTION_DIST_INPUTS]
        torch.testing.assert_close(larger[:, :3], reference, atol=1e-6, rtol=0)
        torch.testing.assert_close(reordered[:, np.argsort(permutation)], larger, atol=1e-6, rtol=0)
    reference = module.compute_values(batch(original))
    torch.testing.assert_close(larger_module.compute_values(batch(padded)), reference, atol=1e-6, rtol=0)
    torch.testing.assert_close(larger_module.compute_values(batch(shuffled)), reference, atol=1e-6, rtol=0)
    env.close()
    large.close()


def test_unit_masks_sampling_values_and_training_gradients_without_ray():
    torch.manual_seed(42)
    env = make_env(polygon_problem(), 6)
    initial, _ = env.reset()
    after, *_ = env.step(0)
    terminal, _, done, _, _ = env.step(1)
    assert done
    # Exercise the valid mask independently from action availability.
    initial["action_mask"][3] = 1
    inputs = batch(initial, after)
    legal = (inputs[Columns.OBS]["action_mask"] > 0) & (inputs[Columns.OBS]["unit_valid_mask"] > 0)
    module = make_module(env)
    for forward in (module.forward_inference, module.forward_exploration, module.forward_train):
        logits = forward(inputs)[Columns.ACTION_DIST_INPUTS]
        assert logits.shape == (2, 6)
        assert torch.isfinite(logits).all()
        assert (logits[~legal] == torch.finfo(logits.dtype).min).all()
        assert legal.gather(1, logits.argmax(dim=-1, keepdim=True)).all()
        sampled = torch.distributions.Categorical(logits=logits).sample((128,))
        assert legal.unsqueeze(0).expand(128, -1, -1).gather(2, sampled.unsqueeze(-1)).all()
    empty = {key: np.zeros_like(value) for key, value in terminal.items()}
    values = module.compute_values(batch(initial, after, terminal, empty))
    assert values.shape == (4,)
    assert torch.isfinite(values).all()
    logits = module.forward_train(inputs)[Columns.ACTION_DIST_INPUTS]
    (logits[legal].square().mean() + values.square().mean()).backward()
    gradients = [parameter.grad for parameter in module.parameters()]
    assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)
    assert any(torch.count_nonzero(gradient) for gradient in gradients)
    env.close()


def test_preferred_unit_actions_finish_with_valid_core_plans_at_configured_sizes():
    counts = []
    for hidden in (8, 16):
        torch.manual_seed(42)
        for problem in (polygon_problem(), toy_designation_problem(42, 12, 2)):
            env = make_env(problem, 16)
            module = make_module(env, hidden)
            counts.append(sum(parameter.numel() for parameter in module.parameters()))
            observation, _ = env.reset(seed=42)
            choices, rewards, done = [], [], False
            while not done:
                logits = module.forward_inference(batch(observation))[Columns.ACTION_DIST_INPUTS][0]
                action = int(logits.argmax())
                assert observation["action_mask"][action] == 1
                choices.append(env.actions[action])
                observation, earned, done, truncated, _ = env.step(action)
                assert not truncated
                rewards.append(earned)
            scored = problem.score(Plan(choices))
            assert len(set(choices)) == len(choices)
            assert scored.plan == env.plan
            assert scored.objective == env.score.objective
            assert scored.state.balances == env.score.state.balances
            assert scored.state.balances["money"] >= 0
            assert problem.is_complete(scored.plan)
            assert sum(rewards) == pytest.approx(scored.objective - problem.initial_score.objective)
            env.close()
    assert counts[0] == counts[1]
    assert counts[0] < counts[2]
