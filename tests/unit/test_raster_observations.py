import numpy as np
import pytest

from augurl.core import Budget, Landscape, Plan, SetLayers, Units
from augurl.families.designation.habitat import HabitatEvaluator
from augurl.families.designation.shortfall import ShortfallObjective
from augurl.problem import Problem
from augurl.rl.env import AugurlEnv


def raster_problem(encoders):
    layers = {"height": [[1, 2]], "shade": [[4, 5]], "depth": [[6, 7]]}
    landscape = Landscape((1, 2), 1, layers, observation_layers=encoders)
    effect = SetLayers({0, 1}, {"height": 3})
    return Problem(
        landscape,
        Units(landscape.shape),
        {effect.name: effect},
        Budget({"selections": 2}),
        HabitatEvaluator([[1], [2]], ("grass",)),
        ShortfallObjective({"grass": 1}, {"grass": 1}),
    )


@pytest.mark.parametrize(
    ("encoders", "initial", "after"),
    [
        (
            {"shade": np.square, "height": np.asarray},
            [[[16, 25]], [[1, 2]], [[1, 1]]],
            [[[16, 25]], [[3, 2]], [[0, 1]]],
        ),
        ({}, [[[1, 1]]], [[[0, 1]]]),
    ],
    ids=["declared-layers", "availability-only"],
)
def test_raster_uses_active_encoders_on_rendered_layers_then_availability(encoders, initial, after):
    # The second episode shares the names but has its own encoding rules.
    first = raster_problem(dict.fromkeys(encoders, np.asarray))
    env = AugurlEnv([first, raster_problem(encoders)])
    space = env.observation_space["raster"]
    assert space.shape == (len(encoders) + 1, 1, 2)
    assert np.all(space.low == 0)
    assert np.all(np.isposinf(space.high))
    env.reset(options={"problem_id": 0})
    observation, _ = env.reset(options={"problem_id": 1})
    for actual, expected in ((observation, initial), (env.step(0)[0], after)):
        assert actual["raster"].dtype == np.float64
        assert env.observation_space.contains(actual)
        np.testing.assert_array_equal(actual["raster"], expected)


@pytest.mark.parametrize(
    "invalid",
    [
        [[-1, 2]],
        [[np.nan, 2]],
        [[np.inf, 2]],
        [[-np.inf, 2]],
        [[1j, 2]],
        [["1", "2"]],
        np.ma.array([[1, 2]], mask=[[True, False]]),
        [1, 2],
    ],
    ids=["negative", "nan", "infinity", "negative-infinity", "complex", "text", "masked", "shape"],
)
def test_invalid_encoding_names_layer_and_preserves_active_plan(invalid):
    def encode(height):
        return invalid if height[0, 0] == 3 else height

    env = AugurlEnv(raster_problem({"height": encode}))
    env.reset()
    with pytest.raises(ValueError, match="height"):
        env.step(0)
    assert env.plan == Plan()


@pytest.mark.parametrize("generated", [False, True], ids=["supplied", "generated"])
@pytest.mark.parametrize("later", [("shade", "height"), ("height", "depth")], ids=["reordered", "renamed"])
def test_new_episode_refuses_incompatible_raster_layer_names(generated, later):
    first = ("height", "shade")
    problems = [raster_problem(dict.fromkeys(names, np.asarray)) for names in (first, later)]
    env = AugurlEnv(scenario_ids=(0, 1), scenario_factory=problems.__getitem__) if generated else AugurlEnv(problems)
    env.reset(options={"problem_id": 0})
    with pytest.raises(ValueError) as error:
        env.reset(options={"problem_id": 1})
    assert str(first) in str(error.value)
    assert str(later) in str(error.value)
    assert env.problem is problems[0]
