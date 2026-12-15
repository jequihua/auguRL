"""Inspect two designation observations before training."""

import numpy as np

from augurl.families.designation.features import designation_plan_features
from augurl.families.designation.problem import designation_problem
from augurl.rl.env import AugurlEnv
from augurl.rl.named import UnitFeatures

neighbours = {0: (1, 2), 1: (0, 3), 2: (0,), 3: (1,), 4: ()}


def degree(problem):
    return [(i, len(neighbours[i])) for i in problem.units.ids]


def protected(view):
    selected = dict(zip(view.ids, view.selected, strict=True))
    return view.ids, np.array([sum(selected[j] for j in neighbours[i]) for i in view.ids])


def show(label, observation, columns):
    real = observation["unit_valid_mask"] == 1
    rows = observation["units"][real]
    legal = observation["units"][real & (observation["action_mask"] == 1)]
    print(label)
    for i, row in enumerate(rows):
        print(i, *(f"{x:g}" for x in row))
    print("min", *(f"{x:g}" for x in rows.min(axis=0)))
    print("max", *(f"{x:g}" for x in rows.max(axis=0)))
    print("constant", *np.array(columns.units)[np.ptp(rows, axis=0) == 0])
    print("extra identical legal rows", len(legal) - len(np.unique(legal, axis=0)))
    print("plan", *(f"{x:g}" for x in observation["global"]))


def inspect(**additions):
    problem = designation_problem(
        [[2], [4], [2], [2], [2]], [1] * 5, {"fen": 10}, {"fen": 1}, 2, initially_protected=[0]
    )
    features = UnitFeatures(problem, designation_plan_features, **additions)
    print("site", *features.columns.units)
    print("plan", *features.columns.globals)
    with AugurlEnv(problem, feature_function=features, scoring="end_only", max_units=7) as env:
        start, _ = env.reset()
        show("reset", start, features.columns)
        assert start["action_mask"][1] == 1
        after, reward, done, _, _ = env.step(1)
        show("protect 1", after, features.columns)
        assert not done and reward == 0 and env.episode_score_requests == 0


inspect(static=[("degree", degree)], per_step=[("protected_neighbours", protected)], definition="links_v1")
inspect(global_values=[("choices", lambda view: view.available.sum())], definition="choices_v1")
