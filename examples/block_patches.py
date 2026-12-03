from contextlib import closing
from dataclasses import replace

import numpy as np

from augurl.core import Budget, Plan, Units
from augurl.families.connectivity import training_recipe
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.objective import reward
from augurl.problem import Problem

habitat = np.array([[1, 1, 0, 1, 1], [1, 1, 0, 1, 1], [0, 0, 0, 0, 0]], dtype=bool)
landscape = connectivity_landscape(habitat, np.where(habitat, 1, 29), cell_size=10)
units = Units(habitat.shape)
restore = Restore(units.ids, habitat_resistance=1)
plan = Plan({("restore", 10)})  # First cell of the last row.

recipe = replace(training_recipe(15, 0.5, min_probability=0), patches="block", block_size=5)


def scores(recipe):
    with closing(
        Problem(landscape, units, {"restore": restore}, Budget({"selections": 1}), ReferenceEvaluator(recipe))
    ) as problem:
        return problem.initial_score.indicators.values, problem.score(plan).indicators.values


before, after = scores(recipe)
print(f"Before: N {before['N']:,.0f}, PC {before['PC']:.3f}")
print(f"After:  N {after['N']:,.0f}, PC {after['PC']:.3f}")
print(f"Reward: {reward(after['PC'], before['PC'], before['PC']):.3f}")

for size in (1, 2, 5):
    initial, _ = scores(replace(recipe, block_size=size))
    print(f"Block size {size}: N {initial['N']:,.0f}")

before, after = scores(replace(recipe, minarea=0.05))
print(f"Minimum 0.05 ha: N {before['N']:,.0f} before, {after['N']:,.0f} after")
