from contextlib import closing
from tempfile import TemporaryDirectory

from augurl.families.connectivity import training_recipe
from augurl.io import load_problem
from augurl.io.synthetic import write_synthetic_case
from augurl.solve import greedy

with TemporaryDirectory() as folder:
    case = write_synthetic_case(folder, size=12, seed=1)
    recipe = training_recipe(6, 0.01, min_probability=0.001)
    with closing(load_problem(case, budget=2, recipe=recipe)) as problem:
        result = greedy(problem)
        candidates = sorted(unit for _, unit in result.plan.choices)
        gain = result.score.objective / problem.initial_score.objective - 1
        print("Chosen candidates:", candidates)
        print(f"Gain in connectivity: {gain:.1%}")
