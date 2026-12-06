from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from augurl.families.connectivity import training_recipe
from augurl.io import load_problem
from augurl.io.synthetic import write_synthetic_case
from augurl.solve import enumerate_plans, greedy, greedy_gain_per_cost

with TemporaryDirectory() as workspace:
    case = write_synthetic_case(Path(workspace) / "my_case", size=12, seed=2)
    recipe = training_recipe(d=6, p=0.01, min_probability=0.001)
    with closing(load_problem(case, budget={"money": 1200}, recipe=recipe)) as problem:
        costs = problem.units.attributes["restoration_cost"]
        print("Costs:", dict(zip(problem.units.ids, costs.tolist(), strict=True)))
        empty = problem.initial_score.objective
        results = {
            "Greedy": greedy(problem),
            "Greedy by cost": greedy_gain_per_cost(problem, "money"),
            "Enumeration": enumerate_plans(problem),
        }
        for method, result in results.items():
            sites = sorted(unit for _, unit in result.plan.choices)
            spent = 1200 - result.score.state.balances["money"]
            gain = 100 * (result.score.objective / empty - 1)
            print(f"{method}: {sites}, spent {spent}, gain {gain:.1f}%")
