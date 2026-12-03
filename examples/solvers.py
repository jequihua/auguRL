from contextlib import closing
from tempfile import TemporaryDirectory

from augurl.families.connectivity import training_recipe
from augurl.io import load_problem
from augurl.io.synthetic import write_synthetic_case
from augurl.solve import enumerate_plans, greedy, greedy_gain_per_cost, local_search, random_plan, rescore_plans

with TemporaryDirectory() as folder:
    case = write_synthetic_case(folder, size=12, seed=1)
    recipe = training_recipe(6, 0.01, min_probability=0.001)
    with closing(load_problem(case, budget=2, recipe=recipe)) as problem:
        start = random_plan(problem, seed=42)
        results = {
            "Random": start,
            "Greedy": greedy(problem),
            "Greedy by cost": greedy_gain_per_cost(problem, "selections"),
            "Local search": local_search(problem, start.plan, seed=42),
            "Enumeration": enumerate_plans(problem),
        }
        for method, result in results.items():
            sites = sorted(unit for _, unit in result.plan.choices)
            print(f"{method}: {sites}, PC {result.score.objective:.6g}")

        print("PC after scoring each plan again:")
        for row in rescore_plans(problem, results):
            print(f"{row['method']}: {row['objective']:.6g}")
