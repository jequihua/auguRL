# --8<-- [start:case]
from pathlib import Path
from tempfile import TemporaryDirectory

from augurl.core import Plan
from augurl.families.connectivity import training_recipe
from augurl.io import load_problem
from augurl.io.synthetic import write_synthetic_case
from augurl.solve import greedy

workspace = TemporaryDirectory()
case = write_synthetic_case(Path(workspace.name) / "my_case", size=12, seed=1)
# --8<-- [end:case]

# --8<-- [start:problem]
recipe = training_recipe(d=6, p=0.01, min_probability=0.001)
problem = load_problem(case, budget=2, recipe=recipe)
# --8<-- [end:problem]

# --8<-- [start:empty_plan]
empty = problem.score(Plan())
print(f"Empty-plan PC: {empty.objective:.8f}")
# --8<-- [end:empty_plan]

# --8<-- [start:solver]
result = greedy(problem)
# --8<-- [end:solver]

# --8<-- [start:result]
chosen = sorted(unit_id for _, unit_id in result.plan.choices)
gain = (result.score.objective - empty.objective) / empty.objective
print("Chosen candidates:", chosen)
print(f"Restored PC: {result.score.objective:.8f}")
print(f"Gain over the empty plan: {gain:.1%}")
problem.close()
workspace.cleanup()
# --8<-- [end:result]
