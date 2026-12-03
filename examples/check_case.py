from pathlib import Path
from tempfile import TemporaryDirectory

from augurl.families.connectivity import training_recipe
from augurl.io import load_problem
from augurl.io.synthetic import write_synthetic_case

with TemporaryDirectory() as workspace:
    case = write_synthetic_case(Path(workspace) / "my_case", size=12, seed=1)
    recipe = training_recipe(d=6, p=0.01, min_probability=0.001)
    problem = load_problem(case, budget=2, recipe=recipe)
    try:
        print("Grid (rows, columns):", problem.landscape.shape)
        print("Cell size in metres:", problem.landscape.cell_size)
        print("Candidates:", len(problem.units.ids))
        print("Candidate IDs:", problem.units.ids)
    finally:
        problem.close()
