import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from augurl.families.connectivity import training_recipe
from augurl.io import load_problem
from augurl.io.synthetic import write_synthetic_case
from augurl.solve import greedy_local

with TemporaryDirectory() as folder:
    case = write_synthetic_case(Path(folder) / "case", size=12, seed=1)
    recipe = training_recipe(6, 0.01, min_probability=0.001)
    checkpoint = Path(folder) / "greedy.json"

    def save(state):
        pending = checkpoint.with_suffix(".tmp")
        pending.write_text(json.dumps(state), encoding="utf-8")
        pending.replace(checkpoint)

    with closing(load_problem(case, budget=2, recipe=recipe)) as problem:
        stopped = greedy_local(problem, on_choice=save, should_stop=checkpoint.exists)
        print("Choices before stopping:", len(stopped.plan.choices))

    with closing(load_problem(case, budget=2, recipe=recipe)) as problem:
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        continued = greedy_local(problem, state=saved, on_choice=save)
        unbroken = greedy_local(problem)
        print("Same plan as an unbroken search:", continued.plan == unbroken.plan)
