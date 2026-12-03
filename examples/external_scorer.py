"""Count cleared tiles with a separate command-line program."""

import json
import sys

from tiles import build_problem

from augurl.core import Plan
from augurl.evaluate.external.tool import ExternalToolEvaluator

SIGNAL = "tile_count:cleared"

PROGRAM = """from pathlib import Path
import json

faces = json.loads(Path("faces.json").read_text(encoding="utf-8"))
Path("count.txt").write_text(str(faces.count(0)), encoding="utf-8")
"""


class ClearedTilesCommand(ExternalToolEvaluator):
    name = "external_tile_count"
    provides = (SIGNAL,)
    units = {SIGNAL: "tiles"}
    required_layers = ("face",)

    def write_inputs(self, state, folder):
        faces = state.layers["face"].ravel().tolist()
        (folder / "faces.json").write_text(json.dumps(faces), encoding="utf-8")

    def command(self, folder):
        return [sys.executable, "-c", PROGRAM]

    def read_outputs(self, folder):
        return {SIGNAL: float((folder / "count.txt").read_text(encoding="utf-8"))}


problem = build_problem(ClearedTilesCommand())
plan = Plan({("set_layers", 0)})
print(problem.score(plan).indicators.values[SIGNAL])
problem.close()
