"""Check a scorer that counts cleared tiles."""

from tiles import tile_grid

from augurl.core import Budget, Plan
from augurl.evaluate import Indicators, check_evaluator
from augurl.objective import Objective, Term
from augurl.problem import Problem

SIGNAL = "tile_count:cleared"


class ClearedTiles:
    name = "cleared_tiles"
    provides = (SIGNAL,)
    required_layers = ("face",)

    def prepare(self, problem):
        pass

    def evaluate(self, state):
        count = float((state.layers["face"] == 0).sum())
        return Indicators({SIGNAL: count}, {SIGNAL: "tiles"}, state.domain_area, self.name, 0.0)

    def close(self):
        pass


landscape, units, clear = tile_grid()
problem = Problem(
    landscape, units, {clear.name: clear}, Budget({"selections": 2}), ClearedTiles(), Objective(terms=(Term(SIGNAL),))
)
plans = (Plan(), Plan({("set_layers", 0)}))
check_evaluator(problem, plans, full_rel_tol=0, full_abs_tol=0, update_rel_tol=0, update_abs_tol=0)
for plan in plans:
    print(problem.score(plan).indicators.values[SIGNAL])
problem.close()
