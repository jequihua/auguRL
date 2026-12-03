"""Three tiles whose faces and weights determine a plan's score."""

# --8<-- [start:layers]
import numpy as np

from augurl.core import Budget, Landscape, SetLayers, Units
from augurl.evaluate import Indicators, register_signal_family
from augurl.objective import Term
from augurl.problem import Problem


def encode_face(face):
    """Show negative, cleared and positive faces as 0, 1 and 2."""
    return face + 1


def tile_grid():
    landscape = Landscape(
        (1, 3),
        1,
        {"face": [[1, -1, 1]], "weight": [[5, 3, 2]]},
        observation_layers={"face": encode_face, "weight": np.abs},
    )
    units = Units(landscape.shape)
    clear = SetLayers(units.ids, {"face": 0})
    return landscape, units, clear


# --8<-- [end:layers]

# --8<-- [start:scorer]
SIGNAL = "face_weight:balance"


class TileBalance:
    name = "tile_balance"
    provides = (SIGNAL,)
    required_layers = ("face", "weight")

    @property
    def settings(self):
        return {}

    def prepare(self, problem):
        pass

    def reading(self, state, points):
        return Indicators({SIGNAL: float(points)}, {SIGNAL: "points"}, state.domain_area, self.name, 0.0)

    def evaluate(self, state):
        return self.reading(state, (state.layers["face"] * state.layers["weight"]).sum())

    def evaluate_addition(self, before, previous, after):
        cleared = before.layers["face"] != after.layers["face"]
        removed = before.layers["face"][cleared] * before.layers["weight"][cleared]
        return self.reading(after, previous.values[SIGNAL] - removed.sum())

    def close(self):
        pass


# --8<-- [end:scorer]


# --8<-- [start:signal]
def check_balance(result):
    if result.units[SIGNAL] != "points" or not float(result.values[SIGNAL]).is_integer():
        raise ValueError("tile balance must be a whole number of points")


def balance_reference(problem):
    layers = problem.landscape.layers
    return {SIGNAL: float(np.maximum(layers["face"] * layers["weight"], 0).sum())}


register_signal_family((SIGNAL,), check_balance, references=balance_reference)
# --8<-- [end:signal]


# --8<-- [start:objective]
class BalanceObjective:
    required_indicators = (SIGNAL,)
    required_accounts = ()
    linear_terms = (Term(SIGNAL),)

    def evaluate(self, indicators, balances):
        return indicators.values[SIGNAL]

    def static_scale(self, references):
        return references[SIGNAL]


# --8<-- [end:objective]


# --8<-- [start:problem]
def build_problem(*other_producers):
    landscape, units, clear = tile_grid()
    return Problem(
        landscape,
        units,
        {clear.name: clear},
        Budget({"selections": 2}),
        (TileBalance(), *other_producers),
        BalanceObjective(),
    )


# --8<-- [end:problem]

# --8<-- [start:use]
if __name__ == "__main__":
    from augurl.core import Plan
    from augurl.evaluate import check_evaluator
    from augurl.solve import enumerate_plans, greedy

    problem = build_problem()
    clear_first = Plan({("set_layers", 0)})
    print(problem.initial_score.objective)
    print(problem.signal_references[SIGNAL])
    print(problem.score(clear_first).objective)
    check_evaluator(
        problem, (Plan(), clear_first), full_rel_tol=0, full_abs_tol=0, update_rel_tol=1e-9, update_abs_tol=0
    )
    print(enumerate_plans(problem).score.objective)
    print(greedy(problem).score.objective)
    problem.close()
# --8<-- [end:use]
