"""Small protection problems with known outcomes for each criterion."""

import numpy as np

from augurl.core import Budget, Landscape, Protect, Units
from augurl.families.connectivity import training_recipe
from augurl.families.connectivity.fixed_graph import FixedGraphEvaluator
from augurl.families.connectivity.landscape import connectivity_landscape
from augurl.families.designation.habitat import HabitatEvaluator
from augurl.objective import Criteria, Objective, Term
from augurl.problem import Problem

PARCEL_CRITERIA = Criteria({name: Objective(terms=(Term(f"habitat:{name}"),)) for name in ("A", "B")})
STRIP_CRITERIA = Criteria({"rare": Objective(terms=(Term("habitat:rare"),)), "PC": Objective(terms=(Term("PC"),))})


def three_parcels(objective):
    return Problem(
        Landscape((1, 3), 1.0, {}),
        Units((1, 3), attributes={"cost": np.ones(3)}),
        {"protect": Protect(frozenset(range(3)), costs={"money": "cost"})},
        Budget({"money": 1}),
        HabitatEvaluator([[10, 0], [4, 4], [0, 10]], ("A", "B")),
        objective,
    )


def protected_strip(objective):
    habitat = np.array([[1, 1, 1, 1, 0, 1, 1, 1]])
    landscape = connectivity_landscape(habitat, np.where(habitat, 1, 3), 1.0)
    return Problem(
        landscape,
        Units((1, 8)),
        {"protect": Protect(frozenset(range(8)))},
        Budget({"selections": 2}),
        (
            HabitatEvaluator([[5], [0], [0], [0], [0], [0], [0], [5]], ("rare",)),
            FixedGraphEvaluator(training_recipe(2.0, 0.5, min_probability=0.0), capacity_mode="protected_habitat"),
        ),
        objective,
    )
