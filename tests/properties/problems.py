"""Small cell-unit problems for the property tests, constructed through the public API."""

import numpy as np
from hypothesis import strategies as st

from augurl.core import Budget, Plan, Units
from augurl.families.connectivity import Kernel
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.problem import Problem


def connectivity_problem(draw, *, min_choices=0):
    shape = (draw(st.integers(2, 5)), draw(st.integers(2, 5)))
    size = shape[0] * shape[1]
    cells = draw(st.permutations(range(size)))
    barriers = draw(st.integers(1, min(3, size - min_choices - 1)))
    habitats = draw(st.integers(1, size - barriers - min_choices))
    restorable = draw(st.integers(min_choices, size - barriers - habitats))

    habitat = np.zeros(shape, dtype=bool)
    habitat.flat[cells[barriers : barriers + habitats]] = True
    resistance = np.array(draw(st.lists(st.integers(1, 9), min_size=size, max_size=size)), dtype=float).reshape(shape)
    resistance.flat[cells[:barriers]] = np.nan
    landscape = connectivity_landscape(habitat, resistance, cell_size=draw(st.integers(1, 3)))
    eligible = cells[barriers + habitats : barriers + habitats + restorable]
    return Problem(
        landscape,
        Units(shape),
        {"restore": Restore(eligible, habitat_resistance=1)},
        Budget({"selections": draw(st.integers(max(1, min_choices), 4))}),
        ReferenceEvaluator(Kernel(5, 0.5)),
    )


def drawn_actions(problem, draw, *, minimum=0):
    available = problem.available_actions(Plan())
    assert set(available) == {("restore", unit) for unit in problem.interventions["restore"].eligible}
    limit = min(len(available), problem.budget.limits["selections"])
    assert limit >= minimum
    if not limit:
        return []
    return draw(st.lists(st.sampled_from(available), min_size=minimum, max_size=limit, unique=True))
