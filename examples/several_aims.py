"""Compare protection plans for two habitat features on three parcels."""

# --8<-- [start:parcels]
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from augurl import objective, solve
from augurl.core import Budget, Landscape, Protect, Units
from augurl.families.designation.habitat import HabitatEvaluator
from augurl.problem import Problem


def build(plan_objective):
    landscape = Landscape((1, 3), 1, {})
    units = Units(landscape.shape)
    protect = Protect(units.ids, costs={"money": 1})
    scorer = HabitatEvaluator([[10, 0], [4, 4], [0, 10]], ("A", "B"))
    return Problem(landscape, units, {"protect": protect}, Budget({"money": 1}), scorer, plan_objective)


amount_a = objective.Objective(terms=(objective.Term("habitat:A"),))
amount_b = objective.Objective(terms=(objective.Term("habitat:B"),))
criteria = objective.Criteria({"A": amount_a, "B": amount_b})
# --8<-- [end:parcels]

# --8<-- [start:anchors]
problem = build(amount_a)
high = objective.best_alone(build, criteria, solve.enumerate_plans)
anchors = objective.anchors_for(problem, criteria, high)
print("Anchors:", anchors.low, anchors.high)
outcomes = [criteria.of(score) for score in solve.iter_complete_scores(problem)]
# --8<-- [end:anchors]

# --8<-- [start:preferences]
wish = objective.Aspirations((10, 10))
most_b = objective.Weights((0, 1))
preferences = [
    ("Weights 0.45, 0.55", objective.Weights((0.45, 0.55))),
    ("Weights 3, 1", objective.Weights((3, 1))),
    ("Aspire to 10, 10", wish),
    ("Floor A at 4.2, then B", objective.Floors((4.2, None), most_b)),
    ("Floor A at 4, then B", objective.Floors((4, None), most_b)),
]
print(f"{'Preference':24} {'Parcel 0':>8} {'Parcel 1':>8} {'Parcel 2':>8}")
for name, preference in preferences:
    values = [preference.value(outcome, anchors) for outcome in outcomes]
    print(f"{name:24}", *(f"{value:8g}" for value in values))

with closing(build(objective.PreferenceObjective(criteria, anchors, wish))) as wished:
    choice = solve.enumerate_plans(wished)
    print("Aspiration choice:", sorted(choice.plan.choices))
# --8<-- [end:preferences]

# --8<-- [start:front]
rows = solve.exact_front(problem, criteria)
for plan, outcome in rows:
    print("Front:", sorted(plan.choices), outcome)

exact = [outcome for _, outcome in rows]
found = [outcomes[0], outcomes[2]]
print(f"Reached share: {solve.reached_share(found, exact):.6g}")
print(f"Aspiration regret: {solve.regret(wish, anchors, found, exact):.2f}")
# --8<-- [end:front]

# --8<-- [start:archive]
archive = solve.Archive(criteria.names)
for score in solve.iter_all_scores(problem):
    archive.add(score, criteria, source="enumeration")
with TemporaryDirectory() as folder:
    path = Path(folder) / "plans.jsonl"
    archive.save(path)
    saved = solve.Archive.load(path)
    print("Archived plans:", len(saved.records))
    print("Archived front:", len(saved.front()))
problem.close()
# --8<-- [end:archive]
