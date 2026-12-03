"""Find the Pareto front for two habitat features on twelve sites."""

from contextlib import closing

from augurl import objective, solve
from augurl.core import Budget, Landscape, Protect, Units
from augurl.families.designation.habitat import HabitatEvaluator
from augurl.problem import Problem

amount_a = objective.Objective(terms=(objective.Term("habitat:A"),))
amount_b = objective.Objective(terms=(objective.Term("habitat:B"),))
criteria = objective.Criteria({"A": amount_a, "B": amount_b})
weights = objective.Weights((2, 1))
wish = objective.Aspirations((20, 20))
floor = objective.Floors((None, 20), weights)


def build_problem(plan_objective):
    a = [9, 5, 2, 6, 5, 9, 4, 0, 6, 0, 1, 1]
    b = [0, 5, 5, 2, 1, 0, 3, 3, 0, 2, 7, 6]
    costs = [5, 5, 1, 5, 5, 4, 2, 1, 1, 5, 4, 3]
    landscape = Landscape((1, len(costs)), 1, {})
    units = Units(landscape.shape, attributes={"cost": costs})
    protect = Protect(units.ids, costs={"money": "cost"})
    scorer = HabitatEvaluator(list(zip(a, b, strict=True)), criteria.names)
    return Problem(landscape, units, {"protect": protect}, Budget({"money": 12}), scorer, plan_objective)


def find_anchors():
    high = objective.best_alone(build_problem, criteria, solve.enumerate_plans)
    with closing(build_problem(amount_a)) as problem:
        return objective.anchors_for(problem, criteria, high)


def list_front():
    with closing(build_problem(amount_a)) as problem:
        rows = [(score.plan, criteria.of(score)) for score in solve.iter_all_scores(problem)]
    indices = solve.front(outcome for _, outcome in rows)
    front = sorted((rows[i] for i in indices), key=lambda row: row[1])
    supported = set(solve.supported(outcome for _, outcome in front))
    return len(rows), [(plan, outcome, i in supported) for i, (plan, outcome) in enumerate(front)]


def pick(preference, anchors):
    with closing(build_problem(objective.PreferenceObjective(criteria, anchors, preference))) as problem:
        return criteria.of(solve.enumerate_plans(problem).score)


if __name__ == "__main__":
    count, front = list_front()
    print("Feasible plans:", count)
    for plan, (a, b), supported in front:
        sites = sorted(site for _, site in plan.choices)
        print(f"({a:g}, {b:g})", "supported" if supported else "unsupported", "at sites", sites)

    anchors = find_anchors()
    for label, preference in (("Weights", weights), ("Aspiration", wish), ("Floor", floor)):
        a, b = pick(preference, anchors)
        print(f"{label}: ({a:g}, {b:g})")
