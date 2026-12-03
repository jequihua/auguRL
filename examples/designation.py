from contextlib import closing

from augurl.families.designation.exact import regret_bracket, solve_designation
from augurl.families.designation.problem import designation_problem
from augurl.solve import greedy


def six_places(value):
    return "0.0" if round(value, 6) == 0 else f"{value:.6f}"


problem = designation_problem(
    amounts=[[4, 4], [6, 0], [0, 6]],
    costs=[2, 1, 1],
    targets={"meadow": 6, "marsh": 6},
    weights={"meadow": 1, "marsh": 1},
    budget=2,
)
with closing(problem):
    shortfall = -greedy(problem).score.objective
    result = solve_designation(problem)
    lower, upper = regret_bracket(shortfall, result)
    print("Greedy shortfall:", six_places(shortfall))
    print("Integer programme shortfall:", six_places(result.objective))
    print("Lower bound:", six_places(result.bound))
    print("Gap:", six_places(result.gap))
    print("Greedy regret bracket:", six_places(lower), "to", six_places(upper))
