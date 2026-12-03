"""Compare three protection plans for forty sites with meadow and marsh."""

from contextlib import closing

from augurl.families.designation.exact import regret_bracket, solve_designation
from augurl.families.designation.problem import designation_problem
from augurl.solve import greedy, greedy_gain_per_cost


def build_problem():
    # Each digit is one site's amount or cost, in site-number order.
    meadow = "6287183238496126589996503328182789548234"
    marsh = "8870038957388093156013260742999903149596"
    costs = "4135442351255545412415243355551535433231"
    return designation_problem(
        amounts=list(zip(map(int, meadow), map(int, marsh), strict=True)),
        costs=list(map(int, costs)),
        targets={"meadow": 61, "marsh": 59},
        weights={"meadow": 1, "marsh": 1},
        budget=14,
    )


def six_places(value):
    return "0.0" if round(value, 6) == 0 else f"{value:.6f}"


if __name__ == "__main__":
    with closing(build_problem()) as problem:
        shortfall = -greedy(problem).score.objective
        per_cost_shortfall = -greedy_gain_per_cost(problem, "money").score.objective
        result = solve_designation(problem)
        lower, upper = regret_bracket(shortfall, result)
        print("Greedy shortfall:", six_places(shortfall))
        print("Greedy gain per cost shortfall:", six_places(per_cost_shortfall))
        print("Integer programme shortfall:", six_places(result.objective))
        print("Lower bound:", six_places(result.bound))
        print("Gap:", six_places(result.gap))
        print("Greedy regret bracket:", six_places(lower), "to", six_places(upper))
