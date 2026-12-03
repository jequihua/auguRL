from tiles import SIGNAL, build_problem

from augurl.core import Plan

problem = build_problem()
clear_first = Plan({("set_layers", 0)})
score = problem.score(clear_first)

print("Balances:", dict(score.state.balances))
print(SIGNAL, score.indicators.values[SIGNAL], score.indicators.units[SIGNAL])
print("Objective:", score.objective)
problem.close()
