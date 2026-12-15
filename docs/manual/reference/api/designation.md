# Designation Family

[Choose sites to protect](../../guides/designation.md) under a budget and measure how far the protected habitat
amounts fall short of their targets. The integer programme returns a feasible
plan, its weighted shortfall and the solver's bound.

::: augurl.families.designation.problem.designation_problem

::: augurl.families.designation.problem.toy_designation_problem

::: augurl.families.designation.exact.solve_designation

::: augurl.families.designation.exact.regret_bracket

::: augurl.families.designation.exact.MilpResult

::: augurl.families.designation.exact.CertificateError

::: augurl.families.designation.habitat.HabitatEvaluator

::: augurl.families.designation.shortfall.ShortfallObjective

With `end_only` scoring, choose what the policy sees between rewards.
`designation_features` uses the last recorded habitat amounts.
`designation_plan_features` sums the amounts in the current plan at each
step. Keep the function you used to train a saved policy. If you use a
custom evaluator or objective, supply your own observation function to
match its formula.

::: augurl.families.designation.features.designation_features

::: augurl.families.designation.features.designation_plan_features
