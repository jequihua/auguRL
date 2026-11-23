from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from problems import connectivity_problem, drawn_actions

from augurl.core import Plan, Units, action_mask


@given(st.data())
def test_choice_order_preserves_layers_and_balances(data):
    problem = connectivity_problem(data.draw, min_choices=2)
    actions = drawn_actions(problem, data.draw, minimum=2)
    forward, backward = Plan(), Plan()
    for action in actions:
        forward = problem.apply(forward, action)
    for action in reversed(actions):
        backward = problem.apply(backward, action)
    left, right = problem.render(forward), problem.render(backward)
    assert left.layers.keys() == right.layers.keys()
    for name in left.layers:
        np.testing.assert_array_equal(left.layers[name], right.layers[name])
    assert left.balances == right.balances


@given(st.data())
def test_mask_predicts_each_action(data):
    problem = connectivity_problem(data.draw)
    plan = Plan(drawn_actions(problem, data.draw))
    before = set(plan.choices)
    mask = action_mask(problem.landscape, problem.units, problem.interventions, problem.budget, plan)
    assert set(mask) == {("restore", unit) for unit in problem.units.ids}
    for action, allowed in mask.items():
        eligible = action[1] in problem.interventions["restore"].eligible
        assert allowed == (eligible and action not in before and len(before) < problem.budget.limits["selections"])
        if allowed:
            after = problem.apply(plan, action)
            assert after.choices == before | {action}
            assert all(balance >= 0 for balance in problem.render(after).balances.values())
        else:
            with pytest.raises(ValueError):
                problem.apply(plan, action)
        assert plan.choices == before


@given(st.data())
def test_allowed_sequence_respects_selection_budget(data):
    problem = connectivity_problem(data.draw, min_choices=1)
    limit = problem.budget.limits["selections"]
    plan = Plan()
    while actions := problem.available_actions(plan):
        before = len(plan.choices)
        plan = problem.apply(plan, data.draw(st.sampled_from(actions)))
        assert len(plan.choices) == before + 1
        assert len(plan.choices) <= limit
        if len(plan.choices) == limit:
            mask = action_mask(problem.landscape, problem.units, problem.interventions, problem.budget, plan)
            assert not any(mask.values())
    assert len(plan.choices) == min(limit, len(problem.interventions["restore"].eligible))


@given(st.data())
def test_renumbered_units_preserve_objective_and_signals(data):
    problem = connectivity_problem(data.draw, min_choices=1)
    plan = Plan(drawn_actions(problem, data.draw, minimum=1))
    size = len(problem.units.ids)
    new_ids = data.draw(st.permutations(range(size, 2 * size)))
    restore = problem.interventions["restore"]
    renumbered = replace(
        problem,
        units=Units(problem.units.shape, ids=new_ids),
        interventions={"restore": replace(restore, eligible={new_ids[unit] for unit in restore.eligible})},
    )
    carried = Plan((name, new_ids[unit]) for name, unit in plan.choices)
    original, renamed = problem.score(plan), renumbered.score(carried)
    assert renamed.objective == pytest.approx(original.objective, rel=1e-12, abs=0)
    assert dict(renamed.indicators.values) == pytest.approx(dict(original.indicators.values), rel=1e-12, abs=0)
