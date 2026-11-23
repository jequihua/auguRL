"""Hand calculations, an independent enumeration and fixed toy-generator hashes."""

import hashlib
from dataclasses import replace
from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest

from augurl.core import Plan
from augurl.evaluate import EVALUATORS
from augurl.families.designation.habitat import HabitatEvaluator
from augurl.families.designation.problem import designation_problem, toy_designation_problem
from augurl.families.designation.shortfall import ShortfallObjective
from augurl.objective import reward
from augurl.solve import enumerate_plans


def test_c4_shortfall_hand_calculated_table_and_rejected_values():
    # h, t, w, L. Fulfilled targets retain their weight in the denominator;
    # zero targets do not, and zero-weight features still require valid amounts.
    cases = [
        ([0, 0], [4, 8], [1, 3], 1),
        ([2, 6], [4, 8], [1, 3], 5 / 16),
        ([8, 4], [4, 8], [1, 3], 3 / 8),
        ([8, 12], [4, 8], [1, 3], 0),
        ([10, 4], [0, 8], [100, 3], 1 / 2),
        ([2, 0], [4, 8], [1, 0], 1 / 2),
        ([2, 0], [0, 0], [0, 0], 0),
        ([2, 0], [0, 0], [1, 3], 0),
        ([0, 4], [4, 8], [1e308, 1e308], 3 / 4),
        ([1e308, 0], [1e-308, 8], [1, 1], 1 / 2),
        ([0, 0], [4, 8], [0, 0], None),
        ([0, 0], [0, 8], [1, 0], None),
    ]
    for invalid in (-1, np.nan, np.inf, -np.inf):
        cases.extend(
            (
                ([invalid, 0], [4, 8], [1, 3], None),
                ([0, invalid], [4, 0], [1, 0], None),
                ([0, 0], [invalid, 8], [1, 3], None),
                ([0, 0], [4, 8], [invalid, 3], None),
            )
        )

    def check_score(amounts, targets, weights, expected):
        def score():
            objective = ShortfallObjective(
                dict(zip(("a", "b"), targets, strict=False)), dict(zip(("a", "b"), weights, strict=False))
            )
            assert objective.static_scale({}) == 1.0
            return objective.evaluate(
                SimpleNamespace(values=dict(zip(("habitat:a", "habitat:b"), amounts, strict=False))), {}
            )

        if expected is None:
            with pytest.raises(ValueError):
                score()
        else:
            assert score() == pytest.approx(-expected), (amounts, targets, weights)

    for amounts, targets, weights, expected in cases:
        check_score(amounts, targets, weights, expected)
    for targets, weights, amounts in (
        ({"a": 1}, {}, {"habitat:a": 0}),
        ({"a": 1, "b": 0}, {"a": 1, "b": 0}, {"habitat:a": 0}),
        ({"a": 1, "b": 1}, {"a": 1, "b": 0}, {"habitat:a": 0}),
    ):
        with pytest.raises(ValueError, match="features|feature"):
            ShortfallObjective(targets, weights).evaluate(SimpleNamespace(values=amounts), {})


def test_habitat_table_initial_protection_exclusions_reporting_and_input_validation():
    amounts = np.array([[2, 0, 7], [3, 1, 11], [0, 2, 13]], dtype=float)
    targets = {"forest": 4, "wetland": 2, "reported": 20}
    weights = {"forest": 1, "wetland": 1, "reported": 0}
    instance = designation_problem(amounts, [9, 0, 2], targets, weights, 4, initially_protected=[0, 0], excluded=[2])
    evaluator = instance.evaluator
    assert EVALUATORS["habitat"] is HabitatEvaluator
    assert instance.landscape.shape == (1, 3)
    assert instance.reward_scale == 1.0
    assert instance.initial_score.indicators.values == {
        "habitat:forest": 2,
        "habitat:wetland": 0,
        "habitat:reported": 7,
    }
    assert instance.initial_score.state.balances == {"money": 4}
    assert instance.available_actions(Plan()) == (("protect", 1),)
    scored = instance.score(instance.apply(Plan(), ("protect", 1)))
    assert scored.indicators.values == {"habitat:forest": 5, "habitat:wetland": 1, "habitat:reported": 18}
    assert scored.indicators.units == {
        "habitat:forest": "amount",
        "habitat:wetland": "amount",
        "habitat:reported": "amount",
    }
    assert scored.indicators.route == "habitat:protected_unit_sum"
    assert scored.indicators.settings == {"initially_protected_units": 1}
    assert scored.indicators.domain_area == 3
    assert scored.indicators.seconds >= 0
    assert scored.state.balances == {"money": 4}
    assert scored.objective == -0.25
    assert instance.is_complete(scored.plan)
    # Even if a rendered state also names an initial reserve, it counts once.
    duplicate = replace(scored.state, protected_units=frozenset({0, 1}))
    assert evaluator.evaluate(duplicate).values == scored.indicators.values
    amounts[:] = 100
    targets["forest"] = 100
    weights["forest"] = 100
    assert instance.score(scored.plan).objective == -0.25
    assert not evaluator.amounts.flags.writeable
    for unit_id in (0, 2):
        with pytest.raises(ValueError, match="unavailable"):
            instance.apply(Plan(), ("protect", unit_id))
    with pytest.raises(ValueError, match="missing"):
        evaluator.evaluate(replace(scored.state, protected_units=frozenset({3})))
    for invalid in (-1, np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="amounts"):
            HabitatEvaluator([[invalid]], ("a",))
        with pytest.raises(ValueError):
            designation_problem([[1]], [invalid], {"a": 1}, {"a": 1}, 1)
        with pytest.raises(ValueError):
            designation_problem([[1]], [1], {"a": 1}, {"a": 1}, invalid)
    for arguments in (
        {"amounts": [[1, 2]]},
        {"costs": [1, 2]},
        {"initially_protected": [1]},
        {"excluded": [1]},
    ):
        inputs = dict(amounts=[[1]], costs=[1], targets={"a": 1}, weights={"a": 1}, budget=1)
        inputs.update(arguments)
        with pytest.raises(ValueError):
            designation_problem(**inputs)
    instance.close()


def test_habitat_feature_labels_do_not_collide_with_connectivity_indicators():
    cases = (
        (("N",), ("habitat:N",), 3 / 4),
        (("PC",), ("habitat:PC",), 3 / 4),
        (("EC",), ("habitat:EC",), 3 / 4),
        (("PC", "EC", "N"), ("habitat:PC", "habitat:EC", "habitat:N"), 1 / 2),
        (("N", "habitat:N"), ("habitat:N", "habitat:habitat:N"), 5 / 8),
    )
    for features, indicator_names, expected_loss in cases:
        amounts = [[i + 1 for i in range(len(features))]]
        instance = designation_problem(amounts, [1], dict.fromkeys(features, 4), dict.fromkeys(features, 1), 1)
        assert tuple(instance.objective.targets) == features
        assert instance.evaluator.provides == indicator_names
        assert instance.initial_score.indicators.values == dict.fromkeys(indicator_names, 0)
        assert instance.initial_score.objective == -1
        scored = instance.score(instance.apply(Plan(), ("protect", 0)))
        assert scored.indicators.values == dict(zip(indicator_names, amounts[0], strict=False))
        assert scored.indicators.units == dict.fromkeys(indicator_names, "amount")
        # Amounts 1, 2, 3 with target 4 give losses 3/4, 1/2, 1/4.
        assert scored.objective == -expected_loss
        missing = dict(scored.indicators.values)
        del missing[indicator_names[-1]]
        with pytest.raises(ValueError, match="missing feature"):
            instance.objective.evaluate(SimpleNamespace(values=missing), {})


def test_designation_enumeration_matches_brute_force_and_episode_rewards_telescope():
    amounts = np.array([[2, 0], [4, 0], [0, 4], [3, 3], [1, 5], [100, 100]])
    costs = np.array([100, 2, 2, 4, 1, 0])
    instance = designation_problem(
        amounts, costs, {"a": 8, "b": 8}, {"a": 1, "b": 2}, 4, initially_protected=[0], excluded=[5]
    )
    # The oracle works directly on input arrays, without the evaluator,
    # objective, renderer, or action mask. All 2**6 subsets are considered.
    feasible = {}
    for bits in range(1 << len(costs)):
        selected = [i for i in range(len(costs)) if bits & (1 << i)]
        if 0 in selected or 5 in selected or costs[selected].sum() > 4:
            continue
        credited = amounts[[0, *selected]].sum(axis=0)
        loss = (max(0, 8 - credited[0]) / 8 + 2 * max(0, 8 - credited[1]) / 8) / 3
        feasible[Plan(frozenset(("protect", i) for i in selected))] = loss
    expected = min(feasible, key=feasible.get)
    assert expected == Plan({("protect", 2), ("protect", 4)})
    exact = enumerate_plans(instance)
    assert exact.plan == expected
    assert exact.score.objective == pytest.approx(-feasible[expected])
    assert exact.score.objective == pytest.approx(-5 / 24)
    assert exact.score.state.balances == {"money": 1}
    for actions in permutations(expected.choices):
        plan = Plan()
        previous = instance.initial_score.objective
        rewards = []
        for action in actions:
            plan = instance.apply(plan, action)
            score = instance.score(plan)
            rewards.append(reward(score.objective, previous, instance.reward_scale))
            previous = score.objective
        assert instance.is_complete(plan)
        assert sum(rewards) == pytest.approx(feasible[Plan()] - feasible[expected])
        assert sum(rewards) == pytest.approx(17 / 24)


def test_toy_generator_matches_fixed_evidence_hashes():
    # Obtained once by executing only make_instance and instance_hash extracted
    # with ast from evidence/rllib_v3/v3_common.py; the evidence is not imported.
    # Hash order: C-contiguous float64 amounts, costs, targets, then scalar budget.
    hashes = {
        1000000: "c70bc0839b9a85005e6d8773d7da0ea7aedc625b3a4e6f6942be092e223db044",
        1000001: "e2bcd893e6ac6d7dfe00bfd7a13010d9f06c315537ba356dff11fa37d11a9b4e",
    }
    for seed, expected in hashes.items():
        instance = toy_designation_problem(seed, 40, 10)
        digest = hashlib.sha256()
        for values in (
            instance.evaluator.amounts,
            instance.units.attributes["cost"],
            list(instance.objective.targets.values()),
            instance.budget.limits["money"],
        ):
            digest.update(np.ascontiguousarray(values, dtype=np.float64).tobytes())
        assert digest.hexdigest() == expected
        assert instance.landscape.shape == (1, 40)
        assert tuple(instance.objective.weights.values()) == (1,) * 10
    small = toy_designation_problem(42, 1, 3)
    assert small.evaluator.amounts.shape == (1, 3)
    assert all(target > 0 for target in small.objective.targets.values())
