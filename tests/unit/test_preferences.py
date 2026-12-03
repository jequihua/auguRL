"""Rank plans by weights, floors, or aspirations in the units of their outcomes."""

from contextlib import closing
from dataclasses import FrozenInstanceError
from math import inf, nan, nextafter

import pytest
from outcome_cases import PARCEL_CRITERIA, three_parcels

from augurl.core import Plan
from augurl.objective import Anchors, Aspirations, Criteria, Floors, Objective, PreferenceObjective, Term, Weights
from augurl.rl.env import AugurlEnv
from augurl.solve import enumerate_plans, greedy, greedy_gain_per_cost, greedy_local, local_search, rescore_plans

PARCEL_ANCHORS = Anchors((0, 0), (10, 10))


@pytest.mark.parametrize(
    ("preference", "field", "expected"),
    [
        (Weights([1, 3]), "weights", (0.25, 0.75)),
        (Aspirations([1, 12]), "levels", (1, 12)),
        (Aspirations([1, 12], weights=[2, 3]), "weights", (2, 3)),
        (Floors([1, 20], then=Weights((1, 3))), "floors", (1, 20)),
    ],
)
def test_preferences_store_parameter_sequences_as_tuples(preference, field, expected):
    assert getattr(preference, field) == expected


def test_integer_preference_parameters_are_stored_as_floats():
    weights = Weights((1, 3))
    aspirations = Aspirations((1, 2), weights=(3, 4), rho=1)
    floors = Floors((1, None), then=weights, penalty=2)
    for entries in (
        weights.weights,
        aspirations.levels,
        aspirations.weights,
        (aspirations.rho, floors.floors[0], floors.penalty),
    ):
        assert all(type(entry) is float for entry in entries)


def test_aspirations_assign_unit_weights_by_default():
    assert Aspirations([1, 12]).weights == (1.0, 1.0)


@pytest.mark.parametrize(
    ("preference", "field"),
    [
        (Weights((1, 3)), "weights"),
        (Aspirations((1, 12)), "levels"),
        (Floors((1, 20), then=Weights((1, 3))), "floors"),
        (PreferenceObjective(PARCEL_CRITERIA, PARCEL_ANCHORS, Weights((1, 3))), "preference"),
    ],
)
def test_preferences_and_their_objective_are_frozen(preference, field):
    with pytest.raises(FrozenInstanceError):
        setattr(preference, field, ())


@pytest.mark.parametrize(
    ("preference", "expected"),
    [
        (Weights((1, 3)), 0.725),
        (Aspirations((1, 12), weights=(2, 3), rho=0.1), -0.37),
        (Floors((1, 20), then=Weights((1, 3)), penalty=2), -2.175),
        (Floors((None, 17), then=Floors((1, 20), then=Weights((1, 3)), penalty=2)), -2.175),
    ],
)
def test_preferences_score_outcomes_in_original_units(preference, expected):
    value = preference.value((0, 18), Anchors((-2, 10), (2, 20)))
    assert type(value) is float
    assert value == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    "build",
    [
        lambda value: Weights((1, value)),
        lambda value: Aspirations((0, value)),
        lambda value: Aspirations((1, 0), weights=(1, value)),
        lambda value: Aspirations((0, 0), rho=value),
        lambda value: Floors((0, value), then=Weights((1, 1))),
        lambda value: Floors((0, None), then=Weights((1, 1)), penalty=value),
    ],
)
def test_preference_numeric_parameters_reject_booleans_strings_and_nonfinite_values(build):
    for invalid in (True, "1", inf, -inf, nan, 10**400):
        with pytest.raises(ValueError):
            build(invalid)


@pytest.mark.parametrize(
    ("build", "args"),
    [
        (Weights, ((1,),)),
        (Weights, ((1, None),)),
        (Weights, ((-1, 2),)),
        (Weights, ((0, 0),)),
        (Weights, ((1e308, 1e308),)),
        (Aspirations, ((1,),)),
        (Aspirations, ((1, None),)),
        (Aspirations, ((0, 0), (1, None))),
        (Aspirations, ((0, 0), (0, 1))),
        (Aspirations, ((0, 0), (1, -1))),
        (Aspirations, ((0, 0), (1,))),
        (Aspirations, ((0, 0), (1, 1, 1))),
        (Aspirations, ((0, 0), None, -0.1)),
        (Aspirations, ((0, 0), None, None)),
        (Floors, ((1,), Weights((1, 1)))),
        (Floors, ((None, None), Weights((1, 1)))),
        (Floors, ((1, None), Weights((1, 1)), 0)),
        (Floors, ((1, None), Weights((1, 1)), -1)),
        (Floors, ((1, None), Weights((1, 1)), None)),
        (Floors, ((1, None), Objective())),
        (Floors, ((1, None), Weights((1, 1, 1)))),
        (Floors, ((1, None), Aspirations((1, 1, 1)))),
        (Floors, ((1, None), Floors((1, None, None), Weights((1, 1, 1))))),
    ],
)
def test_preferences_reject_invalid_parameters(build, args):
    with pytest.raises(ValueError):
        build(*args)


@pytest.mark.parametrize("preference", [Weights((0, 1)), Aspirations((1, 1)), Floors((0, None), Weights((1, 0)))])
def test_preference_value_requires_matching_dimensions(preference):
    wider = Anchors((0, 0, 0), (1, 1, 1))
    for outcome, anchors in (((0,), PARCEL_ANCHORS), ((0, 0), wider), ((0, 0, 0), wider)):
        with pytest.raises(ValueError):
            preference.value(outcome, anchors)


def test_preference_objective_checks_the_low_outcome_once_at_construction(monkeypatch):
    preference = Weights((1, 2))
    calls = []
    original_value = Weights.value

    def value(self, outcome, anchors):
        calls.append((outcome, anchors))
        return original_value(self, outcome, anchors)

    monkeypatch.setattr(Weights, "value", value)
    PreferenceObjective(PARCEL_CRITERIA, PARCEL_ANCHORS, preference)
    assert calls == [(PARCEL_ANCHORS.low, PARCEL_ANCHORS)]


@pytest.fixture
def balance_objective():
    criteria = Criteria(
        {"A": PARCEL_CRITERIA.objectives[0], "left": Objective(terms=(Term("money", source="account"),))}
    )
    return PreferenceObjective(criteria, PARCEL_ANCHORS, Weights((1, 2)))


@pytest.mark.parametrize(
    ("field", "expected"), [("required_indicators", ("habitat:A",)), ("required_accounts", ("money",))]
)
def test_preference_objective_declares_each_criterion_input(balance_objective, field, expected):
    assert getattr(balance_objective, field) == expected


def test_preference_objective_disables_the_linear_shortcut(balance_objective):
    assert balance_objective.linear_terms is None


def test_preference_objective_uses_unit_scale_for_any_reference(balance_objective):
    assert balance_objective.static_scale({"PC": 123}) == 1.0


def test_preference_objective_evaluates_its_balance_criterion(balance_objective):
    with closing(three_parcels(balance_objective)) as problem:
        assert problem.initial_score.objective == pytest.approx(1 / 15, abs=1e-12)


def test_preference_objective_rejects_incompatible_anchors_or_preferences_at_construction():
    wider = Anchors((0, 0, 0), (10, 10, 10))
    for anchors, weights in ((wider, (1, 1, 1)), (PARCEL_ANCHORS, (1, 1, 1))):
        with pytest.raises(ValueError):
            PreferenceObjective(PARCEL_CRITERIA, anchors, Weights(weights))


@pytest.mark.parametrize(
    ("preference", "cell"),
    [
        *((Weights((s, 1 - s)), 2) for s in (0, 0.1, 0.3, 0.45)),
        *((Weights((s, 1 - s)), 0) for s in (0.55, 0.7, 0.9, 1)),
        *((Aspirations(levels), 1) for levels in ((10, 10), (4, 4), (20, 20))),
        (Aspirations((10, 0)), 0),
        (Aspirations((0, 10)), 2),
        (Floors((4, None), Weights((0, 1))), 1),
        (Floors((4.2, None), Weights((0, 1))), 0),
        (Floors((5, None), Weights((0, 1))), 0),
    ],
)
def test_preference_changes_the_best_parcel(preference, cell):
    objective = PreferenceObjective(PARCEL_CRITERIA, PARCEL_ANCHORS, preference)
    with closing(three_parcels(objective)) as problem:
        assert enumerate_plans(problem).plan == Plan({("protect", cell)})


def test_floors_filter_in_original_units():
    then = Weights((0, 1))
    for floors, expected in (((9, 9), (False, False, False)), ((4, 4), (False, True, False))):
        preference = Floors(floors, then)
        assert tuple(preference.meets(v) for v in ((10, 0), (4, 4), (0, 10))) == expected
    assert not Floors((4, 4), then).meets((nextafter(4.0, 0.0), 4))


def test_fractional_floor_penalizes_the_size_of_a_shortfall():
    assert Floors((4.2, None), Weights((0, 1))).value((4, 4), PARCEL_ANCHORS) == pytest.approx(-9.8, abs=1e-12)


def test_floor_filter_rejects_an_outcome_of_another_length():
    with pytest.raises(ValueError):
        Floors((0, None), Weights((0, 1))).meets((1,))


def test_aspiration_values_scale_with_the_anchor_ranges():
    preference = Aspirations((10, 10))
    for high, factor in ((10, 1), (20, 0.5)):
        objective = PreferenceObjective(PARCEL_CRITERIA, Anchors((0, 0), (high, high)), preference)
        with closing(three_parcels(objective)) as problem:
            assert problem.initial_score.objective == pytest.approx(-1.1 * factor, abs=1e-12)
            for cell, expected in enumerate((-1.05, -0.66, -1.05)):
                assert problem.score(Plan({("protect", cell)})).objective == pytest.approx(expected * factor, abs=1e-12)


@pytest.mark.parametrize(
    "preference", [Weights((0.3, 0.7)), Aspirations((5, 8)), Floors((2, None), Aspirations((10, 10)))]
)
@pytest.mark.parametrize("outcome", [(5, 6), (6, 5)])
def test_preference_value_rises_with_either_outcome(preference, outcome):
    start = preference.value((5, 5), PARCEL_ANCHORS)
    assert preference.value(outcome, PARCEL_ANCHORS) > start


def test_zero_weight_ignores_an_increase_in_the_first_outcome():
    preference = Weights((0, 1))
    assert preference.value((6, 5), PARCEL_ANCHORS) == preference.value((5, 5), PARCEL_ANCHORS)


@pytest.fixture
def aspiration_problem():
    objective = PreferenceObjective(PARCEL_CRITERIA, PARCEL_ANCHORS, Aspirations((10, 10)))
    with closing(three_parcels(objective)) as problem:
        yield problem


def test_problem_adopts_the_aspiration_reward_scale(aspiration_problem):
    assert aspiration_problem.reward_scale == 1.0


@pytest.fixture
def solver_results(aspiration_problem):
    return {
        "greedy": greedy(aspiration_problem),
        "gain per cost": greedy_gain_per_cost(aspiration_problem, "money"),
        "local search": local_search(aspiration_problem, Plan({("protect", 0)})),
        "local greedy": greedy_local(aspiration_problem),
        "enumeration": enumerate_plans(aspiration_problem),
    }


def test_existing_solvers_choose_the_middle_parcel(solver_results):
    for result in solver_results.values():
        assert result.plan == Plan({("protect", 1)})


def test_rescoring_uses_the_aspiration_value_for_each_method(aspiration_problem, solver_results):
    rows = rescore_plans(aspiration_problem, solver_results)
    assert [row["method"] for row in rows] == list(solver_results)
    for row in rows:
        assert row["objective"] == pytest.approx(-0.66, abs=1e-12)


def test_environment_rewards_the_move_to_the_middle_parcel():
    objective = PreferenceObjective(PARCEL_CRITERIA, PARCEL_ANCHORS, Aspirations((10, 10)))
    with closing(AugurlEnv(three_parcels(objective))) as env:
        env.reset(seed=42)
        _, reward, _, _, _ = env.step(env.actions.index(("protect", 1)))
        assert reward == pytest.approx(0.44, abs=1e-12)
