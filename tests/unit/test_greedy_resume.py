"""A saved greedy choice has everything needed to continue in a fresh problem."""

import json
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from augurl.core import Budget, Plan, Protect, Units
from augurl.evaluate.base import Indicators
from augurl.families.connectivity import Kernel
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.landscape import Restore, connectivity_landscape
from augurl.families.designation.habitat import HabitatEvaluator
from augurl.families.designation.shortfall import ShortfallObjective
from augurl.objective import Objective, Term
from augurl.problem import Problem
from augurl.solve import SingletonScores, greedy_local, score_singletons, state_from_singletons

STONE = ("1001", (1, 2))
TIE = ("000", (0, 2))
FAR = ("11" + "0" * 18 + "1" + "0" * 4, (2, 8, 13, 19))


def problem_for(layout):
    cells, candidates = layout
    habitat = [[int(cell) for cell in cells]]
    landscape = connectivity_landscape(habitat, [[1 if value else 20 for value in habitat[0]]], 1)
    return Problem(
        landscape,
        Units(landscape.shape),
        {"restore": Restore(set(candidates), 1)},
        Budget({"selections": 2}),
        ReferenceEvaluator(Kernel(2, 0.5), min_probability=0.5),
    )


@pytest.mark.parametrize(
    "layout, expected",
    [(STONE, (1, 2)), (TIE, (0, 2)), (FAR, (2, 19))],
    ids=["stepping-stone", "tied-gains", "distant-candidates"],
)
def test_every_completed_prefix_round_trips(layout, expected):
    order = tuple(("restore", unit_id) for unit_id in expected)
    whole = greedy_local(problem_for(layout))
    assert whole.selection_order == order

    def check_prefix(cut):
        saved = []
        partial = greedy_local(problem_for(layout), on_choice=saved.append, should_stop=lambda: len(saved) >= cut)
        assert partial.selection_order == order[:cut]
        assert [state["choices"] for state in saved] == [
            [list(action) for action in order[:length]] for length in range(1, cut + 1)
        ]
        state = saved[-1] if saved else None
        loaded = json.loads(json.dumps(state, allow_nan=False))
        assert loaded == state
        remaining = []
        fresh = problem_for(layout)
        with patch.object(Problem, "score", autospec=True, side_effect=Problem.score) as score:
            resumed = greedy_local(fresh, state=loaded, on_choice=remaining.append)
        assert resumed.replay_evaluations == cut
        assert score.call_count == resumed.evaluations + resumed.replay_evaluations
        assert [snapshot["choices"][-1] for snapshot in remaining] == [list(action) for action in order[cut:]]
        assert resumed.selection_order == order
        assert resumed.score.objective == pytest.approx(whole.score.objective, rel=1e-12, abs=0)

    for cut in range(len(order) + 1):
        check_prefix(cut)


@pytest.mark.parametrize(
    "layout, first", [(STONE, 1), (TIE, 0), (FAR, 2)], ids=["stepping-stone", "tied-gains", "distant-candidates"]
)
def test_singleton_objectives_produce_the_same_first_state_as_live_scores(layout, first):
    problem = problem_for(layout)
    singles = score_singletons(problem)
    saved = []
    whole = greedy_local(problem, singleton_scores=singles, on_choice=saved.append)
    records = [
        {"action": list(action), "objective": value}
        for action, value in reversed(list(zip(singles.actions, singles.objectives, strict=False)))
    ]
    fresh = problem_for(layout)
    with patch.object(Problem, "score", side_effect=AssertionError("unexpected evaluation")):
        state = state_from_singletons(fresh, fresh.initial_score.objective, records)
    assert state == saved[0]
    assert state["choices"] == [["restore", first]]
    assert state["candidates"] == [list(action) for action in singles.actions]
    assert state["gains"] == [value - fresh.initial_score.objective for value in singles.objectives]
    resumed = greedy_local(fresh, state=json.loads(json.dumps(state, allow_nan=False)))
    assert resumed.replay_evaluations == 1
    assert resumed.selection_order == whole.selection_order
    assert resumed.score.objective == pytest.approx(whole.score.objective, rel=1e-12, abs=0)


def test_full_singleton_and_both_replays_agree_on_connectivity_n():
    habitat = np.zeros((1, 75))
    habitat[0, [0, 10, 64, 74]] = 1
    landscape = connectivity_landscape(habitat, np.ones_like(habitat), 8501 / 8192)
    action = ("restore", 40)

    def fresh():
        return Problem(
            landscape,
            Units(landscape.shape),
            {"restore": Restore({40}, 1)},
            Budget({"selections": 1}),
            ReferenceEvaluator(Kernel(2, 0.5), min_probability=0.5),
            Objective(terms=(Term("N"),)),
        )

    problem = fresh()
    full = problem.score(Plan([action]), use_cache=False)
    saved = []
    live = greedy_local(problem, singleton_scores=SingletonScores.from_scores(problem, [full]), on_choice=saved.append)
    assert live.selection_order == (action,)
    assert live.score is full
    assert full.indicators.route == "reference"
    (checkpoint,) = saved
    rows = [{"action": list(action), "objective": full.objective}]
    imported = state_from_singletons(problem, problem.initial_score.objective, rows)
    for state in (checkpoint, imported):
        replay = greedy_local(fresh(), state=json.loads(json.dumps(state, allow_nan=False)))
        assert replay.selection_order == (action,)
        assert replay.replay_evaluations == 1
        assert replay.score.indicators.route == "reference-local"
        assert replay.score.objective == pytest.approx(full.objective, rel=1e-12, abs=0)


class MutableReference:
    def __init__(self, distance):
        self.set_distance(distance)

    def set_distance(self, distance):
        self.active = ReferenceEvaluator(Kernel(distance, 0.5), min_probability=0.5)

    def __getattr__(self, name):
        return getattr(self.active, name)


@pytest.mark.parametrize("source", ["callback", "singleton-rows"])
def test_state_uses_the_active_evaluator_recipe(source):
    def fresh(distance):
        landscape = connectivity_landscape([[1, 1, 0, 0]], [[1] * 4], 1)
        return Problem(
            landscape,
            Units(landscape.shape),
            {"restore": Restore({2, 3}, 1)},
            Budget({"selections": 2}),
            MutableReference(distance),
            Objective(terms=(Term("N"),)),
        )

    changed = fresh(2)
    changed.evaluator.set_distance(3)
    current = fresh(3)
    assert changed.initial_score.objective == pytest.approx(2 + 2 * 0.5 ** (1 / 2))
    assert current.initial_score.objective == pytest.approx(2 + 2 * 0.5 ** (1 / 3))
    expected = greedy_local(current)
    if source == "callback":
        saved = []
        stopped = greedy_local(changed, on_choice=saved.append, should_stop=lambda: bool(saved))
        assert stopped.selection_order == expected.selection_order[:1]
        (state,) = saved
        assert state["empty_objective"] == current.initial_score.objective
    else:
        singles = score_singletons(current)
        rows = [{"action": a, "objective": v} for a, v in zip(singles.actions, singles.objectives, strict=False)]
        with patch.object(Problem, "score", side_effect=AssertionError("scored during singleton import")):
            state = state_from_singletons(changed, current.initial_score.objective, rows)
    loaded = json.loads(json.dumps(state, allow_nan=False))
    assert loaded == state
    for destination in (fresh(3), changed):
        result = greedy_local(destination, state=loaded)
        assert result.replay_evaluations == 1
        assert result.selection_order == expected.selection_order
        assert result.score.objective == expected.score.objective
    foreign = fresh(2)
    with patch.object(Problem, "score", side_effect=AssertionError("scored a different recipe")):
        with pytest.raises(ValueError):
            greedy_local(foreign, state=loaded)


@pytest.mark.parametrize("changed_recipe", [False, True], ids=["prepared", "reconfigured"])
def test_imported_empty_objective_preserves_a_tie_with_a_retained_gain(changed_recipe):
    habitat = [1] + [0] * 14
    if changed_recipe:
        # A remote pair changes the baseline with distance without affecting the two tied gains.
        habitat += [0] * 5 + [1, 1]
    landscape = connectivity_landscape([habitat], [[1] * len(habitat)], 1)
    units = Units(landscape.shape, ids=(0, 1, 2), cells=[4, 5, 13, 8], fractions=[1] * 4, starts=[0, 2, 3, 4])
    problem = Problem(
        landscape,
        units,
        {"restore": Restore({0, 1, 2}, 1)},
        Budget({"selections": 2}),
        MutableReference(1 if changed_recipe else 2),
        Objective(terms=(Term("N"),)),
    )
    if changed_recipe:
        problem.evaluator.set_distance(2)
    current_empty = problem.score(Plan()).objective
    assert (current_empty != problem.initial_score.objective) == changed_recipe
    singles = score_singletons(problem)
    first, retained, refreshed = singles.actions
    assert problem.affected_actions(first, (retained, refreshed)) == (refreshed,)
    live = []
    reference = greedy_local(problem, singleton_scores=singles, on_choice=live.append)
    assert reference.selection_order == (first, retained)

    rows = [
        {"action": action, "objective": value}
        for action, value in zip(singles.actions, singles.objectives, strict=False)
    ]
    with patch.object(Problem, "score", side_effect=AssertionError("scored during singleton import")):
        state = state_from_singletons(problem, current_empty * 1.0000000005, rows)
    resumed = greedy_local(problem, state=json.loads(json.dumps(state, allow_nan=False)))
    assert resumed.selection_order == reference.selection_order
    assert resumed.score.objective == reference.score.objective
    if not changed_recipe:
        assert state == live[0]
        with pytest.raises(ValueError, match="empty objective"):
            state_from_singletons(problem, current_empty * 1.000000005, rows)


def habitat_problem(amounts, features, objective):
    landscape = connectivity_landscape([[1, 1]], [[1, 1]], 1)
    return Problem(
        landscape,
        Units(landscape.shape),
        {"protect": Protect({0, 1})},
        Budget({"selections": 1}),
        HabitatEvaluator(amounts, features),
        objective,
    )


def test_objective_weight_dtype_changes_the_winner_and_invalidates_saved_state():
    def fresh(weight):
        objective = Objective(terms=(Term("habitat:area", weight=weight),))
        return habitat_problem([[1.0], [1.0 + 2**-12]], ("area",), objective)

    narrow = fresh(np.float16(0.5))
    wide = fresh(0.5)
    assert narrow.initial_score.objective == wide.initial_score.objective == 0
    assert score_singletons(wide).objectives == (0.5, 0.5 + 2**-13)
    assert greedy_local(wide).selection_order == (("protect", 1),)
    singles = score_singletons(narrow)
    # NumPy 2 keeps float16 and ties; earlier NumPy promotes this product to float64.
    second = np.float16(0.5) * (1.0 + 2**-12)
    assert singles.objectives == (0.5, second)
    saved = []
    winner = 0 if second == 0.5 else 1
    assert greedy_local(narrow, on_choice=saved.append).selection_order == (("protect", winner),)
    rows = [
        {"action": list(action), "objective": value}
        for action, value in zip(singles.actions, singles.objectives, strict=False)
    ]
    numeric = state_from_singletons(narrow, narrow.initial_score.objective, rows)
    for state in (saved[0], numeric):
        with patch.object(Problem, "score", side_effect=AssertionError("scored a foreign objective")):
            with pytest.raises(ValueError):
                greedy_local(wide, state=json.loads(json.dumps(state, allow_nan=False)))


@pytest.mark.parametrize(
    "weight, balance, habitat, expected, gain",
    [
        (np.float16(60000), "minimise", "maximise", 60000.0, 120000.0),
        (np.longdouble("1e308"), "minimise", "maximise", 1e308, "+overflow"),
        (np.float64(1e308), "maximise", "minimise", -1e308, "-overflow"),
    ],
    ids=["finite-binary64-gain", "positive-overflow", "negative-overflow"],
)
def test_checkpoint_numbers_and_overflow_marks(weight, balance, habitat, expected, gain):
    objective = Objective(
        terms=(
            Term("selections", source="account", weight=weight, direction=balance),
            Term("habitat:area", weight=weight, direction=habitat),
        )
    )

    def fresh():
        return habitat_problem([[1], [1]], ("area",), objective)

    problem = fresh()
    singles = score_singletons(problem)
    live, supplied = [], []
    greedy_local(problem, on_choice=live.append)
    greedy_local(problem, singleton_scores=singles, on_choice=supplied.append)
    rows = [{"action": ["protect", unit], "objective": expected} for unit in (0, 1)]
    numeric = state_from_singletons(problem, -expected, rows)
    for state in (live[0], supplied[0], numeric):
        assert type(state["empty_objective"]) is float
        assert state["empty_objective"] == -expected
        assert all(type(item) is type(gain) for item in state["gains"])
        assert state["gains"] == [gain, gain]
        loaded = json.loads(json.dumps(state, allow_nan=False))
        assert loaded == state
        resumed = greedy_local(fresh(), state=loaded)
        assert resumed.replay_evaluations == 1
        assert resumed.selection_order == (("protect", 0),)
        assert float(resumed.score.objective) == expected


def test_extended_precision_scores_are_compared_at_binary64_precision():
    epsilon = np.finfo(np.longdouble).eps
    objective = Objective(terms=(Term("habitat:base", weight=np.longdouble(1)), Term("habitat:extra", weight=epsilon)))

    problem = habitat_problem([[1, 0], [1, 1]], ("base", "extra"), objective)
    actions = (("protect", 0), ("protect", 1))
    values = (np.longdouble(1), np.longdouble(1) + epsilon)
    # On a wider host the second score rounds to 1.0, so the first action wins.
    winner = max(range(2), key=lambda index: float(values[index]))
    rows = [{"action": action, "objective": value} for action, value in zip(actions, values, strict=False)]
    state = state_from_singletons(problem, problem.initial_score.objective, rows)
    assert state["gains"] == list(map(float, values))
    for kwargs in (
        {},
        {"max_evaluations": 3},
        {"singleton_scores": score_singletons(problem)},
        {"state": json.loads(json.dumps(state, allow_nan=False))},
    ):
        result = greedy_local(problem, **kwargs)
        assert result.selection_order == (actions[winner],)
        assert problem.owns_score(result.score)
        assert result.score.objective == values[winner]


def test_reordered_shortfall_targets_rejected_before_scoring():
    def fresh(order):
        objective = ShortfallObjective(dict.fromkeys(order, 1.0), {"a": np.float16(1), "b": 1.0})
        return habitat_problem([[1.0, 0.5], [1.0, 0.5 + 2**-14]], ("a", "b"), objective)

    source, reordered = fresh(("a", "b")), fresh(("b", "a"))
    assert source.initial_score.objective == reordered.initial_score.objective == -1.0
    saved = []
    greedy_local(source, on_choice=saved.append)
    assert greedy_local(reordered).selection_order == (("protect", 1),)
    state = json.loads(json.dumps(saved[0], allow_nan=False))
    with patch.object(Problem, "score", side_effect=AssertionError("scored a reordered objective")):
        with pytest.raises(ValueError):
            greedy_local(reordered, state=state)


def test_mixed_precision_gains_resume_after_first_choice():
    amounts = (np.float16(1), np.float64(0.5 + 2**-13), np.float32(0.5 + 2**-14))

    class IndependentAmounts:
        name = "independent_amounts"
        provides = ("amount",)

        def prepare(self, problem):
            pass

        def evaluate(self, state):
            total = sum((amounts[i] for i in sorted(state.protected_units)), np.float16(0))
            return Indicators({"amount": total}, {"amount": "area"}, state.domain_area, self.name, 0)

        def affected_actions(self, problem, chosen, remaining):
            return ()

        def close(self):
            pass

    def fresh():
        landscape = connectivity_landscape([[1, 1, 1]], [[1, 1, 1]], 1)
        return Problem(
            landscape,
            Units(landscape.shape),
            {"protect": Protect({0, 1, 2})},
            Budget({"selections": 2}),
            IndependentAmounts(),
            Objective(terms=(Term("amount"),)),
        )

    problem = fresh()
    whole = greedy_local(problem)
    assert whole.selection_order == (("protect", 0), ("protect", 1))
    assert whole.score.objective == 1.5 + 2**-13
    saved = []
    stopped = greedy_local(problem, on_choice=saved.append, should_stop=lambda: bool(saved))
    assert stopped.selection_order == whole.selection_order[:1]
    assert problem.owns_score(stopped.score)
    rows = [{"action": ["protect", i], "objective": amount} for i, amount in enumerate(amounts)]
    imported = state_from_singletons(problem, np.float16(0), rows)
    assert saved == [imported]
    resumed = greedy_local(fresh(), state=json.loads(json.dumps(saved[0], allow_nan=False)))
    assert resumed.replay_evaluations == 1
    assert resumed.selection_order == whole.selection_order
    assert resumed.score.objective == whole.score.objective


def test_singleton_row_must_be_finite_as_binary64():
    problem = problem_for(TIE)
    rows = [{"action": ["restore", 0], "objective": 10**400}, {"action": ["restore", 2], "objective": 0.0}]
    with pytest.raises(ValueError, match="objective"):
        state_from_singletons(problem, problem.initial_score.objective, rows)


def test_nested_frozenset_settings_match_across_instances_and_distinguish_sequences():
    class BandEvaluator(ReferenceEvaluator):
        def __init__(self, bands):
            super().__init__(Kernel(2, 0.5), min_probability=0.5)
            self.bands = bands

        @property
        def settings(self):
            return {**super().settings, "selected_bands": ("grid", self.bands)}

    def fresh(bands):
        return replace(problem_for(FAR), evaluator=BandEvaluator(bands), cache_size=2)

    source = fresh(frozenset([1, 2]))
    singles = score_singletons(source)
    records = [
        {"action": list(action), "objective": value}
        for action, value in zip(singles.actions, singles.objectives, strict=False)
    ]
    saved = []
    whole = greedy_local(source, on_choice=saved.append)
    numeric = state_from_singletons(source, source.initial_score.objective, records)
    assert numeric == saved[0]
    for state in (saved[0], numeric):
        loaded = json.loads(json.dumps(state, allow_nan=False))
        same = fresh(frozenset([2, 1]))
        resumed = greedy_local(same, state=loaded)
        assert resumed.replay_evaluations == 1
        assert resumed.selection_order == whole.selection_order
        assert resumed.score.objective == whole.score.objective
        for changed in (frozenset([1, 3]), (1, 2)):
            foreign = fresh(changed)
            with patch.object(Problem, "score", side_effect=AssertionError("scored foreign settings")):
                with pytest.raises(ValueError):
                    greedy_local(foreign, state=loaded)


def test_swapped_candidate_footprints_are_rejected_before_scoring():
    landscape = connectivity_landscape([[1, 0, 0, 0, 0, 0, 0]], [[1, 20, 20, 20, 20, 20, 20]], 1)

    def polygon_problem(cells):
        units = Units(landscape.shape, ids=(11, 12), cells=cells, fractions=[1, 1], starts=[0, 1, 2])
        return Problem(
            landscape,
            units,
            {"restore": Restore({11, 12}, 1)},
            Budget({"selections": 1}),
            ReferenceEvaluator(Kernel(2, 0.5), min_probability=0.5),
        )

    source = polygon_problem([1, 6])
    swapped = polygon_problem([6, 1])
    assert swapped.initial_score.objective == source.initial_score.objective
    saved = []
    assert greedy_local(source, on_choice=saved.append).selection_order == (("restore", 11),)
    assert greedy_local(swapped).selection_order == (("restore", 12),)
    singles = score_singletons(source)
    records = [
        {"action": list(action), "objective": value}
        for action, value in zip(singles.actions, singles.objectives, strict=False)
    ]
    numeric = state_from_singletons(source, source.initial_score.objective, records)
    for state in (saved[0], numeric):
        with patch.object(Problem, "score", side_effect=AssertionError("scored a foreign footprint")):
            with pytest.raises(ValueError):
                greedy_local(swapped, state=json.loads(json.dumps(state)))


@pytest.mark.parametrize(
    "field, replacement",
    [
        ("candidates", [["restore", i] for i in (2, 8, 13, 24)]),
        ("candidates", [["restore", i] for i in (2, 8, 13)]),
        ("gains", [0.0, 0.0, 0.0]),
        ("gains", [float("inf"), 0.0, 0.0, 0.0]),
        ("gains", ["overflow", 0.0, 0.0, 0.0]),
        ("choices", [["restore", i] for i in (2, 19, 8)]),  # The last exceeds the budget.
    ],
    ids=[
        "foreign-candidate",
        "candidate-count",
        "gain-count",
        "nonfinite-gain",
        "unknown-gain-token",
        "illegal-later-choice",
    ],
)
def test_invalid_saved_state_is_rejected_before_the_first_score(field, replacement):
    saved = []
    greedy_local(problem_for(FAR), on_choice=saved.append)
    state = {**saved[-1], field: replacement}
    fresh = problem_for(FAR)
    with patch.object(Problem, "score", side_effect=AssertionError("scored an invalid state")):
        with pytest.raises(ValueError):
            greedy_local(fresh, state=state)


@pytest.mark.parametrize("ids", [(0,), (0, 1), (0, 0)], ids=["missing", "foreign", "repeated"])
def test_singleton_records_must_identify_each_candidate_once(ids):
    fresh = problem_for(TIE)
    records = [{"action": ["restore", unit_id], "objective": 1.0} for unit_id in ids]
    with patch.object(Problem, "score", side_effect=AssertionError("unexpected evaluation")):
        with pytest.raises(ValueError):
            state_from_singletons(fresh, fresh.initial_score.objective, records)


def test_every_score_can_be_stopped_without_publishing_a_partial_scan():
    # This case has dirty, retained and equal-gain candidates, including checking calls.
    snapshots = []
    reference = greedy_local(problem_for(FAR), on_choice=snapshots.append, check_gains=True)
    assert reference.check_evaluations > 0

    def stop_after(score, allowed):
        return lambda: score.call_count >= allowed

    for original in (None, snapshots[-1]):
        fresh = problem_for(FAR)
        with patch.object(Problem, "score", autospec=True, side_effect=Problem.score) as score:
            full = greedy_local(fresh, state=deepcopy(original), check_gains=True)
        count = score.call_count
        assert count == full.evaluations + full.replay_evaluations + full.check_evaluations
        for allowed in range(count):
            fresh = problem_for(FAR)
            saved = []
            with patch.object(Problem, "score", autospec=True, side_effect=Problem.score) as score:
                stopped = greedy_local(
                    fresh,
                    state=deepcopy(original),
                    check_gains=True,
                    on_choice=saved.append,
                    should_stop=stop_after(score, allowed),
                )
                assert score.call_count == allowed
                assert allowed == stopped.evaluations + stopped.replay_evaluations + stopped.check_evaluations
            if original is None:
                assert stopped.selection_order == reference.selection_order[: len(saved)]
            else:
                assert not saved
                assert stopped.selection_order == reference.selection_order[: stopped.replay_evaluations]
            assert stopped.plan == Plan(stopped.selection_order)
