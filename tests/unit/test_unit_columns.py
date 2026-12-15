"""Observations of the current plan and the last evaluation."""

from dataclasses import FrozenInstanceError, replace
from weakref import ref

import numpy as np
import pytest
from ray import cloudpickle

from augurl.families.connectivity.features import RestorationFeatures
from augurl.families.designation.features import designation_features, designation_plan_features
from augurl.families.designation.habitat import HabitatEvaluator
from augurl.families.designation.problem import designation_problem
from augurl.families.designation.shortfall import ShortfallObjective
from augurl.rl.env import AugurlEnv
from augurl.rl.named import Columns, PlanView, UnitFeatures


def _reserves():
    return designation_problem(
        [[2, 0, 5], [8, 0, 4], [6, 0, 3], [0, 10, 2], [4, 2, 1]],
        [1, 1, 1, 1, 0],
        {"wood": 10, "fen": 10, "other": 0},
        {"wood": 1, "fen": 1, "other": 99},
        2,
        initially_protected=[0],
        excluded=[4],
    )


@pytest.mark.parametrize("features", [designation_features, designation_plan_features])
@pytest.mark.parametrize("scoring", ["every_step", "end_only"])
def test_designation_between_rewards(features, scoring, monkeypatch):
    problem = _reserves()
    calls = []
    evaluate = HabitatEvaluator.evaluate

    def counted(self, state):
        calls.append(state.protected_units)
        return evaluate(self, state)

    monkeypatch.setattr(HabitatEvaluator, "evaluate", counted)
    env = AugurlEnv(problem, feature_function=features, scoring=scoring)
    try:
        initial, _ = env.reset()
        np.testing.assert_array_equal(initial["action_mask"], [0, 1, 1, 1, 0])
        np.testing.assert_array_equal(initial["unit_valid_mask"], [1] * 5)
        np.testing.assert_array_equal(initial["global"], [0.8, 1, 0, 1, 0.2])
        np.testing.assert_allclose(
            initial["units"],
            [
                [1, 0, 0.5, 0, 0, 0.2, 0, 0, 0, 0, 0],
                [0, 1, 0.5, 0.4, 0.16, 0.8, 0, 0, 0.8, 0, 0],
                [0, 1, 0.5, 0.3, 0.12, 0.6, 0, 0, 0.6, 0, 0],
                [0, 1, 0.5, 0.5, 0.2, 0, 1, 0, 0, 1, 0],
                [0, 0, 0, 0.3, 0.3, 0.4, 0.2, 0, 0.4, 0.2, 0],
            ],
        )
        assert calls == []
        middle, reward, done, _, _ = env.step(1)
        assert not done
        every = scoring == "every_step"
        assert reward == pytest.approx(0.4 if every else 0)
        assert len(calls) == env.episode_score_requests == int(every)
        np.testing.assert_array_equal(middle["action_mask"], [0, 0, 1, 1, 0])
        stale = features is designation_features and not every
        np.testing.assert_array_equal(middle["global"], [0.8 if stale else 0, 1, 0, 0.5, 0.4])
        expected = initial["units"].copy()
        expected[1, :2] = [1, 0]
        expected[1, [3, 4, 8]] = 0
        if not stale:
            expected[2, [3, 4, 8]] = 0
            expected[4, [3, 4, 8]] = [0.1, 0.1, 0]
        np.testing.assert_array_equal(middle["units"], expected)
        assert middle["units"][2, 3] == (0.3 if stale else 0)
        assert middle["units"][3, 3] == 0.5
        if every:
            for a, b in zip(
                designation_features(problem, env.score), designation_plan_features(problem, env.score), strict=True
            ):
                np.testing.assert_array_equal(a, b)
        final, reward, done, _, _ = env.step(3)
        assert done
        assert reward == pytest.approx(0.5 if every else 0.9)
        np.testing.assert_array_equal(final["global"], [0, 0, 0, 0, 0.6])
        np.testing.assert_array_equal(final["action_mask"], [0] * 5)
        np.testing.assert_array_equal(final["units"][:, 0], [1, 1, 0, 1, 0])
        np.testing.assert_array_equal(final["units"][:, [1, 3, 4, 8, 9, 10]], 0)
        for function in (designation_features, designation_plan_features):
            rows, glob = function(problem, env.score)
            np.testing.assert_array_equal(rows, final["units"])
            np.testing.assert_array_equal(glob, final["global"])
        assert len(calls) == env.episode_score_requests == (2 if every else 1)
    finally:
        env.close()


def test_current_amounts_count_reserve_once_and_allow_free_units_without_budget():
    problem = designation_problem([[2], [6], [3]], [1, 0, 2], {"a": 10}, {"a": 1}, 0, initially_protected=[0])
    score = problem.initial_score
    state = replace(score.state, protected_units=frozenset({0}))
    rows, glob = designation_plan_features(problem, replace(score, state=state))
    np.testing.assert_array_equal(glob, [0.8, 0, 1 / 3])
    np.testing.assert_array_equal(
        rows, [[1, 0, 1, 0, 0, 0.2, 0], [0, 1, 0, 0.6, 0.6, 0.6, 0.6], [0, 0, 2, 0.3, 0, 0.3, 0.3]]
    )
    with pytest.raises(ValueError, match="missing"):
        designation_plan_features(problem, replace(score, state=replace(state, protected_units=frozenset({9}))))
    with pytest.raises(RuntimeError, match="prepare"):
        HabitatEvaluator([[1]], ("a",)).evaluate(state)
    problem.close()


def test_current_amounts_refuse_overflow_before_clipping():
    problem = designation_problem([[1e308], [1e308]], [1, 1], {"a": 1}, {"a": 1}, 1, initially_protected=[0])
    score = problem.initial_score
    plan = problem.apply(score.plan, ("protect", 1))
    with pytest.raises(ValueError, match="finite"):
        designation_plan_features(problem, replace(score, plan=plan, state=problem.render(plan)))
    problem.close()


class _OtherEvaluator(HabitatEvaluator):
    def _protected_amounts(self, state):
        pytest.fail("the habitat sum dispatched to a subclass method")

    def evaluate(self, state):
        indicators = super().evaluate(state)
        return replace(indicators, values={name: value / 2 for name, value in indicators.values.items()})


class _OtherObjective(ShortfallObjective):
    pass


@pytest.mark.parametrize("custom", ["evaluator", "objective"])
def test_current_amounts_require_the_standard_formula(custom):
    base = _reserves()
    if custom == "evaluator":
        ev = base.evaluator
        problem = replace(base, evaluator=_OtherEvaluator(ev.amounts, ev.features, ev.initially_protected))
    else:
        problem = replace(base, objective=_OtherObjective(base.objective.targets, base.objective.weights))
    _, glob = designation_features(problem, problem.initial_score)
    assert glob[0] == (0.9 if custom == "evaluator" else 0.8)
    with pytest.raises(ValueError, match="HabitatEvaluator and ShortfallObjective without subclasses"):
        designation_plan_features(problem, problem.initial_score)
    problem.close()
    base.close()


@pytest.mark.parametrize("base", [designation_features, designation_plan_features])
@pytest.mark.parametrize("scoring", ["every_step", "end_only"])
def test_graph_and_remaining_choices_before_padding(base, scoring):
    neighbours = {0: (1, 2), 1: (0, 3), 2: (0,), 3: (1,), 4: ()}
    views = []

    def degree(problem):
        return [(i, len(neighbours[i])) for i in reversed(problem.units.ids)]

    def protected(view):
        assert isinstance(view, PlanView)
        views.append(view)
        return view.ids, np.array([view.selected[list(neighbours[i])].sum() for i in view.ids])

    problem = _reserves()
    features = UnitFeatures(
        problem,
        base,
        static=[("degree", degree)],
        per_step=[("protected", protected)],
        global_values=[("choices", lambda view: view.available.sum())],
        definition="links_v1",
    )
    assert features.columns.units == (
        "selected",
        "available",
        "relative_cost",
        "gain",
        "efficiency",
        "amount:wood",
        "amount:fen",
        "amount:other",
        "contribution:wood",
        "contribution:fen",
        "contribution:other",
        "degree",
        "protected",
    )
    assert features.columns.globals == (
        "shortfall:wood",
        "shortfall:fen",
        "shortfall:other",
        "remaining:money",
        "selected_fraction",
        "choices",
    )
    assert not views
    env = AugurlEnv(problem, feature_function=features, max_units=7, scoring=scoring)
    try:
        for action, expected, choices, money in [(None, [0, 1, 1, 0, 0], 3, 2), (1, [1, 1, 1, 1, 0], 2, 1)]:
            observation = env.reset()[0] if action is None else env.step(action)[0]
            rows, glob = base(problem, env.score)
            view = views[-1]
            assert view.ids is problem.units.ids
            assert view.balances == (("money", money),)
            assert view.selected.dtype == view.available.dtype == bool
            np.testing.assert_array_equal(view.selected, rows[:, 0])
            np.testing.assert_array_equal(view.available, rows[:, 1])
            with pytest.raises(FrozenInstanceError):
                view.ids = ()
            for flags in (view.selected, view.available):
                with pytest.raises(ValueError):
                    flags[0] = False
            assert observation["units"].dtype == observation["global"].dtype == np.float64
            np.testing.assert_array_equal(observation["units"][:5, :-2], rows)
            np.testing.assert_array_equal(observation["units"][:5, -2], [2, 2, 1, 1, 0])
            np.testing.assert_array_equal(observation["units"][:5, -1], expected)
            np.testing.assert_array_equal(observation["units"][5:], 0)
            np.testing.assert_array_equal(observation["global"], [*glob, choices])
            np.testing.assert_array_equal(observation["action_mask"], [*view.available, 0, 0])
            np.testing.assert_array_equal(observation["unit_valid_mask"], [1, 1, 1, 1, 1, 0, 0])
            assert env.episode_score_requests == int(action is not None and scoring == "every_step")
    finally:
        env.close()


def test_column_identity_includes_preset_static_boundary_and_definition():
    problem = _reserves()
    item = [("site", lambda _: None)]
    features = UnitFeatures(problem, designation_features, static=item, definition="v1")
    assert isinstance(features.columns, Columns)
    with pytest.raises(FrozenInstanceError):
        features.columns.units = ()
    for base, settings in [
        (designation_plan_features, dict(static=item, definition="v1")),
        (designation_features, dict(per_step=item, definition="v1")),
        (designation_features, dict(static=item, definition="v2")),
    ]:
        other = UnitFeatures(problem, base, **settings)
        assert other.columns.units == features.columns.units
        assert other.columns.globals == features.columns.globals
        assert other.columns.recipe != features.columns.recipe
    for invalid in [RestorationFeatures(), lambda p, s: designation_features(p, s)]:
        with pytest.raises(ValueError):
            UnitFeatures(problem, invalid)
    key = ref(problem)
    problem.close()
    del problem
    assert key() is None


def _targets(order):
    return designation_problem([[4, 3], [2, 8]], [1, 2], dict.fromkeys(order, 9), dict.fromkeys(order, 1), 3)


@pytest.mark.parametrize("transport", [False, True])
def test_target_order_checked_at_worker_start_and_generated_reset(transport):
    reference = _targets(("z", "a"))
    features = UnitFeatures(reference, designation_plan_features)
    assert features.columns.globals[:2] == ("shortfall:z", "shortfall:a")
    if transport:
        features = cloudpickle.loads(cloudpickle.dumps(features))
    with pytest.raises(ValueError, match="columns"):
        AugurlEnv(scenario_ids=[1], scenario_factory=lambda _: _targets(("a", "z")), feature_function=features)
    env = AugurlEnv(
        scenario_ids=[0, 1, 2],
        scenario_factory=lambda i: _targets(("a", "z")) if i == 1 else _targets(("z", "a")),
        feature_function=features,
    )
    try:
        before, _ = env.reset(options={"scenario_id": 0})
        original = env.problem
        with pytest.raises(ValueError, match="columns"):
            env.reset(options={"scenario_id": 1})
        assert env.problem is original
        assert env.problem_id == 0
        assert env.problems == {0: original}
        np.testing.assert_array_equal(env.observation()["units"], before["units"])
        env.reset(options={"scenario_id": 2})
        assert env.problem_id == 2
        changed = designation_problem([[5, 6]], [2], {"z": 10, "a": 8}, {"z": 1, "a": 2}, 4)
        rows, _ = features(changed, changed.initial_score)
        np.testing.assert_array_equal(rows[0, 5:7], [0.5, 0.75])
        changed.close()
    finally:
        env.close()
        reference.close()


def test_static_columns_retry_together_and_rebuild_after_transport():
    problem = _reserves()
    calls = []

    def first(p):
        calls.append("first")
        return [(i, len(calls)) for i in p.units.ids]

    def second(p):
        calls.append("second")
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return [(i, 0) for i in p.units.ids]

    features = UnitFeatures(problem, designation_features, static=[("v", first), ("zero", second)], definition="v1")
    assert not calls
    with pytest.raises(RuntimeError, match="interrupted"):
        features(problem, problem.initial_score)
    rows, _ = features(problem, problem.initial_score)
    np.testing.assert_array_equal(rows[:, -2], 3)
    np.testing.assert_array_equal(rows[:, -1], 0)
    rows[:, -2:] = -1
    other = _reserves()
    np.testing.assert_array_equal(features(other, other.initial_score)[0][:, -2], 5)
    np.testing.assert_array_equal(features(problem, problem.initial_score)[0][:, -2], 3)
    assert calls == ["first", "second"] * 3
    factory, worker = cloudpickle.loads(cloudpickle.dumps((lambda: problem, features)))
    copied = factory()
    for _ in range(2):
        np.testing.assert_array_equal(worker(copied, copied.initial_score)[0][:, -2], 7)
    key = ref(other)
    other.close()
    del other
    assert key() is None
    problem.close()
    copied.close()


def test_step_functions_can_reuse_the_same_array():
    problem = _reserves()
    scratch = np.zeros(5)

    def selected(view):
        scratch[:] = view.selected
        return tuple(map(np.int64, view.ids)), scratch

    def available(view):
        scratch[:] = view.available
        return view.ids, scratch

    features = UnitFeatures(
        problem, designation_features, per_step=[("s", selected), ("a", available)], definition="v1"
    )
    rows, _ = features(problem, problem.initial_score)
    scratch.fill(42)
    np.testing.assert_array_equal(rows[:, -2:], rows[:, :2])
    problem.close()


def test_addition_names_order_and_version():
    problem = _reserves()
    pair = ("x", sum)
    for group in ("static", "per_step", "global_values"):
        for bad in [{pair}, {"x": sum}, "x", (pair, ("y", 42)), [{"x", sum}]]:
            with pytest.raises(ValueError):
                UnitFeatures(problem, designation_features, **{group: bad}, definition="v1")
        for definition in ["", " ", " v1", "v1\n", None, 1]:
            with pytest.raises(ValueError, match="definition"):
                UnitFeatures(problem, designation_features, **{group: [pair]}, definition=definition)
        for name in [
            "",
            "é",
            "aé",
            "_x",
            "2x",
            "x ",
            "a-b",
            "Unit_ID",
            "iD",
            "Candidate_",
            "action_MASK",
            "unit_valid_mask",
            "selected_fraction" if group == "global_values" else "GAIN",
        ]:
            with pytest.raises(ValueError, match="name"):
                UnitFeatures(problem, designation_features, **{group: [(name, sum)]}, definition="v1")
        with pytest.raises(ValueError, match="duplicate"):
            UnitFeatures(problem, designation_features, **{group: [pair, ("X", sum)]}, definition="v1")
    with pytest.raises(ValueError, match="duplicate"):
        UnitFeatures(problem, designation_features, static=[pair], per_step=[("X", sum)], definition="v1")
    problem.close()


def test_static_ids_cover_all_real_units_once():
    problem = _reserves()
    for ids in [
        (0, 1, 2, 3),
        (0, 1, 2, 3, 4, 4),
        (0, 1, 2, 3, 5),
        (False, 1, 2, 3, 4),
        (0, 1, 2, 3, 4.0),
        (0, 1, 2, 3, -1),
        (0, 1, 2, 3, np.timedelta64(4, "D")),
    ]:
        features = UnitFeatures(
            problem,
            designation_features,
            static=[("x", lambda p, ids=ids: [(i, 1) for i in ids])],
            definition="v1",
        )
        with pytest.raises(ValueError):
            features(problem, problem.initial_score)
    problem.close()


@pytest.mark.parametrize("group", ["static", "global_values"])
def test_scalar_measurements_are_finite_real_numbers(group):
    problem = _reserves()
    for value in [False, np.bool_(True), "3", 1j, None, np.nan, -np.inf, np.timedelta64(2, "D"), np.ma.masked, 10**400]:

        def measure(_, value=value):
            return [(i, value if i == 4 else 0) for i in range(5)] if group == "static" else value

        features = UnitFeatures(problem, designation_features, **{group: [("x", measure)]}, definition="v1")
        with pytest.raises(ValueError, match="finite"):
            features(problem, problem.initial_score)
    problem.close()


def test_step_ids_width_type_and_mask_checked_on_each_call():
    problem = _reserves()
    ids = problem.units.ids
    good = np.zeros(5)
    results = [(ids, good)]
    features = UnitFeatures(problem, designation_features, per_step=[("x", lambda v: results[0])], definition="v1")
    features(problem, problem.initial_score)
    invalid = [
        np.zeros(4),
        np.zeros(6),
        good[:, None],
        good.tolist(),
        good.astype(bool),
        good.astype(str),
        good.astype(complex),
        good.astype("timedelta64[D]"),
        np.array([1, 2, 3, 4, np.inf]),
        np.array([1, 2, 3, 4, np.nan]),
        np.ma.array(good, mask=[0, 0, 0, 0, 1]),
    ]
    orders = [ids[::-1], list(ids), (False, 1, 2, 3, 4), (*ids[:-1], 4.0)]
    for result in [good, *((order, good) for order in orders), *((ids, array) for array in invalid)]:
        results[0] = result
        with pytest.raises(ValueError):
            features(problem, problem.initial_score)
    problem.close()
