"""Producer ownership, record provenance and scoring routes in a joint problem."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from augurl.core import Budget, Plan, Protect, Units
from augurl.evaluate import Indicators, base
from augurl.families.connectivity.landscape import connectivity_landscape
from augurl.families.designation.habitat import HabitatEvaluator
from augurl.objective import Objective, Term
from augurl.problem import Problem
from augurl.solve import greedy, greedy_local, score_singletons


class RecordingProducer:
    def __init__(self, name, factor, lifecycle):
        self.name = name
        self.provides = (f"{name}_value",)
        self.settings = {"factor": factor}
        self.lifecycle = lifecycle
        self.full_plans = []

    def prepare(self, problem):
        self.lifecycle.append(("prepare", self.name))

    def close(self):
        self.lifecycle.append(("close", self.name))

    def reading(self, state, route):
        factor = self.settings["factor"]
        (signal,) = self.provides
        return Indicators(
            {signal: factor * (1 + sum(state.protected_units))},
            {signal: "count"},
            state.domain_area,
            f"{self.name}/{route}",
            seconds=factor / 2,
            settings={"applied_factor": factor},
        )

    def evaluate(self, state):
        self.full_plans.append(state.protected_units)
        return self.reading(state, "full")

    def evaluate_addition(self, before, previous, after):
        return self.reading(after, "update")

    def affected_actions(self, problem, chosen, remaining):
        return ()


@pytest.fixture
def producers():
    lifecycle = []
    return (RecordingProducer("alpha", 2, lifecycle), RecordingProducer("beta", 3, lifecycle))


ONE_SIGNAL = Objective(terms=(Term("alpha_value"),))
BOTH_SIGNALS = Objective(terms=(Term("beta_value"), Term("alpha_value")))


def make_problem(evaluators, *, cache_size=0, objective=ONE_SIGNAL, selections=2):
    landscape = connectivity_landscape([[1, 1, 1]], [[1, 1, 1]], 1)
    units = Units(landscape.shape, ids=(1, 2, 3))
    return Problem(
        landscape,
        units,
        {"protect": Protect(set(units.ids))},
        Budget({"selections": selections}),
        evaluators,
        objective=objective,
        cache_size=cache_size,
    )


def test_prepare_order_and_single_close(producers):
    first, second = producers
    problem = make_problem([second, first])
    assert first.lifecycle == [("prepare", "beta"), ("prepare", "alpha")]
    problem.close()
    problem.close()
    assert sorted(first.lifecycle[2:]) == [("close", "alpha"), ("close", "beta")]


def test_repreparing_a_group_does_not_duplicate_its_closers(producers):
    first, _ = producers
    original = make_problem(producers)
    replacement = replace(original, cache_size=1)
    replacement.close()
    original.close()
    assert sorted(name for event, name in first.lifecycle if event == "close") == ["alpha", "beta"]


@pytest.mark.parametrize(
    "attribute, value, diagnostic",
    [
        ("name", "alpha", "alpha"),
        ("provides", ("alpha_value",), "alpha_value"),
        ("name", None, "name"),
        ("name", "", "name"),
    ],
    ids=["duplicate-name", "duplicate-signal", "missing-name", "empty-name"],
)
def test_invalid_declarations_fail_before_any_prepare(producers, attribute, value, diagnostic):
    first, second = producers
    if value is None:
        delattr(second, attribute)
    else:
        setattr(second, attribute, value)
    with pytest.raises(ValueError, match=diagnostic):
        make_problem(producers)
    assert first.lifecycle == []


def test_empty_sequence_is_refused():
    account_only = Objective(terms=(Term("selections", source="account"),))
    with pytest.raises(ValueError):
        make_problem([], objective=account_only)


def test_two_named_amount_tables_keep_their_distinct_signals():
    class Wetlands(HabitatEvaluator):
        name = "wetlands"

    forest = HabitatEvaluator([[1], [2], [3]], ("forest",))
    marsh = Wetlands([[4], [5], [6]], ("marsh",))
    objective = Objective(terms=(Term("habitat:forest"), Term("habitat:marsh")))
    problem = make_problem([forest, marsh], objective=objective)
    score = problem.score(Plan({("protect", 1)}))
    assert score.objective == 5
    assert score.indicators.by_producer["habitat"].values == {"habitat:forest": 1}
    assert score.indicators.by_producer["wetlands"].values == {"habitat:marsh": 4}


def test_joint_family_check_uses_its_own_producers_metadata(producers, monkeypatch):
    monkeypatch.setattr(base, "_signal_families", base._signal_families.copy())

    def validate_alpha(record):
        if record.route != "alpha/full" or record.settings["applied_factor"] != 2:
            raise ValueError("alpha requires its own measurement settings")

    base.register_signal_family(("alpha_value",), validate_alpha)
    problem = make_problem(producers)
    assert problem.initial_score.indicators.values == {"alpha_value": 2, "beta_value": 3}
    problem.close()


@pytest.mark.parametrize("stage", ["prepare", "evaluate"])
def test_construction_failure_keeps_all_producers_with_the_caller(producers, stage):
    first, second = producers
    third = RecordingProducer("gamma", 4, first.lifecycle)
    failure = RuntimeError(f"beta cannot {stage}")

    def fail(_):
        raise failure

    setattr(second, stage, fail)
    with pytest.raises(RuntimeError) as error:
        make_problem([first, second, third])
    assert error.value is failure
    assert all(event != "close" for event, _ in first.lifecycle)
    if stage == "prepare":
        assert first.lifecycle == [("prepare", "alpha")]
    for producer in (first, second, third):
        producer.close()
    assert first.lifecycle[-3:] == [("close", "alpha"), ("close", "beta"), ("close", "gamma")]


def test_score_keeps_each_producers_own_full_measurement(producers):
    problem = make_problem(producers, objective=BOTH_SIGNALS)
    score = problem.score(Plan({("protect", 1)}), previous=problem.initial_score)
    assert score.objective == 10
    assert score.indicators.values == {"alpha_value": 4, "beta_value": 6}
    records = score.indicators.by_producer
    assert set(records) == {"alpha", "beta"}
    for name, factor in (("alpha", 2), ("beta", 3)):
        record = records[name]
        assert record.values == {f"{name}_value": 2 * factor}
        assert record.route == f"{name}/full"
        assert record.seconds == factor / 2
        assert record.settings == {"applied_factor": factor}


@pytest.mark.parametrize(
    "defect, diagnostic",
    [
        ("domain area", "domain area"),
        ("missing signal", "beta_value"),
    ],
)
def test_each_producer_must_supply_valid_measurements(producers, defect, diagnostic):
    _, second = producers

    def invalid_measurement(state):
        record = second.reading(state, "full")
        if defect == "domain area":
            return replace(record, domain_area=state.domain_area + 1)
        return replace(record, values={}, units={})

    second.evaluate = invalid_measurement
    with pytest.raises(ValueError, match=diagnostic):
        make_problem(producers)


def test_joint_cache_depends_on_second_producers_settings(producers):
    first, second = producers
    problem = make_problem(producers, cache_size=3, objective=BOTH_SIGNALS)
    plan = Plan({("protect", 2)})
    initial = problem.score(plan)
    assert initial.objective == 15
    assert problem.score(plan).objective == 15
    assert first.full_plans == second.full_plans == [frozenset(), frozenset({2})]

    second.settings["factor"] = 5
    changed = problem.score(plan)
    assert changed.objective == 21
    assert initial.indicators.by_producer["beta"].settings == {"applied_factor": 3}
    assert changed.indicators.by_producer["beta"].settings == {"applied_factor": 5}
    assert problem.score(plan).objective == 21
    assert first.full_plans == second.full_plans == [frozenset(), frozenset({2}), frozenset({2})]


def test_cache_requires_settings_from_every_producer(producers):
    first, second = producers
    unconfigured = SimpleNamespace(
        name=second.name, provides=second.provides, prepare=second.prepare, evaluate=second.evaluate, close=second.close
    )
    uncached = make_problem([first, unconfigured])
    assert uncached.initial_score.indicators.values["beta_value"] == 3
    uncached.close()
    with pytest.raises(ValueError, match="^a cached evaluator must expose a settings mapping$"):
        make_problem([first, unconfigured], cache_size=1)


def test_uncached_singletons_track_the_settings_each_producer_exposes(producers):
    first, second = producers
    unconfigured = SimpleNamespace(
        name=second.name, provides=second.provides, prepare=second.prepare, evaluate=second.evaluate, close=second.close
    )
    first.settings["favorite"] = 1

    def evaluate(state):
        value = int(first.settings["favorite"] in state.protected_units)
        return replace(first.reading(state, "full"), values={"alpha_value": value})

    first.evaluate = evaluate
    problem = make_problem([unconfigured, first], selections=1)
    scores = score_singletons(problem)
    assert greedy_local(problem, singleton_scores=scores).selection_order == (("protect", 1),)
    first.settings["favorite"] = 3
    assert not problem.owns_score(problem.initial_score)
    with pytest.raises(ValueError, match="singleton scores must match this problem, settings"):
        greedy_local(problem, singleton_scores=scores)
    local = greedy_local(problem, singleton_scores=score_singletons(problem))
    ordinary = greedy(problem)
    assert local.plan == ordinary.plan == Plan({("protect", 3)})
    assert local.score.objective == ordinary.score.objective == 1


def test_joint_problem_refreshes_all_remaining_gains_with_full_evaluations(producers):
    problem = make_problem(producers)
    remaining = (("protect", 2), ("protect", 1))
    assert problem.affected_actions(("protect", 3), remaining) == remaining
    result = greedy_local(problem)
    assert result.selection_order == (("protect", 3), ("protect", 2))
    # Initial and solver baselines, all three singletons, then both remaining choices.
    expected = [(), (), (1,), (2,), (3,), (1, 3), (2, 3)]
    for producer in producers:
        assert sorted(tuple(sorted(units)) for units in producer.full_plans) == sorted(expected)


@pytest.mark.parametrize("as_sequence", [False, True], ids=["standalone", "sequence-of-one"])
def test_one_producer_keeps_its_records_cache_and_shortcuts(producers, as_sequence):
    first, _ = producers
    problem = make_problem([first] if as_sequence else first, cache_size=2)
    baseline = problem.initial_score
    assert baseline.indicators == first.reading(baseline.state, "full")
    plan = Plan({("protect", 1)})
    score = problem.score(plan, previous=baseline)
    assert score.indicators == first.reading(score.state, "update")
    assert score.objective == 4
    assert problem.score(plan).indicators == score.indicators
    assert first.full_plans == [frozenset()]
    assert problem.affected_actions(("protect", 1), (("protect", 2),)) == ()
