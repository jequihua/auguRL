"""Greedy with retained marginal gains, without a diminishing-returns assumption."""

import math
from dataclasses import dataclass
from numbers import Real
from time import perf_counter

from augurl.core import Plan
from augurl.core.units import as_id
from augurl.evaluate.combined import producer_settings
from augurl.problem import Problem, Score

from ._greedy_identity import problem_sha256
from .baselines import Search, SolveResult


@dataclass(frozen=True, init=False)
class SingletonScores:
    """Problem-bound scalar scores and the winning singleton's rendered score.

    Construct with ``from_scores(problem, scores)``; scores may be a generator
    and may arrive in any order. Only one full Score is retained. Each score
    must be an unmodified score issued by this problem under current settings.
    """

    actions: tuple
    objectives: tuple[float, ...]
    _problem: Problem
    _settings: object
    _best: Score | None

    @classmethod
    def from_scores(cls, problem, scores):
        actions = tuple(sorted(problem.available_actions(Plan())))
        values = {}
        best = None
        best_action = None
        for score in scores:
            if not problem.owns_score(score):
                raise ValueError("singleton scores must belong to this problem and its current settings")
            if len(score.plan.choices) != 1:
                raise ValueError("singleton scores must each contain one candidate")
            (action,) = score.plan.choices
            if action not in actions or action in values:
                raise ValueError("singleton scores must contain every candidate exactly once")
            value = values[action] = _number(score.objective)
            if (
                best_action is None
                or value > values[best_action]
                or (value == values[best_action] and action < best_action)
            ):
                best = score
                best_action = action
        if len(values) != len(actions):
            raise ValueError("singleton scores have the wrong candidate count")
        result = object.__new__(cls)
        for name, value in (
            ("actions", actions),
            ("objectives", tuple(values[a] for a in actions)),
            ("_problem", problem),
            ("_settings", _settings(problem)),
            ("_best", best),
        ):
            object.__setattr__(result, name, value)
        return result


def _settings(problem):
    settings = producer_settings(problem.evaluator)
    return dict(settings) if settings is not None else None


def score_singletons(problem: Problem) -> SingletonScores:
    """Score each initially available candidate once, retaining no raster per candidate."""
    return SingletonScores.from_scores(
        problem,
        (
            problem.score(problem.apply(Plan(), action), previous=problem.initial_score)
            for action in sorted(problem.available_actions(Plan()))
        ),
    )


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("expected a finite numeric objective or gain in the 64-bit float range")
    try:
        value = float(value)
    except OverflowError as error:
        raise ValueError("objective or gain exceeds the finite 64-bit float range") from error
    if not math.isfinite(value):
        raise ValueError("expected a finite objective or gain in the 64-bit float range")
    return value


_OVERFLOW = {"+overflow": math.inf, "-overflow": -math.inf}


def _pack_gain(gain):
    if math.isinf(gain):
        return "+overflow" if gain > 0 else "-overflow"
    return gain


def _unpack_gain(value):
    if isinstance(value, str) and value in _OVERFLOW:
        return _OVERFLOW[value]
    return _number(value)


def _action(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2 or not isinstance(value[0], str):
        raise ValueError("expected an action with an intervention name and integer unit ID")
    return str(value[0]), as_id(value[1])


def _snapshot(candidates, order, gains, empty_objective, identity):
    return {
        "candidates": [list(_action(a)) for a in candidates],
        "choices": [list(_action(a)) for a in order],
        "gains": [_pack_gain(gains[a]) for a in candidates],
        "empty_objective": empty_objective,
        "problem_sha256": identity,
    }


def _current_initial_value(problem):
    initial = problem.initial_score
    return _number(initial.objective) if problem.owns_score(initial) else None


def _validate_empty(value, baseline):
    value = _number(value)
    if baseline is None:
        return value
    if not math.isclose(value, baseline, rel_tol=1e-9):
        raise ValueError("empty objective differs from the current problem")
    return baseline


def _singleton_step(candidates, objectives, baseline):
    order = (max(candidates, key=objectives.__getitem__),) if candidates else ()
    gains = {action: value - baseline for action, value in objectives.items()}
    return order, gains


def state_from_singletons(problem: Problem, empty_objective: float, scores) -> dict:
    """Build the first-choice state from rows containing an action and its objective.

    Rows can arrive in any order, including the JSON records saved by a study.
    Supply scores from the same problem and recipe used for continuation.
    Gains use the active recipe's empty objective. If the evaluator settings
    changed since problem construction, the state also keeps the singleton
    objectives so replay can use its ordinary empty score as the baseline.
    The constructor requests no scores.

    Replay gives the same choices in order and the same objective to 1e-12
    relative when each score was made from the preceding plan, as it is in
    the search. For singleton rows, score_singletons does this when evaluator
    settings have stayed the same since problem construction. Rows from full
    evaluations or made after a settings change can differ from replay in the
    last digits of the indicators. This can change a tie or amplify relative
    error in an objective that subtracts nearly equal values.
    """
    baseline = _current_initial_value(problem)
    empty_objective = _validate_empty(empty_objective, baseline)
    candidates = tuple(sorted(problem.available_actions(Plan())))
    values = {}
    for row in scores:
        if not isinstance(row, dict) or "action" not in row or "objective" not in row:
            raise ValueError("each singleton row must give an action and objective")
        action = _action(row["action"])
        if action in values:
            raise ValueError("duplicate singleton candidate")
        values[action] = _number(row["objective"])
    if set(values) != set(candidates):
        raise ValueError("singleton scores must contain every candidate exactly once")
    order, gains = _singleton_step(candidates, values, empty_objective)
    state = _snapshot(candidates, order, gains, empty_objective, problem_sha256(problem))
    if baseline is None:
        state["singleton_objectives"] = [values[a] for a in candidates]
    return state


def _read_state(problem, candidates, state, identity):
    fields = {"choices", "candidates", "gains", "empty_objective", "problem_sha256"}
    if not isinstance(state, dict) or set(state) not in (fields, fields | {"singleton_objectives"}):
        raise ValueError("invalid greedy state fields")
    if not isinstance(state["problem_sha256"], str) or state["problem_sha256"] != identity:
        raise ValueError("greedy state belongs to different problem inputs")
    if not all(isinstance(state[key], list) for key in ("choices", "candidates", "gains")):
        raise ValueError("greedy state choices, candidates and gains must be lists")
    _validate_empty(state["empty_objective"], _current_initial_value(problem))
    if tuple(_action(a) for a in state["candidates"]) != candidates or len(state["gains"]) != len(candidates):
        raise ValueError("greedy state must match every candidate and its gain")
    order = tuple(_action(a) for a in state["choices"])
    if candidates and not order:
        raise ValueError("greedy state has no saved choice")
    gains = {a: _unpack_gain(v) for a, v in zip(candidates, state["gains"], strict=True)}
    singletons = None
    if "singleton_objectives" in state:
        values = state["singleton_objectives"]
        if not isinstance(values, list) or len(values) != len(candidates):
            raise ValueError("greedy state must match every singleton objective")
        singletons = {a: _number(v) for a, v in zip(candidates, values, strict=True)}
        if (order, gains) != _singleton_step(candidates, singletons, _number(state["empty_objective"])):
            raise ValueError("greedy state differs from its singleton objectives")
    plan = Plan()
    for action in order:
        plan = problem.apply(plan, action)  # Check the entire sequence before replaying any score.
    return order, gains, singletons


@dataclass(frozen=True)
class LocalGreedyResult(SolveResult):
    selection_order: tuple
    check_evaluations: int
    checking_seconds: float
    max_gain_relative_error: float
    replay_evaluations: int = 0


class _StopRequested(Exception):
    pass


class _AllowanceReached(Exception):
    pass


class _LocalSearch(Search):
    """Account for ordinary scores, replay and independent gain checks."""

    def __init__(self, problem, maximum, should_stop):
        super().__init__(problem, maximum)
        self.should_stop = should_stop
        self.best_value = -math.inf
        self.replays = 0
        self.checks = 0
        self.checking_seconds = 0.0
        self.largest_error = 0.0

    def poll(self):
        if self.should_stop is not None and self.should_stop():
            raise _StopRequested

    def remember(self, score):
        value = _number(score.objective)
        if value > self.best_value:
            self.best = score
            self.best_value = value
        return score

    def score(self, plan, previous=None):
        if self.exhausted:
            raise _AllowanceReached
        self.poll()
        score = self.problem.score(plan, previous=previous)
        self.evaluations += 1
        return self.remember(score)

    def replay(self, plan, previous):
        self.poll()
        score = self.problem.score(plan, previous=previous)
        self.replays += 1
        return self.remember(score)

    def check_gain(self, current, action, retained):
        self.poll()
        started = perf_counter()
        checked = self.problem.score(self.problem.apply(current.plan, action), previous=current)
        self.checking_seconds += perf_counter() - started
        self.checks += 1
        actual = _number(checked.objective) - _number(current.objective)
        scale = max(abs(actual), abs(retained))
        error = abs(actual - retained) / scale if scale else 0.0
        self.largest_error = max(self.largest_error, error)


def _next_choice(search, current, order, gains, actions, check_gains):
    problem = search.problem
    dirty = set(problem.affected_actions(order[-1], actions)) if order else set(actions)
    ranks = {}
    current_value = _number(current.objective)
    best_fresh = None
    best_action = None

    def refresh(action):
        nonlocal best_action, best_fresh
        score = search.score(problem.apply(current.plan, action), previous=current)
        value = ranks[action] = _number(score.objective)
        gains[action] = value - current_value
        if best_action is None or value > ranks[best_action] or (value == ranks[best_action] and action < best_action):
            best_action, best_fresh = action, score

    for action in actions:
        if action in dirty or action not in gains:
            refresh(action)
            dirty.add(action)
        else:
            ranks[action] = current_value + gains[action]
            if check_gains:
                search.check_gain(current, action, gains[action])

    # A retained subtraction/addition can round an exact tie differently from
    # direct objective comparison. Resolve close contenders with current scores.
    maximum = max(ranks.values())
    rounding = 16 * (len(order) + 1) * math.ulp(max(abs(current_value), abs(maximum)))
    for action in actions:
        if action not in dirty and maximum - ranks[action] <= rounding:
            refresh(action)
    action = max(actions, key=ranks.__getitem__)
    if action == best_action:
        assert best_fresh is not None  # refresh assigned the action and its score together.
        return action, best_fresh
    return action, search.score(problem.apply(current.plan, action), previous=current)


def _measured_order(score, order):
    # With a limited evaluation allowance the best measured plan can be an
    # unfinished step's trial, differing from an accepted prefix by one action.
    for length in range(len(order), -1, -1):
        prefix = order[:length]
        extra = score.plan.choices - set(prefix)
        if set(prefix) <= score.plan.choices and len(extra) <= 1:
            return prefix + tuple(sorted(extra))
    raise RuntimeError("best measured plan has no greedy prefix")


def greedy_local(
    problem: Problem,
    *,
    singleton_scores: SingletonScores | None = None,
    check_gains: bool = False,
    max_evaluations: int | None = None,
    state: dict | None = None,
    on_choice=None,
    should_stop=None,
) -> LocalGreedyResult:
    """Keep gains and refresh only the evaluator hook's affected actions.

    Objectives are compared as 64-bit floats.
    Exact ties use sorted action order. Near ties involving retained gains
    are scored again. Without an affected-actions hook all gains are refreshed.
    Evaluations count ordinary score requests including the empty plan. The
    evaluation allowance returns the best measured plan. Checking retained
    gains counts separately and never changes a choice.

    on_choice receives a detached JSON-compatible state after every new choice.
    To continue on the same problem and recipe, pass that state to a new call.
    The checkpoint checks the landscape, unit cells, fractions and attributes,
    interventions, eligibility, costs, budget, action limit and protection
    threshold. It checks objective terms or targets in order, including the
    values and number types of weights, scales and targets. It checks the
    evaluator type and portable public settings, plus the habitat evaluator's
    amounts, features and initially protected units. The caller must supply
    the same problem for inputs beyond those checks, including private
    evaluator state and settings whose objects have no plain value.
    When settings changed since construction, the ordinary empty-plan score
    checks the saved baseline before replay.
    Each saved choice is rescored in order, counted in replay_evaluations.
    should_stop is polled before every score. A true answer returns the prefix
    completed in this invocation, including any choices already replayed.
    An interruption during replay leaves the supplied state available for retry.

    Replay gives the same choices in order and the same objective to 1e-12
    relative when each score was made from the preceding plan. This includes
    scores from score_singletons when evaluator settings have stayed the same
    since problem construction. A search uses the winning singleton score it
    is handed. If the caller supplies full evaluations or scores made after
    a settings change, replay by local update can differ in the last digits
    of the indicators. The difference can break a tie or grow in relative
    terms when the objective subtracts nearly equal values.
    """
    candidates = tuple(sorted(problem.available_actions(Plan())))
    if singleton_scores is not None and (
        state is not None
        or not isinstance(singleton_scores, SingletonScores)
        or singleton_scores._problem is not problem
        or singleton_scores._settings != _settings(problem)
        or singleton_scores.actions != candidates
        or len(singleton_scores.objectives) != len(candidates)
    ):
        raise ValueError("singleton scores must match this problem, settings and candidate count, with no saved state")
    identity = problem_sha256(problem) if state is not None or on_choice is not None else None
    saved, gains, singletons = ((), {}, None) if state is None else _read_state(problem, candidates, state, identity)
    search = _LocalSearch(problem, max_evaluations, should_stop)
    current = problem.initial_score
    order = ()

    def publish():
        if on_choice is not None:
            on_choice(_snapshot(candidates, order, gains, empty_value, identity))

    try:
        current = search.score(Plan())
        empty_value = _number(current.objective)
        if state is not None:
            _validate_empty(state["empty_objective"], empty_value)
        if singletons is not None:
            gains = {a: value - empty_value for a, value in singletons.items()}
        for action in saved:
            current = search.replay(current.plan.add(action), current)
            order += (action,)
        if singleton_scores is not None and candidates:
            gains = {
                a: _number(value) - empty_value
                for a, value in zip(candidates, singleton_scores.objectives, strict=False)
            }
            assert singleton_scores._best is not None  # from_scores kept the winner among these candidates.
            current = search.remember(singleton_scores._best)
            order = tuple(current.plan.choices)
            publish()

        while actions := tuple(sorted(problem.available_actions(current.plan))):
            action, current = _next_choice(search, current, order, gains, actions, check_gains)
            order += (action,)
            publish()
        if search.exhausted:
            raise _AllowanceReached
    except _StopRequested:
        pass
    except _AllowanceReached:
        current = search.best
        assert current is not None  # A positive allowance always covers the empty plan.
        order = _measured_order(current, order)
    return LocalGreedyResult(
        current.plan,
        current,
        search.evaluations,
        perf_counter() - search.started,
        order,
        search.checks,
        search.checking_seconds,
        search.largest_error,
        search.replays,
    )
