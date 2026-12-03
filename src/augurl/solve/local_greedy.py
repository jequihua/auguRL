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
    """One objective per initial choice and one full score for the best choice.

    Build the collection with `from_scores` or `score_singletons`. The
    three underscored fields are internal to the solver.

    Attributes
    ----------
    actions : tuple
        Initially available intervention and unit pairs in sorted order.
    objectives : tuple of float
        Objective of each one-choice plan, in the same order.
    _problem : Problem
        Problem that issued the scores.
    _settings : object
        Scorer settings captured when the collection was built.
    _best : Score or None
        Highest scoring one-choice plan, or `None` with no initial choices.
    """

    actions: tuple
    objectives: tuple[float, ...]
    _problem: Problem
    _settings: object
    _best: Score | None

    @classmethod
    def from_scores(cls, problem, scores):
        """Collect one score for each initially available choice.

        Parameters
        ----------
        problem : Problem
            Problem that issued all the scores under its current settings.
        scores : iterable of Score
            Unmodified one-choice scores, in any order, each with a finite
            objective. Supply each available choice exactly once.

        Returns
        -------
        SingletonScores
            Objectives in sorted choice order and the winner's full score.
            The first sorted choice wins an exact tie.
        """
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
    """Score every choice available from the empty plan.

    Parameters
    ----------
    problem : Problem
        Problem whose initial score supplies the predecessor for each request.

    Returns
    -------
    SingletonScores
        One objective per initial choice and only the best choice's full
        score in the returned collection.
    """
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
    """Build a local greedy continuation state from one-choice objectives.

    Parameters
    ----------
    problem : Problem
        Problem and scorer used to produce the rows and to resume the search.
        The checkpoint requires a single scorer and an identifiable objective.
    empty_objective : float
        Finite objective for the empty plan under the same recipe. When the
        problem still owns its initial score, this value must match it
        within a relative tolerance of 1e-9.
    scores : iterable of dict
        One row per initial choice, in any order. Each row contains
        `action` (intervention name and unit ID) and its finite `objective`.

    Returns
    -------
    dict
        State for `greedy_local`, containing the winning first choice if
        any, marginal gains and a problem identifier. Building the state
        requests no scores. When the settings have changed since problem
        construction, the state keeps the individual objectives so the
        search can recompute gains from its current empty-plan score.

    Raises
    ------
    ValueError
        A row lacks a required field, a choice repeats or the rows do not
        cover the initial choices exactly. Invalid objectives and
        incompatible empty-plan values also raise this error.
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
    """A local greedy plan with separate costs for search, checks and replay.

    Attributes
    ----------
    plan : Plan
        Choices in the returned plan.
    score : Score
        Measured signals, state and objective for that plan.
    evaluations : int
        Number of ordinary score requests, including cache hits. Gain checks
        and replay requests have their own counts.
    seconds : float
        Elapsed search time in seconds, including checks and replay.
    selection_order : tuple
        Intervention and unit pairs in order for the returned plan.
    check_evaluations : int
        Number of extra score requests for checking retained gains.
    checking_seconds : float
        Seconds spent applying and scoring choices for those checks.
    max_gain_relative_error : float
        Largest observed absolute gain difference divided by the larger
        absolute gain in the pair, or zero when no discrepancy was recorded.
    replay_evaluations : int
        Number of requests made to score the successive saved choices.
    """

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
    """Choose greedily while reusing gains for unaffected choices.

    The scorer can identify which choices need fresh gains. Without that hook
    the solver refreshes all gains. It rescores close contenders to resolve
    rounding and uses sorted choice order for exact ties.

    Parameters
    ----------
    problem : Problem
        Problem supplying the choices, objective and scorer.
    singleton_scores : SingletonScores or None
        Optional first-step measurements from this problem under its current
        settings. Supply these only when starting without saved state.
    check_gains : bool
        Rescore retained gains for comparison. These requests are counted
        separately and do not select a choice.
    max_evaluations : int or None
        Positive limit on ordinary score requests, including the empty plan
        and cache hits. The default allows unlimited requests.
    state : dict or None
        Saved state from `on_choice` or `state_from_singletons`. Each saved
        choice is replayed in order. Supply the same inputs and recipe,
        including any private scorer state that the checkpoint cannot check.
    on_choice : callable or None
        Function receiving a detached JSON-compatible state after each new
        choice. Checkpoints require a single scorer and an identifiable
        objective.
    should_stop : callable or None
        Function polled before each score request. A true value stops the
        search with the prefix reached so far, including replayed choices.

    Returns
    -------
    LocalGreedyResult
        The completed plan, the prefix reached on a stop request, or the
        best measured plan on exhausting the allowance. Checks and replay
        have separate counts. When each saved score was measured from its
        preceding plan, replay reproduces the choice order and the objective
        to a relative tolerance of 1e-12. Full one-choice measurements or
        scores from changed settings can round differently on replay,
        changing a near tie or the relative error in a small difference.

    Raises
    ------
    ValueError
        The supplied one-choice scores do not match the problem, settings or
        candidates, or saved state and one-choice scores are supplied together.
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
