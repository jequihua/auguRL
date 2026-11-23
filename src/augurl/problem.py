"""The single planning and scoring API shared by solvers."""

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral
from types import MappingProxyType
from typing import TYPE_CHECKING

from augurl.core.budget import Budget
from augurl.core.interventions import Intervention
from augurl.core.landscape import Landscape
from augurl.core.plan import Action, Plan
from augurl.core.render import RenderedState, action_mask, apply_action, render
from augurl.core.units import Units
from augurl.evaluate.base import Evaluator, Indicators, signal_references, validate_indicators
from augurl.evaluate.combined import as_evaluator, check_producer_layers, producer_settings
from augurl.objective import Objective, ObjectiveProtocol

if TYPE_CHECKING:

    class _EvaluatorField:
        """The initializer accepts producers, and __post_init__ stores one evaluator."""

        def __set__(self, instance: object, value: Evaluator | Sequence[Evaluator]) -> None: ...

        def __get__(self, instance: object, owner: type) -> Evaluator: ...


@dataclass(frozen=True)
class EndRule:
    """Optional action horizon; a problem also ends when no action remains."""

    max_actions: int | None = None

    def __post_init__(self):
        if self.max_actions is not None and (
            isinstance(self.max_actions, bool) or not isinstance(self.max_actions, Integral) or self.max_actions < 0
        ):
            raise ValueError("max_actions must be a nonnegative integer or None")

    def reached(self, plan: Plan) -> bool:
        if self.max_actions is None:
            return False
        if len(plan.choices) > self.max_actions:
            raise ValueError("plan exceeds the action horizon")
        return len(plan.choices) == self.max_actions


@dataclass(frozen=True)
class Score:
    plan: Plan
    state: RenderedState
    indicators: Indicators
    objective: float
    # Only Problem-issued, unmodified scores are eligible update predecessors.
    # dataclasses.replace deliberately resets these init=False fields.
    _source: object = field(default=None, init=False, repr=False, compare=False)
    _settings: Mapping | None = field(default=None, init=False, repr=False, compare=False)


@dataclass(frozen=True)
class Problem:
    """One prepared problem, optionally caching indicators in bounded memory.

    A cache is private to this problem: landscape, units and evaluator inputs
    stay fixed. To opt in, an evaluator exposes a ``settings`` mapping of
    hashable, score-affecting settings. Its (plan, sorted settings) keys prevent
    reuse under different recipes. FIFO eviction bounds entries; zero disables
    caching. Objectives and rendered states are recomputed even on cache hits.

    Supply a sequence to combine producers with distinct names and signals.
    Each cache miss evaluates them all. Read their individual results from
    score.indicators.by_producer. A one-element sequence uses its producer directly.
    """

    landscape: Landscape
    units: Units
    interventions: Mapping[str, Intervention]
    budget: Budget
    if TYPE_CHECKING:
        evaluator: _EvaluatorField
    else:
        evaluator: Evaluator | Sequence[Evaluator]
    objective: ObjectiveProtocol = field(default_factory=Objective)
    end_rule: EndRule = field(default_factory=EndRule)
    protection_coverage_threshold: float = 0.30
    cache_size: int = 0
    signal_references: Mapping[str, float] = field(init=False)
    reward_scale: float | None = field(init=False)
    initial_score: Score = field(init=False)
    _indicator_cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _score_source: object = field(default_factory=object, init=False, repr=False, compare=False)

    def __post_init__(self):
        if isinstance(self.cache_size, bool) or not isinstance(self.cache_size, Integral) or self.cache_size < 0:
            raise ValueError("cache_size must be a nonnegative integer")
        object.__setattr__(self, "interventions", MappingProxyType(dict(self.interventions)))
        object.__setattr__(self, "evaluator", as_evaluator(self.evaluator))
        check_producer_layers(self.evaluator, self.landscape.layers)
        for source, required, available in (
            ("indicator", self.objective.required_indicators, self.evaluator.provides),
            ("account", self.objective.required_accounts, self.budget.limits),
        ):
            missing = set(required).difference(available)
            if missing:
                raise ValueError(f"missing {source}: {', '.join(sorted(missing))}")
        empty = Plan()
        state = self.render(empty)
        object.__setattr__(self, "signal_references", signal_references(self))
        object.__setattr__(self, "reward_scale", self.objective.static_scale(self.signal_references))
        self.evaluator.prepare(self)
        object.__setattr__(self, "initial_score", self._score(empty, state))

    def render(self, plan: Plan) -> RenderedState:
        self.end_rule.reached(plan)  # Also refuses plans beyond the horizon.
        return render(
            self.landscape,
            self.units,
            self.interventions,
            self.budget,
            plan,
            protection_coverage_threshold=self.protection_coverage_threshold,
        )

    def available_actions(self, plan: Plan) -> tuple[Action, ...]:
        mask = action_mask(
            self.landscape,
            self.units,
            self.interventions,
            self.budget,
            plan,
            protection_coverage_threshold=self.protection_coverage_threshold,
        )
        if self.end_rule.reached(plan):
            return ()
        return tuple(action for action, available in mask.items() if available)

    def apply(self, plan: Plan, action: Action) -> Plan:
        if self.end_rule.reached(plan):
            raise ValueError("no action is available after the action horizon")
        return apply_action(
            self.landscape,
            self.units,
            self.interventions,
            self.budget,
            plan,
            action,
            protection_coverage_threshold=self.protection_coverage_threshold,
        )

    def is_complete(self, plan: Plan) -> bool:
        return not self.available_actions(plan)

    def affected_actions(self, chosen: Action, remaining: tuple[Action, ...]) -> tuple[Action, ...]:
        """Ask the optional evaluator hook which marginal objective gains changed.

        Objectives without a linear decomposition may couple independent indicators.
        Evaluators without the hook conservatively invalidate every gain.
        """
        influence: Callable[[Problem, Action, tuple[Action, ...]], Iterable[Action]] | None = getattr(
            self.evaluator, "affected_actions", None
        )
        if not self.objective.linear_terms or not callable(influence):
            return tuple(remaining)
        return tuple(influence(self, chosen, remaining))

    def _score(
        self, plan: Plan, state: RenderedState, *, use_cache: bool = True, previous: Score | None = None
    ) -> Score:
        key = None
        caching = use_cache and self.cache_size > 0
        settings = producer_settings(self.evaluator, require_all=caching)
        if caching:
            if not isinstance(settings, Mapping):
                raise ValueError("a cached evaluator must expose a settings mapping")
            key = (plan, tuple(sorted(settings.items())))
        indicators = self._indicator_cache.get(key) if key is not None else None
        if indicators is None:
            update: Callable[[RenderedState, Indicators, RenderedState], Indicators] | None = getattr(
                self.evaluator, "evaluate_addition", None
            )
            if (
                use_cache
                and callable(update)
                and isinstance(settings, Mapping)
                and isinstance(previous, Score)
                and previous._source is self._score_source
                and previous._settings == settings
                and previous.plan.choices < plan.choices
                and len(plan.choices) == len(previous.plan.choices) + 1
            ):
                indicators = update(previous.state, previous.indicators, state)
            else:
                indicators = self.evaluator.evaluate(state)
            indicators = validate_indicators(indicators, self.evaluator.provides)
        if not math.isclose(indicators.domain_area, state.domain_area, rel_tol=1e-12, abs_tol=0.0):
            raise ValueError("evaluator domain area does not match the rendered state")
        score = Score(plan, state, indicators, self.objective.evaluate(indicators, state.balances))
        object.__setattr__(score, "_source", self._score_source)
        if isinstance(settings, Mapping):
            object.__setattr__(score, "_settings", MappingProxyType(dict(settings)))
        if key is not None and key not in self._indicator_cache:
            if len(self._indicator_cache) >= self.cache_size:
                del self._indicator_cache[next(iter(self._indicator_cache))]
            self._indicator_cache[key] = indicators
        return score

    def score(self, plan: Plan, *, use_cache: bool = True, previous: Score | None = None) -> Score:
        """Validate and score, optionally updating a same-problem predecessor.

        Exactly one added choice and unchanged evaluator settings permit the
        optional evaluate_addition route. Missing or incompatible predecessors
        fall back to full evaluation. use_cache=False forces full evaluation,
        bypassing both stored indicators and the previous result.
        """
        return self._score(plan, self.render(plan), use_cache=use_cache, previous=previous)

    def close(self) -> None:
        self.evaluator.close()

    def owns_score(self, score: Score) -> bool:
        """Whether an unmodified score belongs to this problem's current settings."""
        settings = producer_settings(self.evaluator)
        return isinstance(score, Score) and score._source is self._score_source and score._settings == settings
