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
    """An optional limit on the number of choices in a plan.

    Attributes
    ----------
    max_actions : int or None
        Maximum number of choices, including zero for an empty plan.
        With no limit, the problem ends when no choice is available.
    """

    max_actions: int | None = None

    def __post_init__(self):
        if self.max_actions is not None and (
            isinstance(self.max_actions, bool) or not isinstance(self.max_actions, Integral) or self.max_actions < 0
        ):
            raise ValueError("max_actions must be a nonnegative integer or None")

    def reached(self, plan: Plan) -> bool:
        """Check whether a plan has reached the choice limit.

        Parameters
        ----------
        plan : Plan
            Choices to count against the limit.

        Returns
        -------
        bool
            True at the limit and false below it or with no limit set.

        Raises
        ------
        ValueError
            The plan exceeds the limit.
        """
        if self.max_actions is None:
            return False
        if len(plan.choices) > self.max_actions:
            raise ValueError("plan exceeds the action horizon")
        return len(plan.choices) == self.max_actions


@dataclass(frozen=True)
class Score:
    """A plan and the measurements made after applying its choices.

    Attributes
    ----------
    plan : Plan
        Set of choices that was scored.
    state : RenderedState
        Landscape, protected units and account balances after those choices.
    indicators : Indicators
        Signals from the scorer, with their units and scoring metadata.
    objective : float
        Value of the problem's objective for these signals and balances.
    """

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
    """A landscape and the rules for choosing, applying and scoring a plan.

    Construction prepares the scorer and scores the empty plan. A cache
    belongs to one problem and stores signal records by plan and scorer settings.
    Even on a cache hit the problem renders the state and computes the objective.

    Attributes
    ----------
    landscape : Landscape
        Grid and named layers before any choices.
    units : Units
        Sites available to the interventions on that grid.
    interventions : Mapping[str, Intervention]
        Interventions keyed by their names.
    budget : Budget
        Initial limits of the accounts charged for choices.
    evaluator : Evaluator
        Prepared scorer. The constructor accepts a scorer or a nonempty sequence
        of scorers. A single scorer, even in a sequence of length one, becomes
        the attribute directly. Two or more scorers with distinct names and
        signals form one combined scorer. It measures every member on each
        cache miss and exposes their results in `score.indicators.by_producer`.
    objective : ObjectiveProtocol
        Rule for combining the measured signals and account balances.
    end_rule : EndRule
        Optional choice limit in addition to the budget and eligibility rules.
    protection_coverage_threshold : float
        Minimum fraction of a cell that must be covered by protected units
        for the cell to count as protected. Must be above zero and at most one.
    cache_size : int
        Maximum number of signal records to retain. Zero disables caching.
        A positive size requires hashable scorer settings. On reaching the
        limit, the next insertion evicts the oldest entry.
    signal_references : Mapping[str, float]
        Reference values that the registered signal families supply for this problem.
    reward_scale : float or None
        Static scale from the objective, or None when no static scale is available.
    initial_score : Score
        Score of the empty plan on the initial landscape.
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
        """Apply the plan to the initial landscape and accounts.

        Parameters
        ----------
        plan : Plan
            Choices to validate and apply.

        Returns
        -------
        RenderedState
            Layers, protection and account balances after the choices.
        """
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
        """List the choices that can be added to a plan.

        Parameters
        ----------
        plan : Plan
            Choices already made.

        Returns
        -------
        tuple of Action
            Available intervention and unit pairs, empty when the plan is complete.
        """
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
        """Add an available choice to a plan.

        Parameters
        ----------
        plan : Plan
            Plan before the choice.
        action : Action
            Intervention name and unit identifier to add.

        Returns
        -------
        Plan
            A new plan containing the additional choice.
        """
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
        """Return true when no further choice is available.

        Parameters
        ----------
        plan : Plan
            Plan to check under the problem's eligibility, budget and end rules.

        Returns
        -------
        bool
            True when no choice can be added.
        """
        return not self.available_actions(plan)

    def affected_actions(self, chosen: Action, remaining: tuple[Action, ...]) -> tuple[Action, ...]:
        """Find the remaining choices whose objective gains may have changed.

        Parameters
        ----------
        chosen : Action
            Choice just added to the plan.
        remaining : tuple of Action
            Choices whose gains the solver might reuse.

        Returns
        -------
        tuple of Action
            Choices identified by the scorer, or all remaining choices if the
            objective has no linear terms or the scorer has no such method.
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
        """Render a plan, measure its signals and compute its objective.

        Parameters
        ----------
        plan : Plan
            Choices to score under this problem's rules.
        use_cache : bool
            Allow stored signals or an incremental update. False forces a
            full evaluation and bypasses cache reads and writes.
        previous : Score or None
            Optional score issued by this problem under the same settings.
            A scorer that supports updates can use it when the plan adds
            exactly one choice. An incompatible predecessor is ignored.

        Returns
        -------
        Score
            The plan, its rendered state, checked signals and objective value.
        """
        return self._score(plan, self.render(plan), use_cache=use_cache, previous=previous)

    def close(self) -> None:
        """Release the resources held by the problem's scorer."""
        self.evaluator.close()

    def owns_score(self, score: Score) -> bool:
        """Check whether this problem issued a score under its current settings.

        Parameters
        ----------
        score : Score
            Score whose origin and recorded settings to check.

        Returns
        -------
        bool
            True for a score carrying this problem's source marker and matching settings.
        """
        settings = producer_settings(self.evaluator)
        return isinstance(score, Score) and score._source is self._score_source and score._settings == settings
