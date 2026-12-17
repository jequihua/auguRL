"""A Gymnasium view of the core's planning and scoring operations."""

from collections import Counter
from collections.abc import Callable, Hashable, Mapping, Sequence
from contextlib import suppress
from numbers import Integral
from typing import Any, TypeVar, cast

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from augurl.core import Budget, Landscape, Plan, Protect, Units
from augurl.families.connectivity.adapter import ReferenceEvaluator
from augurl.families.connectivity.features import RestorationFeatures
from augurl.families.connectivity.landscape import Restore
from augurl.families.designation.features import designation_features, designation_plan_features
from augurl.families.designation.habitat import HabitatEvaluator
from augurl.families.designation.shortfall import ShortfallObjective
from augurl.objective import Objective, reward
from augurl.objective.reward import DEFAULT_REWARD_SCALE, DEFAULT_SCORING
from augurl.problem import EndRule, Problem, Score

from .case_features import _CaseFeatures
from .named import UnitFeatures, _feature_values

_ScenarioID = TypeVar("_ScenarioID", bound=Hashable)
_EpisodeInfo = dict[str, Hashable | Mapping[str, int] | None]


def validate_scoring_settings(scoring, reward_scale):
    """Require supported environment scoring schedules and reward scales."""
    if scoring not in ("every_step", "end_only"):
        raise ValueError("scoring must be 'every_step' or 'end_only'")
    if reward_scale not in ("static", "initial_objective"):
        raise ValueError("reward_scale must be 'static' or 'initial_objective'")


def _unit_ids(problem: Problem) -> tuple[int, ...]:
    # Units accepts None at construction and fills the IDs in __post_init__.
    ids = problem.units.ids
    assert ids is not None
    return ids


def _standard_step(problem, features):
    """Only these combinations can skip calls to is_complete and the public presets."""
    if (
        type(problem) is not Problem
        or type(problem.units) is not Units
        or type(problem.landscape) is not Landscape
        or type(problem.budget) is not Budget
        or type(problem.end_rule) is not EndRule
        or len(problem.interventions) != 1
    ):
        return False
    intervention = next(iter(problem.interventions.values()))
    base = features._base if type(features) is UnitFeatures else features
    if type(intervention) is Protect:
        return (
            type(problem.evaluator) is HabitatEvaluator
            and type(problem.objective) is ShortfallObjective
            and (base is designation_features or base is designation_plan_features)
        )
    return (
        type(intervention) is Restore
        and type(problem.evaluator) is ReferenceEvaluator
        and type(problem.objective) is Objective
        and (
            features is None
            or type(base) is RestorationFeatures
            or (type(features) is _CaseFeatures and type(features._features) is RestorationFeatures)
        )
    )


def _close_refused(problems, error):
    """Release factory results while keeping the error that prevented their use."""
    if isinstance(problems, Mapping):
        problems = problems.values()
    elif not isinstance(problems, Sequence):
        problems = (problems,)
    for problem in {id(p): p for p in problems if isinstance(p, Problem)}.values():
        try:
            problem.close()
        except Exception as failure:
            with suppress(Exception):
                error.add_note(f"Closing a refused problem also failed: {type(failure).__name__}.")


class AugurlEnv(gym.Env):
    """A Gymnasium environment for choosing units and scoring a plan.

    Raster observations contain the landscape's encoded layers in declaration
    order and a channel for cells with an available choice. The global vector
    holds balances in account-name order (zero for missing accounts), steps
    left and the last scored objective. Steps left is bounded by available
    choices, the remaining `selections` balance when the budget has that
    account, and any action limit.

    In raster mode, each unit with an available choice must cover exactly
    one whole cell so `Units.cell` can locate it. `unit_valid_mask` holds
    a one for every unit of the first problem.

    With unit features, rows follow the active problem's unit order and
    end with zero padding. Here `unit_valid_mask` marks real rows with
    ones and padding with zeros. In both modes, `action_mask` marks the
    entries of `actions` that are feasible in the active problem. In raster
    mode, a later fixed problem can have unit IDs outside that catalogue.
    Their cells appear in the raster availability channel when feasible,
    but the policy has no action index for them. Features use 64-bit floats
    and masks use 32-bit floats.

    Parameters
    ----------
    problems : Problem, sequence, mapping or None
        Fixed problems for episodes. A single problem has ID zero, a
        sequence uses its positions as IDs and a mapping supplies its own
        IDs. For raster observations, problems must share the grid shape
        and ordered observation layers. Give each problem the same unit IDs
        to expose all its feasible choices in the raster action mask.
        If construction fails, the caller still owns these problems.
        Otherwise, `close` closes them. Omit when using a scenario factory.
    feature_function : callable or None
        `feature_function(problem, score)` returns finite unit rows and a
        global vector of consistent widths. This mode supports varying
        grid shapes and unit counts with one common intervention. Omit for
        raster observations.
    max_units : int or None
        Number of action slots when using unit features, including padding.
        Defaults to the largest supplied unit count (the first problem's
        count with a factory). Must cover every problem used.
    scenario_ids : sequence or None
        Nonempty ordered IDs for the scenario factory. A range is sufficient.
    scenario_factory : callable or None
        Build a problem for a given ID. The first ID establishes the spaces.
        The environment closes a rejected first problem or replacement.
        On switching IDs, it closes the previous problem only after the
        replacement passes validation. If that close fails, it tries to
        close the replacement too and propagates the first error.
    scoring : str
        `"every_step"` scores each choice. With `"end_only"`, a step
        scores the plan only when `Problem.is_complete` is true. While
        the problem still has a choice, the step updates the plan and
        state, keeps the last signals and objective, and earns zero.
    reward_scale : str
        `"static"` uses the problem's fixed reward scale.
        `"initial_objective"` uses its positive empty-plan objective.

    Attributes
    ----------
    actions : tuple
        Indexed choices as pairs of intervention name and unit ID. Raster
        choices pair the sorted intervention names across the supplied
        problems with the first problem's unit IDs, in their given order.
        With unit features, each reset sets the choices from the active
        problem's real units. Padding has no entry here.
    problem : Problem or None
        The active problem, set by `reset`.
    score : Score or None
        The current episode's plan and state with the indicators and
        objective of the last scored plan, the empty plan's after `reset`.
        Set by `reset` and `step`.
    episode_score_requests : int
        Scoring requests since reset, including those that raised an error.
    scenario_episodes : Counter
        Number of completed episodes for each problem ID.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        problems: Problem | Sequence[Problem] | Mapping[str | int, Problem] | None = None,
        *,
        feature_function: Callable[[Problem, Score], tuple[np.ndarray, np.ndarray]] | None = None,
        max_units: int | None = None,
        scenario_ids: Sequence[_ScenarioID] | None = None,
        scenario_factory: Callable[[_ScenarioID], Problem] | None = None,
        scoring: str = DEFAULT_SCORING,
        reward_scale: str = DEFAULT_REWARD_SCALE,
    ):
        super().__init__()
        validate_scoring_settings(scoring, reward_scale)
        self.scoring = scoring
        self.reward_scale = reward_scale
        self.scenario_factory = scenario_factory
        self.problems: dict[Hashable, Problem]
        generated = None
        try:
            if scenario_factory is not None:
                if problems is not None or scenario_ids is None or not len(scenario_ids):
                    raise ValueError("scenario_factory requires nonempty scenario_ids and no fixed problems")
                # Keep the first result even if registering its ID fails.
                first_id = scenario_ids[0]
                generated = scenario_factory(first_id)
                self.problems = {first_id: generated}
            elif scenario_ids is not None:
                raise ValueError("scenario_ids requires a scenario_factory")
            elif isinstance(problems, Problem):
                self.problems = {0: problems}
            elif problems is not None and not isinstance(problems, Mapping):
                self.problems = dict(enumerate(problems))
            else:
                # This fresh copy can hold equal keys of other types. Pyright infers only the input key types.
                self.problems = cast(dict[Hashable, Problem], dict(problems or {}))
            if not self.problems or not all(isinstance(p, Problem) for p in self.problems.values()):
                raise ValueError("provide at least one core Problem")
            for problem in self.problems.values():
                self._reward_scale_for(problem)
            self.problem_ids = scenario_ids if scenario_ids is not None else tuple(self.problems)
            self.feature_function = feature_function
            self._build_spaces(max_units)
        except BaseException as error:
            _close_refused(generated, error)
            raise
        self.problem: Problem | None = None
        self.problem_id: Hashable | None = None
        self.score: Score | None = None
        self.scenario_episodes = Counter()
        self.dropped_episodes = Counter()
        self.episode_score_requests = 0
        self._episode_done = False

    def _build_spaces(self, max_units: int | None):
        first = next(iter(self.problems.values()))
        self.shape = first.landscape.shape
        if self.feature_function is None and any(p.landscape.shape != self.shape for p in self.problems.values()):
            raise ValueError("all problems must have the same grid shape")
        names = sorted({name for p in self.problems.values() for name in p.interventions})
        first_ids = _unit_ids(first)
        self.actions = tuple((name, unit_id) for name in names for unit_id in first_ids)
        if not self.actions:
            raise ValueError("no available action: the problems define no interventions")
        self.account_names = tuple(sorted({name for p in self.problems.values() for name in p.budget.limits}))
        if self.feature_function is None:
            if max_units is not None:
                raise ValueError("max_units requires a feature function")
            self._raster_layer_names = tuple(first.landscape.observation_layers)
            raster_shape = (len(self._raster_layer_names) + 1, *self.shape)
            self.action_space = spaces.Discrete(len(self.actions))
            self.observation_space = spaces.Dict(
                {
                    "raster": spaces.Box(0, np.inf, raster_shape, np.float64),
                    "global": spaces.Box(-np.inf, np.inf, (len(self.account_names) + 2,), np.float64),
                    "action_mask": spaces.Box(0, 1, (len(self.actions),), np.float32),
                    "unit_valid_mask": spaces.Box(0, 1, (len(first_ids),), np.float32),
                }
            )
        else:
            if len(names) != 1 or any(len(p.interventions) != 1 for p in self.problems.values()):
                raise ValueError("unit features require one common intervention")
            largest = max(len(_unit_ids(p)) for p in self.problems.values())
            if max_units is None:
                max_units = largest
            if (
                isinstance(max_units, bool)
                or not isinstance(max_units, Integral)
                or max_units <= 0
                or max_units < largest
            ):
                raise ValueError("max_units must be a positive integer covering all real units")
            self.max_units = int(max_units)
            rows, glob = self._feature_arrays(first, first.initial_score)
            self.action_space = spaces.Discrete(self.max_units)
            self.observation_space = spaces.Dict(
                {
                    "units": spaces.Box(-np.inf, np.inf, (self.max_units, rows.shape[1]), np.float64),
                    "global": spaces.Box(-np.inf, np.inf, glob.shape, np.float64),
                    "action_mask": spaces.Box(0, 1, (self.max_units,), np.float32),
                    "unit_valid_mask": spaces.Box(0, 1, (self.max_units,), np.float32),
                }
            )

    def _reward_scale_for(self, problem):
        if self.reward_scale == "initial_objective":
            if problem.initial_score.objective <= 0:
                raise ValueError("reward_scale='initial_objective' requires a positive empty-plan objective")
            return problem.initial_score.objective
        if problem.reward_scale is None:
            raise ValueError("static reward scale unavailable; use reward_scale='initial_objective'")
        return problem.reward_scale

    @property
    def plan(self) -> Plan:
        """The current episode's plan, available after reset."""
        if self.score is None:
            raise RuntimeError("reset must start an episode before accessing its plan")
        return self.score.plan

    def _feature_arrays(self, problem: Problem, score: Score, available=None):
        assert self.feature_function is not None
        values = _feature_values(self.feature_function, problem, score, available)
        rows, glob = (np.asarray(value, dtype=np.float64) for value in values)
        if (
            rows.ndim != 2
            or rows.shape[0] != len(_unit_ids(problem))
            or rows.shape[1] == 0
            or glob.ndim != 1
            or not np.isfinite(rows).all()
            or not np.isfinite(glob).all()
        ):
            raise ValueError("feature function must return finite unit rows and a global vector")
        return rows, glob

    def _raster(self, problem: Problem, score: Score, available) -> np.ndarray:
        encoders = problem.landscape.observation_layers
        names = tuple(encoders)
        if names != self._raster_layer_names:
            raise ValueError(f"expected raster layers {self._raster_layer_names}, got {names}")
        # Gymnasium types this Dict of Boxes as Space.
        boxes = cast(Mapping[str, spaces.Box], self.observation_space)
        raster = np.empty(boxes["raster"].shape, dtype=np.float64)
        for channel, (name, encode) in enumerate(encoders.items()):
            encoded = encode(score.state.layers[name])
            values = np.asarray(encoded)
            if values.shape != self.shape:
                raise ValueError(f"encoded layer {name!r} must have grid shape {self.shape}")
            if not (
                values.dtype.kind in "biuf"
                and not np.ma.is_masked(encoded)
                and values.min() >= 0
                and values.max() <= np.finfo(np.float64).max
            ):
                raise ValueError(f"encoded layer {name!r} must have finite nonnegative float64 values")
            raster[channel] = values
        raster[-1].fill(0)
        for _, unit_id in available:
            raster[-1][problem.units.cell(unit_id)] = 1
        return raster

    def _observation(self, problem: Problem, score: Score, shared=None) -> dict[str, np.ndarray]:
        available = set(problem.available_actions(score.plan)) if shared is None else shared
        # Gymnasium types this Dict of Boxes as Space.
        boxes = cast(Mapping[str, spaces.Box], self.observation_space)
        if self.feature_function is not None:
            rows, glob = self._feature_arrays(problem, score, shared)
            if rows.shape[1] != boxes["units"].shape[1] or glob.shape != boxes["global"].shape:
                raise ValueError("feature widths must agree across problems and steps")
            ids = _unit_ids(problem)
            count = len(ids)
            units = np.zeros(boxes["units"].shape, dtype=np.float64)
            units[:count] = rows
            valid = np.zeros(self.max_units, dtype=np.float32)
            valid[:count] = 1
            mask = np.zeros(self.max_units, dtype=np.float32)
            name = next(iter(problem.interventions))
            mask[:count] = [(name, unit_id) in available for unit_id in ids]
            return {"units": units, "global": glob.copy(), "action_mask": mask, "unit_valid_mask": valid}
        mask = np.asarray([action in available for action in self.actions], dtype=np.float32)
        steps_left = len(available)
        if "selections" in score.state.balances:
            steps_left = min(steps_left, score.state.balances["selections"])
        if problem.end_rule.max_actions is not None:
            steps_left = min(steps_left, problem.end_rule.max_actions - len(score.plan.choices))
        return {
            "raster": self._raster(problem, score, available),
            "global": np.asarray(
                [score.state.balances.get(name, 0) for name in self.account_names] + [steps_left, score.objective],
                dtype=np.float64,
            ),
            "action_mask": mask,
            "unit_valid_mask": np.ones(boxes["unit_valid_mask"].shape, dtype=np.float32),
        }

    def observation(self, score: Score | None = None) -> dict[str, np.ndarray]:
        """Build an observation of the active problem; the environment scores no plan for it.

        Parameters
        ----------
        score : Score or None
            A score of the active problem. Its plan gives the action mask.
            In a raster observation its state gives the encoded layers and
            the balances, its plan the layer of available cells, and its
            objective ends the global vector. A feature function receives
            the score itself. Defaults to the current episode's score.

        Returns
        -------
        dict
            New arrays under the keys of the observations that `reset` and
            `step` return. The episode stays as it is.

        Raises
        ------
        RuntimeError
            If `reset` has not yet started an episode.
        """
        if self.problem is None or self.score is None:
            raise RuntimeError("reset must start an episode before observation")
        return self._observation(self.problem, self.score if score is None else score)

    def reset(self, *, seed=None, options: dict[str, Any] | None = None) -> tuple[dict[str, np.ndarray], _EpisodeInfo]:
        """Start an episode from the empty plan of a selected problem.

        Parameters
        ----------
        seed : int or None
            Seed for Gymnasium's generator, which selects an ID uniformly
            when the options do not specify one.
        options : dict or None
            `problem_id` or its alias `scenario_id` selects an ID. If both
            appear, they must agree. `scoring` overrides the scoring mode for
            this episode.

        Returns
        -------
        tuple of dict and dict
            Initial observation with at least one unmasked action, and an
            information mapping containing `problem_id`.
        """
        super().reset(seed=seed)
        options = options or {}
        scoring = options.get("scoring", self.scoring)
        validate_scoring_settings(scoring, self.reward_scale)
        problem_id = self._select_problem_id(options)
        generated = problem_id not in self.problems
        if generated:
            assert self.scenario_factory is not None
            problem = self.scenario_factory(problem_id)
        else:
            problem = self.problems[problem_id]
        try:
            if generated:
                self._validate_generated_problem(problem)
            scale = self._reward_scale_for(problem)
            observation = self._observation(problem, problem.initial_score)
            if not observation["action_mask"].any():
                raise ValueError(f"problem {problem_id!r} has no available action; cannot start an episode")
            if generated:
                replacement = {problem_id: problem}
                for previous in self.problems.values():
                    previous.close()
                self.problems = replacement
        except BaseException as error:
            if generated and isinstance(problem, Problem) and all(problem is not p for p in self.problems.values()):
                _close_refused(problem, error)
            raise
        self.problem, self.problem_id, self.score = problem, problem_id, problem.initial_score
        self._episode_scoring = scoring
        self._episode_reward_scale = scale
        self.episode_score_requests = 0
        self._episode_done = False
        if self.feature_function is not None:
            name = next(iter(problem.interventions))
            self.actions = tuple((name, unit_id) for unit_id in _unit_ids(problem))
        return observation, {"problem_id": problem_id}

    def _select_problem_id(self, options: dict[str, Any]) -> Any:
        if "scenario_id" not in options and "problem_id" not in options:
            return self.problem_ids[int(self.np_random.integers(len(self.problem_ids)))]
        # Gymnasium options carry the caller's ID, which can equal a key of another type.
        problem_id: Any = options.get("scenario_id", options.get("problem_id"))
        if "problem_id" in options and options["problem_id"] != problem_id:
            raise ValueError("scenario_id and problem_id disagree")
        if problem_id not in self.problem_ids:
            raise ValueError(f"unknown problem ID: {problem_id!r}")
        return problem_id

    def _validate_generated_problem(self, problem):
        if not isinstance(problem, Problem):
            raise ValueError("scenario_factory must return a core Problem")
        if not set(problem.budget.limits).issubset(self.account_names):
            raise ValueError("generated problem introduces an unknown budget account")
        if self.feature_function is None:
            actions = tuple((name, unit) for name in sorted(problem.interventions) for unit in _unit_ids(problem))
            if problem.landscape.shape != self.shape or actions != self.actions:
                raise ValueError("generated problem must match the raster shape and actions")
        elif tuple(problem.interventions) != (self.actions[0][0],) or len(_unit_ids(problem)) > self.max_units:
            raise ValueError("generated problem must match the intervention and max_units")

    def _score_plan(self, plan):
        assert self.problem is not None
        self.episode_score_requests += 1
        if self._episode_scoring == "end_only":
            return self.problem.score(plan, use_cache=False)
        return self.problem.score(plan, previous=self.score)

    def _step_score(self, plan, share):
        assert self.problem is not None and self.score is not None
        available = None
        if self._episode_scoring == "end_only":
            if share:
                # Standard Problem.is_complete asks exactly this, including choices
                # outside a fixed raster catalogue.
                available = set(self.problem.available_actions(plan))
                complete = not available
            else:
                # A custom apply or completion check may have selected another problem.
                complete = self.problem.is_complete(plan)
            if not complete:
                score = Score(plan, self.problem.render(plan), self.score.indicators, self.score.objective)
                return score, 0.0, available
        score = self._score_plan(plan)
        earned = reward(score.objective, self.score.objective, self._episode_reward_scale)
        return score, earned, available

    def step(self, action) -> tuple[dict[str, np.ndarray], float, bool, bool, _EpisodeInfo]:
        """Apply an available choice and advance the current episode.

        Parameters
        ----------
        action : int
            Index into `actions` with a set entry in the current action mask.

        Returns
        -------
        tuple
            The next observation, scaled reward, termination flag, truncation
            flag and information mapping with `problem_id`. The episode
            terminates when the new action mask has no set entry. Truncation
            is always false. If a fixed raster problem still has feasible
            choices outside the catalogue, the episode can end with an
            incomplete plan. In `"end_only"` mode that step earns zero and
            leaves the plan unscored.
        """
        if self.problem is None or self.score is None:
            raise RuntimeError("reset must start an episode before step")
        if isinstance(action, (bool, np.bool_)) or not self.action_space.contains(action):
            space = cast(spaces.Discrete, self.action_space)  # Gymnasium types our Discrete action space as Space.
            raise ValueError(f"action must be an integer index in [0, {space.n})")
        if int(action) >= len(self.actions):
            raise ValueError("action is a padded unit row")
        if self._episode_done:
            raise ValueError("episode has ended; reset before step")
        # The core validates eligibility, effect, budget and horizon. Publish
        # nothing until scoring, reward and the next observation all succeed.
        problem = self.problem
        plan = problem.apply(self.plan, self.actions[int(action)])
        features = self.feature_function
        share = self.problem is problem and _standard_step(problem, features)
        score, earned, available = self._step_score(plan, share)
        if share and self.problem is problem and score.plan is plan and self.feature_function is features:
            if available is None:
                available = set(problem.available_actions(plan))
            observation = self._observation(problem, score, available)
        else:
            observation = self._observation(self.problem, score)
        terminated = not bool(observation["action_mask"].any())
        self.score = score
        if terminated:
            self._episode_done = True
            self.scenario_episodes[self.problem_id] += 1
        return observation, earned, terminated, False, {"problem_id": self.problem_id}

    def close(self):
        """Close the scorers of all problems currently held by the environment."""
        for problem in {id(p): p for p in self.problems.values()}.values():
            problem.close()
