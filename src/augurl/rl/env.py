"""A Gymnasium view of the core's planning and scoring operations."""

from collections import Counter
from collections.abc import Callable, Hashable, Mapping, Sequence
from numbers import Integral
from typing import Any, TypeVar, cast

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from augurl.core import Plan
from augurl.objective import reward
from augurl.objective.reward import DEFAULT_REWARD_SCALE, DEFAULT_SCORING
from augurl.problem import Problem, Score

_ScenarioID = TypeVar("_ScenarioID", bound=Hashable)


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


class AugurlEnv(gym.Env):
    """Wrap one problem, a sequence, or an ID-to-problem mapping.

    A single problem has ID 0; sequences use their integer positions as IDs.
    ``reset(options={"problem_id": id})`` selects an explicit problem. Otherwise
    Gymnasium's seeded generator samples uniformly from the supplied problems.
    ``scenario_id`` is an alias for ``problem_id``. With ``scenario_factory``
    and an ordered ``scenario_ids`` sequence (including a range), only the
    first problem needed for spaces and then the active problem are built.
    Generated problems must fit those spaces; use ``max_units`` for a varying
    unit count. ``scenario_episodes`` counts completed episodes, not resets.

    ``actions`` orders intervention names alphabetically, then row-major unit
    IDs. Missing interventions in a member of the family are simply unavailable.
    ``raster`` has the landscape's encoded observation layers in declaration
    order, followed by availability of any action at each cell. Raster episodes
    share the same ordered layer names. ``global`` contains balances
    in ``account_names`` order (zero for absent accounts), steps left, and the
    last scored objective. Steps left is the number of currently available choices,
    bounded by the remaining selection budget and the core's action horizon
    when one is set. The current core charges one selection per restoration.

    Raster and global values retain float64 precision; the two masks use
    float32. Every cell is a real unit, including ineligible or selected cells,
    so ``unit_valid_mask`` contains ones. The environment owns closing the
    supplied problems' evaluators when ``close`` is called.

    With ``feature_function(problem, score) -> (rows, global_features)``, the
    raster is replaced by ``units``: one float64 feature row per unit, in the
    problem's ID order, then zero rows up to ``max_units``. The default maximum
    is the largest member of the family. The callback sees no padding setting.
    Its widths must agree across problems and steps; values must be finite.
    This path supports different grids and unit counts, with one common
    intervention. ``actions`` follows the active episode's real units; padded
    action indices are unavailable. Both masks have length ``max_units``.

    ``scoring="every_step"`` scores each choice by default. With ``"end_only"``,
    unfinished steps earn zero without evaluating; the last step forces one
    full evaluation and earns the whole episode gain. ``reset(options={"scoring":
    "end_only"})`` overrides the constructor setting for that episode only.
    In either mode, ``score.plan`` and ``score.state`` (also passed to a feature
    function) always describe the current plan. ``score.indicators`` and
    ``score.objective`` describe the last scored plan, which remains the empty
    plan until the final step in end-only mode.
    ``episode_score_requests`` counts all scoring requests since the last reset,
    including requests that raised an error.

    ``reward_scale="static"`` keeps the problem's fixed scale by default.
    ``"initial_objective"`` instead divides gains by the empty-plan objective,
    fixed before the episode. This option requires a positive empty-plan
    objective for every supplied or generated landscape.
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
        if scenario_factory is not None:
            if problems is not None or scenario_ids is None or not len(scenario_ids):
                raise ValueError("scenario_factory requires nonempty scenario_ids and no fixed problems")
            # Only one example is built to establish spaces. A range stays a
            # range; generated problems are replaced, never cached by ID.
            self.problems = {scenario_ids[0]: scenario_factory(scenario_ids[0])}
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
        first = next(iter(self.problems.values()))
        self.feature_function = feature_function
        self.shape = first.landscape.shape
        if feature_function is None and any(p.landscape.shape != self.shape for p in self.problems.values()):
            raise ValueError("all problems must have the same grid shape")
        names = sorted({name for p in self.problems.values() for name in p.interventions})
        first_ids = _unit_ids(first)
        self.actions = tuple((name, unit_id) for name in names for unit_id in first_ids)
        if not self.actions:
            raise ValueError("no available action: the problems define no interventions")
        self.account_names = tuple(sorted({name for p in self.problems.values() for name in p.budget.limits}))
        if feature_function is None:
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
        self.problem: Problem | None = None
        self.problem_id: Hashable | None = None
        self.score: Score | None = None
        self.scenario_episodes = Counter()
        self.dropped_episodes = Counter()
        self.episode_score_requests = 0
        self._episode_done = False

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
        if self.score is None:
            raise RuntimeError("reset must start an episode before accessing its plan")
        return self.score.plan

    def _feature_arrays(self, problem: Problem, score: Score):
        assert self.feature_function is not None
        rows, glob = (np.asarray(value, dtype=np.float64) for value in self.feature_function(problem, score))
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

    def _observation(self, problem: Problem, score: Score) -> dict[str, np.ndarray]:
        available = set(problem.available_actions(score.plan))
        if self.feature_function is not None:
            rows, glob = self._feature_arrays(problem, score)
            # Gymnasium types this Dict of Boxes as Space.
            boxes = cast(Mapping[str, spaces.Box], self.observation_space)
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
        steps_left = min(len(available), score.state.balances.get("selections", 0))
        if problem.end_rule.max_actions is not None:
            steps_left = min(steps_left, problem.end_rule.max_actions - len(score.plan.choices))
        return {
            "raster": self._raster(problem, score, available),
            "global": np.asarray(
                [score.state.balances.get(name, 0) for name in self.account_names] + [steps_left, score.objective],
                dtype=np.float64,
            ),
            "action_mask": mask,
            "unit_valid_mask": np.ones(self.shape[0] * self.shape[1], dtype=np.float32),
        }

    def reset(
        self, *, seed=None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Hashable | None]]:
        super().reset(seed=seed)
        options = options or {}
        scoring = options.get("scoring", self.scoring)
        validate_scoring_settings(scoring, self.reward_scale)
        if "scenario_id" in options or "problem_id" in options:
            # Gymnasium options carry the caller's ID, which can equal a key of another type.
            problem_id: Any = options.get("scenario_id", options.get("problem_id"))
            if "problem_id" in options and options["problem_id"] != problem_id:
                raise ValueError("scenario_id and problem_id disagree")
            if problem_id not in self.problem_ids:
                raise ValueError(f"unknown problem ID: {problem_id!r}")
        else:
            problem_id = self.problem_ids[int(self.np_random.integers(len(self.problem_ids)))]
        generated = problem_id not in self.problems
        if generated:
            assert self.scenario_factory is not None
            problem = self.scenario_factory(problem_id)
            try:
                self._validate_generated_problem(problem)
                scale = self._reward_scale_for(problem)
                observation = self._observation(problem, problem.initial_score)
                if not observation["action_mask"].any():
                    raise ValueError(f"problem {problem_id!r} has no available action; cannot start an episode")
            except BaseException:
                if isinstance(problem, Problem):
                    problem.close()
                raise
        else:
            problem = self.problems[problem_id]
            scale = self._reward_scale_for(problem)
            observation = self._observation(problem, problem.initial_score)
        if not observation["action_mask"].any():
            raise ValueError(f"problem {problem_id!r} has no available action; cannot start an episode")
        if generated:
            for previous in self.problems.values():
                previous.close()
            self.problems = {problem_id: problem}
        self.problem, self.problem_id, self.score = problem, problem_id, problem.initial_score
        self._episode_scoring = scoring
        self._episode_reward_scale = scale
        self.episode_score_requests = 0
        self._episode_done = False
        if self.feature_function is not None:
            name = next(iter(problem.interventions))
            self.actions = tuple((name, unit_id) for unit_id in _unit_ids(problem))
        return observation, {"problem_id": problem_id}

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

    def step(self, action) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Hashable | None]]:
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
        plan = self.problem.apply(self.plan, self.actions[int(action)])
        if self._episode_scoring == "end_only" and not self.problem.is_complete(plan):
            score = Score(plan, self.problem.render(plan), self.score.indicators, self.score.objective)
            earned = 0.0
        else:
            score = self._score_plan(plan)
            earned = reward(score.objective, self.score.objective, self._episode_reward_scale)
        observation = self._observation(self.problem, score)
        terminated = not bool(observation["action_mask"].any())
        self.score = score
        if terminated:
            self._episode_done = True
            self.scenario_episodes[self.problem_id] += 1
        return observation, earned, terminated, False, {"problem_id": self.problem_id}

    def close(self):
        for problem in {id(p): p for p in self.problems.values()}.values():
            problem.close()
