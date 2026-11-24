"""Prepare the singleton gains for all environments in a case-folder run."""

import json
import math
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from augurl.families.connectivity.features import RestorationFeatures
from augurl.io import load_problem
from augurl.io.load import CaseIdentity
from augurl.io.runlog import write_json

from .case_settings import build_case_producer


@dataclass
class _CaseFeatures:
    """Transport only the gains; a runner owns its own Problem and static features."""

    unit_ids: tuple[int, ...]
    initial_objective: float
    gains: tuple[float, ...]
    groups: tuple[str, ...]
    identity: CaseIdentity | None = None

    def __post_init__(self):
        self._problem = None
        self._features = None

    def __reduce__(self):
        # Ray and PPO copy/serialize the configuration for environments and checkpoints.
        # A prepared Problem contains mapping proxies and belongs to its environment.
        return type(self), (self.unit_ids, self.initial_objective, self.gains, self.groups, self.identity)

    def __call__(self, problem, score):
        if self._problem is not problem:
            if problem.units.ids != self.unit_ids or not math.isclose(
                problem.initial_score.objective, self.initial_objective, rel_tol=1e-9
            ):
                raise ValueError("case differs from the case scored for the first gains")
            features = RestorationFeatures(groups=self.groups, attributes=tuple(problem.units.attributes))
            if "first_gain" in self.groups:
                features.supply_first_gains(problem, self.gains)
            self._features = features
            self._problem = problem
        assert self._features is not None
        return self._features(problem, score)


def _load_training_problem(settings, cache_dir=None, identity=None):
    producer = build_case_producer(settings)
    try:
        return load_problem(
            settings.case_folder, settings.budget, producer=producer, cache_dir=cache_dir, case_identity=identity
        )
    except BaseException:
        producer.close()
        raise


def case_problem_factory(settings, run_folder, identity=None):
    """Rebuild the configured producer in the process that owns the problem."""
    return partial(_load_training_problem, settings, run_folder / "footprints", identity)


def load_case_features(run_folder, groups):
    """Read the first launch's gains in the original polygon order."""
    saved = json.loads((run_folder / "first_gains.json").read_bytes())
    digest = saved.get("case_sha256")
    return _CaseFeatures(
        tuple(saved["unit_ids"]),
        saved["empty_objective"],
        tuple(saved["gains"]),
        groups,
        CaseIdentity(digest) if digest else None,
    )


def prepare_case(settings, *, reuse_gains=False):
    """Score each legal singleton once and return the PPO problem and feature callables.

    Gains are in case-file unit order, relative to the empty objective. A zero
    empty objective permits only absolute gains, static rewards and observations
    without first_gain. An unavailable polygon has no legal singleton and its
    gain is zero, as in RestorationFeatures. Continuing from a checkpoint
    passes reuse_gains to read the original gains without rescoring any polygon.
    """
    run_folder = Path(settings.run_folder).resolve()
    if reuse_gains:
        features = load_case_features(run_folder, settings.feature_groups)
        if features.identity is None:
            raise ValueError("first_gains.json lacks the case identity needed to continue training")
        factory = case_problem_factory(settings, run_folder, features.identity)
        with closing(factory()):
            return factory, features
    identity = CaseIdentity()
    factory = case_problem_factory(settings, run_folder, identity)
    with closing(factory()) as problem:
        initial = problem.initial_score
        if initial.objective == 0:
            if settings.reward_scale == "initial_objective":
                raise ValueError("reward_scale='initial_objective' requires a positive empty-plan objective")
            if "first_gain" in settings.feature_groups:
                raise ValueError("feature_groups with first_gain requires a nonzero empty-plan objective")
        unit_ids = problem.units.ids
        assert unit_ids is not None
        gains = [0.0] * len(unit_ids)
        actions = problem.available_actions(initial.plan)
        for action in actions:
            singleton = problem.score(initial.plan.add(action), previous=initial)
            gains[problem.units.index(action[1])] = float(
                (singleton.objective - initial.objective) / (initial.objective or 1.0)
            )
        empty_objective = float(initial.objective)
        record = {
            "scores": len(actions),
            "unit_ids": unit_ids,
            "empty_objective": empty_objective,
            "gains": gains,
            "gain_scale": "relative_to_empty" if initial.objective else "absolute",
            "case_sha256": identity.sha256,
        }
        write_json(run_folder / "first_gains.json", record)
        return factory, _CaseFeatures(unit_ids, empty_objective, tuple(gains), settings.feature_groups, identity)
