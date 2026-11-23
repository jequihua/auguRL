"""Scenario selection independent of Gymnasium's repeated reset seeds."""

from collections.abc import Hashable, Sequence
from numbers import Integral

import numpy as np


def scenario_id_at(run_seed, runner_index, episode_number, scenario_ids: Sequence[Hashable] = range(1_000_000)):
    """Uniform draw with replacement for a zero-based episode on one runner.

    The ordered ID sequence defines the family. It can be a range of millions
    of IDs without allocating a list or constructing any problems. Explicit
    reset choices consume an episode number too; reset seeds never rewind it.
    """
    for value in (run_seed, runner_index, episode_number):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError("scenario key parts must be nonnegative integers")
    if not len(scenario_ids):
        raise ValueError("scenario_ids must not be empty")
    rng = np.random.default_rng(np.random.SeedSequence([int(run_seed), int(runner_index), int(episode_number)]))
    return scenario_ids[int(rng.integers(len(scenario_ids)))]
