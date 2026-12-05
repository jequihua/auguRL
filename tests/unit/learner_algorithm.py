"""Stand in for an algorithm whose saved policy comes from its local learner."""

from types import SimpleNamespace
from unittest.mock import Mock


def algorithm_with_learner(module=None):
    """Return a stand-in that exposes the policy through its learner group."""
    from ray.rllib.core import DEFAULT_MODULE_ID

    learner = SimpleNamespace(module={DEFAULT_MODULE_ID: Mock() if module is None else module})

    def foreach_learner(function):
        result = function(learner)
        return [SimpleNamespace(get=lambda: result)]

    algorithm = Mock()
    algorithm.get_module.side_effect = AssertionError("policy must come from the learner")
    algorithm.learner_group.foreach_learner.side_effect = foreach_learner
    return algorithm
