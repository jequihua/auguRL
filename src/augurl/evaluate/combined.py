"""Full evaluations from several named producers on one rendered state."""

from collections.abc import Collection, Mapping, Sequence
from contextlib import ExitStack
from types import MappingProxyType
from typing import cast

from .base import CombinedIndicators, Evaluator


def as_evaluator(producers: Evaluator | Sequence[Evaluator]) -> Evaluator:
    """Preserve a single producer's identity and all of its optional capabilities."""
    if not isinstance(producers, Sequence) or callable(getattr(producers, "evaluate", None)):
        return cast(Evaluator, producers)  # Pyright cannot narrow a sequence producer by its dynamic evaluate lookup.
    members = tuple(producers)
    if not members:
        raise ValueError("at least one producer is required")
    if len(members) == 1:
        return members[0]
    return CombinedEvaluator(members)


def check_producer_layers(producer: Evaluator, layers: Mapping) -> None:
    """Check each member against the landscape before any member is prepared."""
    if isinstance(producer, CombinedEvaluator):
        for member in producer.members.values():
            check_producer_layers(member, layers)
        return
    required = getattr(producer, "required_layers", ())
    if (
        not isinstance(required, Collection)
        or isinstance(required, (str, bytes))
        or any(not isinstance(name, str) or not name for name in required)
    ):
        raise ValueError(f"{producer.name}: required_layers must be a collection of nonempty layer names")
    for name in required:
        if name not in layers:
            raise ValueError(f"{producer.name}: missing required layer {name!r}")


def producer_settings(producer, *, require_all=False):
    """Track all reported settings for score reuse. A cache needs every member."""
    if not isinstance(producer, CombinedEvaluator):
        return getattr(producer, "settings", None)
    combined = {}
    for name, member in producer.members.items():
        settings = producer_settings(member, require_all=require_all)
        if isinstance(settings, Mapping):
            combined[name] = tuple(sorted(settings.items()))
        elif require_all:
            return None
    return combined


class CombinedEvaluator:
    name = "combined"

    def __init__(self, members):
        named = {}
        signals = []
        for position, producer in enumerate(members, 1):
            name = getattr(producer, "name", None)
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"producer {position} needs a nonempty name")
            if name in named:
                raise ValueError(f"duplicate producer name: {name}")
            overlap = set(signals).intersection(producer.provides)
            if overlap:
                raise ValueError(f"duplicate signal for {name}: {', '.join(sorted(overlap))}")
            named[name] = producer
            signals.extend(producer.provides)
        self.members = MappingProxyType(named)
        self.provides = tuple(signals)
        self._closed = False

    @property
    def settings(self):
        return producer_settings(self, require_all=True)

    def prepare(self, problem):
        self._closed = False
        for producer in self.members.values():
            producer.prepare(problem)

    def close(self):
        if not self._closed:
            self._closed = True
            with ExitStack() as closers:
                for producer in self.members.values():
                    closers.callback(producer.close)

    def evaluate(self, state):
        readings = ((name, producer.provides, producer.evaluate(state)) for name, producer in self.members.items())
        return CombinedIndicators(readings, state.domain_area)
