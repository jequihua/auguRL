"""An immutable set of choices; feasibility is checked when applying or rendering."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .units import as_id

Action = tuple[str, int]


@dataclass(frozen=True)
class Plan:
    choices: frozenset[Action] = frozenset()

    if TYPE_CHECKING:
        # The generated initializer accepts any iterable that __post_init__ freezes.
        def __init__(self, choices: Iterable[Action] = frozenset()) -> None: ...

    def __post_init__(self):
        choices = []
        for action in self.choices:
            if not isinstance(action, tuple) or len(action) != 2:
                raise ValueError("a choice must be an (intervention, unit ID) pair")
            name, unit_id = action
            if not isinstance(name, str) or not name:
                raise ValueError("intervention name must be a nonempty string")
            choices.append((name, as_id(unit_id)))
        object.__setattr__(self, "choices", frozenset(choices))

    def add(self, action: Action) -> "Plan":
        """Return the union; use apply_action to check eligibility and budgets."""
        return Plan(self.choices | Plan((action,)).choices)
