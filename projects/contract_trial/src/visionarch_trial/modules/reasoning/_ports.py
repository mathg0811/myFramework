"""What the reasoning module needs from analyzers and models."""

from collections.abc import Mapping
from typing import Protocol

from visionarch_trial.shared.types import Action, Event, Head, State, Step


class AnalyzerPort(Protocol):
    """Derives values and events over time; built in, or supplied by a project."""

    @property
    def analyzer_id(self) -> str:
        """Unique name."""
        ...

    @property
    def needs(self) -> tuple[str, ...]:
        """Heads or earlier values it reads."""
        ...

    @property
    def gives(self) -> tuple[str, ...]:
        """Values it adds to the state."""
        ...

    def start(self) -> object:
        """Empty memory."""
        ...

    def update(
        self, step: Step, values: Mapping[str, Head], memory: object
    ) -> tuple[object, Mapping[str, Head], tuple[Event, ...]]:
        """New memory, the values it gives, and events that became known."""
        ...

    def finish(self, memory: object) -> tuple[Event, ...]:
        """Events that were still open when the stream ended."""
        ...


class PolicyPort(Protocol):
    """Proposes an action from a state."""

    def propose(self, state: State, step: Step) -> Action | None:
        """A proposal, or None."""
        ...


class WorldModelPort(Protocol):
    """Predicts how a state develops."""

    def predict(self, state: State, action: Action | None, horizon_s: float) -> State:
        """The state after horizon_s."""
        ...
