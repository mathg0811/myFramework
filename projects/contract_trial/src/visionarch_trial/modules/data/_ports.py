"""What the data module needs from adapters."""

from __future__ import annotations

from typing import Protocol

from visionarch_trial.shared.types import FileRef, Label, ReviewItem


class StorePort(Protocol):
    """File storage, local or remote."""

    def put(self, uri: str) -> FileRef:
        """Copy a file into the store and return its content reference."""
        ...


class LabelToolPort(Protocol):
    """An external labelling application."""

    def push(self, items: tuple[ReviewItem, ...]) -> str:
        """Create a labelling task and return its ticket."""
        ...

    def pull(self, ticket: str) -> tuple[Label, ...] | None:
        """Finished labels, or None while the task is open."""
        ...
