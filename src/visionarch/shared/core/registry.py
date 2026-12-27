"""Name → implementation registries (`docs/ARCHITECTURE.md` §5.9).

Configs select components by registered name (D-017). Each contract module owns the registry for
its category (e.g. ``BACKENDS`` next to the backend contract), so no central module has to import
everything.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Generic, TypeVar

from visionarch.shared.core.errors import ConfigError

T = TypeVar("T")


class Registry(Generic[T]):
    """A named collection of implementations of one component category.

    Args:
        category: Human-readable category name used in error messages, e.g. ``"backend"``.
    """

    def __init__(self, category: str) -> None:
        self._category = category
        self._items: dict[str, T] = {}

    @property
    def category(self) -> str:
        """Category name of this registry."""
        return self._category

    def add(self, name: str, item: T) -> T:
        """Register ``item`` under ``name``; duplicate names are a configuration error."""
        if not name:
            raise ConfigError(f"{self._category}: registered name must not be empty")
        if name in self._items:
            raise ConfigError(f"{self._category} {name!r} is already registered")
        self._items[name] = item
        return item

    def register(self, name: str) -> Callable[[T], T]:
        """Return a decorator that registers the decorated object under ``name``.

        For classes, prefer ``REGISTRY.add(name, Cls)`` after the class body: the decorator would
        re-type the class as the registry's item type and hide its constructor from type checkers.
        """

        def decorator(item: T) -> T:
            return self.add(name, item)

        return decorator

    def get(self, name: str) -> T:
        """Look up ``name``; unknown names raise :class:`ConfigError` listing the known ones."""
        try:
            return self._items[name]
        except KeyError:
            known = ", ".join(sorted(self._items)) or "none"
            raise ConfigError(f"unknown {self._category} {name!r}; registered: {known}") from None

    def names(self) -> tuple[str, ...]:
        """Registered names in sorted order."""
        return tuple(sorted(self._items))

    def __contains__(self, name: object) -> bool:
        return name in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())

    def __len__(self) -> int:
        return len(self._items)
