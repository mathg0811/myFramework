"""Builds parts from configuration entries, for the framework's own parts and a project's."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from typing import Any

from visionarch_trial.shared.errors import InvalidInputError


def build_part(
    entry: Mapping[str, Any], known: Mapping[str, Callable[..., object]], project: str
) -> object:
    """Build one part. type is a known name, or "<module>:<Name>" inside the project package."""
    if set(entry) - {"type", "params"} or "type" not in entry:
        raise InvalidInputError(f"an entry has 'type' and 'params', not {sorted(entry)}")
    name = str(entry["type"])
    module_name, colon, symbol = name.partition(":")
    if colon:
        if module_name.split(".")[0] != project:
            raise InvalidInputError(f"{name} is outside the project package {project!r}")
        factory = getattr(importlib.import_module(module_name), symbol, None)
    else:
        factory = known.get(name)
    if factory is None:
        raise InvalidInputError(f"unknown type {name!r}; known: {sorted(known)}")
    try:
        part: object = factory(**entry.get("params", {}))
    except TypeError as error:
        raise InvalidInputError(f"{name}: {error}") from error
    return part
