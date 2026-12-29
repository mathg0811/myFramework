"""Neutral JSON form of the shared types."""

from __future__ import annotations

import hashlib
import json
import types
import typing
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from typing import Any, TypeVar, cast

import numpy as np

from visionarch_trial.shared.errors import InvalidInputError

SCHEMA_VERSION = 1
T = TypeVar("T")


def to_plain(value: object) -> object:
    """Convert a shared type to JSON-compatible values, arrays with their dtype and shape."""
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: to_plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, np.ndarray):
        return {"dtype": str(value.dtype), "shape": list(value.shape), "data": value.tolist()}
    if isinstance(value, Mapping):
        return {str(key): to_plain(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [to_plain(item) for item in value]
    return value


def _from_plain(kind: Any, plain: Any) -> Any:
    origin, args = typing.get_origin(kind), typing.get_args(kind)
    if origin is typing.Union or origin is types.UnionType:
        inner = next(arg for arg in args if arg is not type(None))
        return None if plain is None else _from_plain(inner, plain)
    if origin is np.ndarray:
        return np.array(plain["data"], dtype=plain["dtype"]).reshape(plain["shape"])
    if origin is tuple:
        return tuple(_from_plain(args[0], item) for item in plain)
    if origin is Mapping:
        return {key: _from_plain(args[1], item) for key, item in plain.items()}
    if is_dataclass(kind):
        hints = typing.get_type_hints(kind)
        if set(plain) != set(hints):
            raise InvalidInputError(f"fields {sorted(plain)} do not fit the type")
        return cast(Any, kind)(**{key: _from_plain(hints[key], plain[key]) for key in hints})
    return kind(plain) if isinstance(kind, type) and issubclass(kind, Enum) else plain


def to_document(value: object) -> str:
    """JSON text with a schema version."""
    return json.dumps({"schema_version": SCHEMA_VERSION, "content": to_plain(value)})


def from_document(kind: type[T], text: str) -> T:
    """Rebuild a shared type; another schema version is an error, never a guess."""
    document = json.loads(text)
    if document.get("schema_version") != SCHEMA_VERSION:
        raise InvalidInputError(f"schema_version {document.get('schema_version')} is unknown")
    return cast(T, _from_plain(kind, document["content"]))


def content_sha256(value: object) -> str:
    """Hash of the canonical JSON form."""
    text = json.dumps(to_plain(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()
