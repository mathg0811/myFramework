"""Load and validate pipeline configs. Every problem becomes one :class:`ConfigError` (DP-2)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from visionarch.apps.config.schema import PipelineConfig
from visionarch.shared.core.errors import ConfigError


def format_validation_error(error: ValidationError, where: str) -> str:
    """One line per problem, with the dotted path of the offending key."""
    lines = [f"{where}: invalid configuration"]
    for item in error.errors():
        location = ".".join(str(part) for part in item["loc"]) or "<root>"
        lines.append(f"  {location}: {item['msg']}")
    return "\n".join(lines)


def parse_config(data: Mapping[str, Any], *, where: str = "config") -> PipelineConfig:
    """Validate an already-parsed mapping."""
    try:
        return PipelineConfig.model_validate(dict(data))
    except ValidationError as exc:
        raise ConfigError(format_validation_error(exc, where)) from None


def load_config(path: str | Path) -> PipelineConfig:
    """Read a YAML pipeline config from ``path``."""
    file = Path(path)
    try:
        text = file.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config {file}: {exc}") from None
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{file}: not valid YAML: {exc}") from None
    if not isinstance(data, Mapping):
        raise ConfigError(f"{file}: a pipeline config must be a mapping at the top level")
    return parse_config(data, where=str(file))


def with_source(config: PipelineConfig, source: Mapping[str, Any]) -> PipelineConfig:
    """A copy of ``config`` reading from another source section (validated like a file).

    Tools that run one pipeline over many inputs (e.g. pseudo-labelling every clip of a dataset)
    swap the source and keep everything else.

    Raises:
        ConfigError: If the new section is invalid.
    """
    data = config.model_dump(mode="json", exclude_none=True)
    data["source"] = dict(source)
    return parse_config(data, where="config (source replaced)")
