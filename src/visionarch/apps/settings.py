"""Reading configuration files. Every mistake is reported with its key."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from visionarch.shared.errors import InvalidInputError
from visionarch.shared.types import License, ModelSpec


class Section(BaseModel):
    """Part of a configuration file; unknown keys are errors."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)


class Entry(Section):
    """A replaceable part."""

    type: str
    params: dict[str, Any] = Field(default_factory=dict)


class Machine(Section):
    """Where models run and where files are."""

    root: str = "runs"
    device: str = "cpu"
    threads: int = 0


class File(Section):
    """What every configuration file starts with."""

    schema_version: Literal[1]
    project: str = ""
    machine: Machine = Machine()


class ModelFile(File):
    """An existing model that was not trained here, for example an official download."""

    model: ModelSpec
    version: str
    format: str = "onnx"
    precision: str = "fp32"
    license: License
    license_notes: tuple[str, ...] = ()


F = TypeVar("F", bound=File)


def load(kind: type[F], path: str | Path) -> F:
    """Read and check one file."""
    try:
        content = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return kind.model_validate(content)
    except OSError as error:
        raise InvalidInputError(f"cannot read {path}: {error.strerror}") from error
    except yaml.YAMLError as error:
        raise InvalidInputError(f"{path} is not YAML: {error}") from error
    except ValidationError as error:
        lines = [f"{'.'.join(map(str, e['loc'])) or 'file'}: {e['msg']}" for e in error.errors()]
        raise InvalidInputError(f"{path}: " + "; ".join(lines)) from error
