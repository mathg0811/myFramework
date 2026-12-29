"""Typed configuration schema (D-017); pydantic stays inside ``visionarch.apps.config`` (DP-6).

A component section names a registered implementation with ``type`` and passes every other key to
its constructor, where it is validated against the constructor's type hints (see ``assemble.py``).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from visionarch.shared.core.types import Device, Precision


class ComponentConfig(BaseModel):
    """``type`` selects a registered implementation; all other keys are constructor arguments."""

    model_config = ConfigDict(extra="allow", frozen=True)

    type: str = Field(min_length=1)

    @property
    def kwargs(self) -> dict[str, Any]:
        """Constructor arguments (every key except ``type``)."""
        return dict(self.model_extra or {})


class BackendSection(BaseModel):
    """Which runtime runs the model, and how (``BackendConfig``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: str = Field(min_length=1)
    model_uri: str = Field(min_length=1)
    device: Device = Device.CPU
    precision: Precision = Precision.FP32
    device_index: int = Field(default=0, ge=0)
    options: dict[str, Any] = Field(default_factory=dict)


class ModelSection(ComponentConfig):
    """A task model; a declared ``backend`` is built, loaded, and injected as ``backend``."""

    backend: BackendSection | None = None


class RunnerSection(BaseModel):
    """Pipeline tuning (see ``RunnerOptions``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    queue_size: int = Field(default=8, ge=1)
    policy: Literal["block", "drop_oldest", "drop_newest"] = "block"
    history_size: int = Field(default=8, ge=0)
    max_consecutive_source_errors: int = Field(default=10, ge=0)
    max_observations: int | None = Field(default=None, ge=1)


class PipelineConfig(BaseModel):
    """A complete pipeline. Versioned (DP-9): unsupported versions are rejected."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    plugins: list[str] = Field(default_factory=list)
    source: ComponentConfig
    model: ModelSection
    fallback_model: ModelSection | None = None
    guardrails: list[ComponentConfig] = Field(default_factory=list)
    shields: dict[str, ComponentConfig] = Field(default_factory=dict)
    fallback: ComponentConfig = ComponentConfig(type="default")
    analyzers: list[ComponentConfig] = Field(default_factory=list)
    sinks: list[ComponentConfig] = Field(min_length=1)
    runner: RunnerSection = RunnerSection()
