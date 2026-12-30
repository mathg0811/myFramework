"""Run configuration and the pipeline it describes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from visionarch.adapters.metrics import RunMetrics
from visionarch.apps.parts import ANALYZERS, Workshop
from visionarch.apps.settings import Entry, File, Section
from visionarch.modules.execution import Pipeline, RunPlan
from visionarch.modules.safety import FallbackPlan
from visionarch.shared.types import ActionSpace


class Space(Section):
    """Limits of an actuator."""

    name: str
    names: tuple[str, ...]
    units: tuple[str, ...]
    low: tuple[float, ...]
    high: tuple[float, ...]
    max_rate_per_s: tuple[float, ...]


class Control(Section):
    """Closed loop. The actuator is the source itself, as in a simulator, or a part of its own."""

    space: Space
    policy: Entry
    actuator: Entry | None = None


class RunConfig(File):
    """One run."""

    source: Entry | None = None  # absent when an HTTP server supplies the observations
    predict: Entry
    heads: tuple[str, ...]
    fallback: FallbackPlan
    spare: Entry | None = None
    rules: tuple[Entry, ...] = ()
    analyzers: tuple[Entry, ...] = ()
    control: Control | None = None
    history: int = 1
    timeout_s: float | None = None
    deadline_s: float | None = None
    sinks: tuple[Entry, ...] = ()
    report: str = ""


@dataclass(frozen=True, slots=True, eq=False)
class Assembled:
    """Everything a run or a server needs, except the source and the sinks."""

    pipeline: Pipeline
    plan: RunPlan
    metrics: RunMetrics


def assemble(config: RunConfig, workshop: Workshop, source: Any = None) -> Assembled:
    """Build the parts; ``source`` serves as the actuator when none is named."""
    metrics, acting = RunMetrics(), {}
    if (control := config.control) is not None:
        space = control.space
        limits = {k: np.array(getattr(space, k)) for k in ("low", "high", "max_rate_per_s")}
        acting = {
            "policy": workshop.part(control.policy, {}),
            "space": ActionSpace(space.name, space.names, space.units, **limits),
            "actuator": workshop.part(control.actuator, {}) if control.actuator else source,
        }
    # Small parts first: their mistakes show before a model is loaded.
    pipeline = Pipeline(
        rules=tuple(workshop.part(entry, {}) for entry in config.rules),
        analyzers=tuple(workshop.part(entry, dict(ANALYZERS)) for entry in config.analyzers),
        heads=config.heads,
        predict=workshop.predict_port(config.predict),
        metrics=metrics,
        spare=workshop.predict_port(config.spare) if config.spare else None,
        **acting,
    )
    plan = RunPlan(config.fallback, config.history, config.timeout_s, config.deadline_s)
    return Assembled(pipeline, plan, metrics)
