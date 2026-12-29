"""Public entry point of the optimization module."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from visionarch_trial.modules.optimization._ports import OptimizerPort
from visionarch_trial.shared.errors import ContractViolationError, InvalidInputError
from visionarch_trial.shared.funcs.serialize import content_sha256
from visionarch_trial.shared.types import (
    Level,
    ModelArtifact,
    Observation,
    OptimizePlan,
    Prediction,
    Verdict,
)


def optimize(
    artifact: ModelArtifact,
    plan: OptimizePlan,
    optimizer: OptimizerPort,
    calibration: tuple[Observation, ...] = (),
) -> ModelArtifact:
    """Return a new artifact; the model definition stays the same."""
    if artifact.format == "torch":
        raise InvalidInputError("export the model first")
    if plan.precision == "int8" and not calibration:
        raise InvalidInputError("int8 needs calibration observations")
    files = optimizer.optimize(artifact, plan, calibration)
    if not files:
        raise ContractViolationError("the optimizer returned no files")
    digest = content_sha256((artifact.version, plan))
    run = replace(
        artifact.run,
        run_id=f"optimize-{digest[:12]}",
        kind="optimize",
        config_sha256=digest,
        inputs=(f"{artifact.name}@{artifact.version}",),
    )
    return replace(
        artifact,
        version=digest[:12],
        format=plan.format,
        precision=plan.precision,
        files=files,
        run=run,
    )


def check_parity(
    pairs: tuple[tuple[Prediction, Prediction], ...], tolerances: Mapping[str, float]
) -> tuple[Verdict, ...]:
    """Compare reference and candidate; tolerances are keyed '<head>.<array>'."""
    if not pairs:
        raise InvalidInputError("no pairs to compare")
    verdicts = []
    for key, tolerance in tolerances.items():
        head, _, array = key.partition(".")
        worst, reason = 0.0, ""
        for reference, candidate in pairs:
            if head not in reference.heads or head not in candidate.heads:
                reason = f"head is missing at seq {reference.seq}"
                break
            a, b = reference.heads[head].arrays[array], candidate.heads[head].arrays[array]
            if a.shape != b.shape:
                reason = f"shapes differ at seq {reference.seq}: {a.shape}, {b.shape}"
                break
            if a.size:
                worst = max(worst, float(np.max(np.abs(a - b))))
        if not reason and worst > tolerance:
            reason = f"largest difference {worst:.4g} exceeds {tolerance:.4g}"
        verdicts.append(Verdict(Level.REJECT if reason else Level.ACCEPT, "parity", key, reason))
    return tuple(verdicts)
