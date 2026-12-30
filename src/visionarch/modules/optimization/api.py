"""Public entry point of the optimization module."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from visionarch.modules.optimization._ports import OptimizerPort
from visionarch.shared.errors import ContractViolationError, InvalidInputError
from visionarch.shared.funcs.matching import match_boxes
from visionarch.shared.funcs.serialize import content_sha256
from visionarch.shared.types import (
    Array,
    Head,
    Level,
    ModelArtifact,
    Observation,
    OptimizePlan,
    Prediction,
    Verdict,
)

MATCH_IOU = 0.5
UNMATCHED = "unmatched"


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
    """Compare reference and candidate; tolerances are keyed '<head>.<array>'.

    Boxes are first matched by class and overlap. '<head>.unmatched' is the share of boxes that
    may stay without a counterpart; without that key, none may.
    """
    if not pairs:
        raise InvalidInputError("no pairs to compare")
    verdicts = []
    for key in tolerances:
        reason = _objection(pairs, key, tolerances)
        verdicts.append(Verdict(Level.REJECT if reason else Level.ACCEPT, "parity", key, reason))
    return tuple(verdicts)


def _objection(
    pairs: tuple[tuple[Prediction, Prediction], ...], key: str, tolerances: Mapping[str, float]
) -> str:
    """Why the candidate differs too much in one array; empty if it does not."""
    name, _, array = key.partition(".")
    worst, alone, total = 0.0, 0, 0
    for reference, candidate in pairs:
        a, b = reference.heads.get(name), candidate.heads.get(name)
        if a is None or b is None or a.kind != b.kind:
            return f"head is missing or of another kind at seq {reference.seq}"
        rows = _matched(a, b) if a.kind == "boxes" else None
        if rows is not None:
            boxes = len(a.arrays["score"]) + len(b.arrays["score"])
            alone, total = alone + boxes - 2 * len(rows), total + boxes
        if array == UNMATCHED:
            if rows is None:
                raise InvalidInputError(f"{key}: only heads of boxes are matched")
            continue
        found = _difference(a, b, array, rows)
        if isinstance(found, str):
            return f"{found} at seq {reference.seq}"
        worst = max(worst, found)
    share, allowed = alone / total if total else 0.0, tolerances.get(f"{name}.{UNMATCHED}", 0.0)
    if share > allowed:
        return f"{share:.2%} of the boxes have no counterpart, allowed are {allowed:.2%}"
    if array != UNMATCHED and worst > tolerances[key]:
        return f"largest difference {worst:.4g} exceeds {tolerances[key]:.4g}"
    return ""


def _matched(a: Head, b: Head) -> Array:
    x, y = a.arrays, b.arrays
    return match_boxes(x["xyxy_px"], x["class_id"], y["xyxy_px"], y["class_id"], MATCH_IOU)


def _difference(a: Head, b: Head, array: str, rows: Array | None) -> float | str:
    """Largest difference of one array, or why it cannot be compared."""
    if array not in a.arrays or array not in b.arrays:
        return f"array {array!r} is missing"
    x, y = a.arrays[array], b.arrays[array]
    if rows is not None:
        x, y = x[rows[:, 0]], y[rows[:, 1]]
    if x.shape != y.shape:
        return f"shapes {x.shape} and {y.shape} differ"
    return float(np.max(np.abs(x.astype(np.float64) - y))) if x.size else 0.0
