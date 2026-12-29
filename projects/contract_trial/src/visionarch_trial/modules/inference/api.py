"""Public entry point of the inference module."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from visionarch_trial.modules.inference._ports import CodecPort, CombinerPort, RuntimePort
from visionarch_trial.shared.errors import (
    ContractViolationError,
    DependencyTimeoutError,
    InvalidInputError,
    InvalidOutputError,
)
from visionarch_trial.shared.types import (
    Array,
    Head,
    ModelArtifact,
    Observation,
    Prediction,
    Stream,
)

PER_REGION_KINDS = frozenset({"keypoints", "keypoints_3d", "classes", "vector"})


@dataclass(frozen=True, slots=True, eq=False)
class Predictor:
    """A loaded model: its artifact, its codec, and the runtime that executes it."""

    artifact: ModelArtifact
    codec: CodecPort
    runtime: RuntimePort


@dataclass(frozen=True, slots=True)
class CascadePlan:
    """Second model runs on the regions the first one found."""

    region_head: str
    image_stream: str
    max_regions: int
    padding: float = 1.0


def predict(
    predictor: Predictor, observations: tuple[Observation, ...], timeout_s: float | None = None
) -> tuple[Prediction, ...]:
    """Run one model once on a batch; results follow the order of the observations."""
    spec = predictor.artifact.spec
    if not observations:
        return ()
    for observation in observations:
        for need in spec.inputs:
            stream = observation.streams.get(need.name)
            if stream is None or stream.kind is not need.kind:
                raise InvalidInputError(f"{spec.name} needs stream {need.name!r} ({need.kind})")
    tensors, context = predictor.codec.encode(observations)
    outputs = predictor.runtime.run(tensors, timeout_s)
    if not all(np.all(np.isfinite(value)) for value in outputs.values()):
        raise InvalidOutputError(f"{spec.name} produced NaN or infinity")
    decoded = predictor.codec.decode(outputs, context)
    promised = {head.name: head.kind for head in spec.heads}
    if len(decoded) != len(observations) or any(
        {name: head.kind for name, head in heads.items()} != promised for heads in decoded
    ):
        raise ContractViolationError(f"{spec.name} did not return the heads of its spec")
    model_id = f"{predictor.artifact.name}@{predictor.artifact.version}"
    return tuple(
        Prediction(model_id, o.source_id, o.seq, o.t, heads)
        for o, heads in zip(observations, decoded, strict=True)
    )


def _crop(image: Stream, box: Array, padding: float) -> tuple[Stream, Array]:
    pixels = np.asarray(image.data)
    centre, half = (box[:2] + box[2:]) / 2, (box[2:] - box[:2]) / 2 * padding
    size = np.array([pixels.shape[1], pixels.shape[0]])
    low = np.clip(np.floor(centre - half), 0, size - 1).astype(int)
    high = np.clip(np.ceil(centre + half), low + 1, size).astype(int)
    intrinsics = None
    if image.intrinsics is not None:
        intrinsics = np.array(image.intrinsics, dtype=np.float64)
        intrinsics[:2, 2] -= low
    crop = pixels[low[1] : high[1], low[0] : high[0]]
    return replace(image, data=crop, intrinsics=intrinsics), low


def _take(head: Head, rows: Array) -> Head:
    spread = head.uncertainty
    return replace(
        head,
        arrays={name: value[rows] for name, value in head.arrays.items()},
        uncertainty=None if spread is None else replace(spread, values=spread.values[rows]),
    )


def _stack(parts: list[Head], offsets: list[Array]) -> Head:
    """One row per region, moved back to the coordinates of the whole image."""
    if any(len(value) != 1 for part in parts for value in part.arrays.values()):
        raise ContractViolationError("the second model must return one row per region")
    arrays = {key: np.concatenate([part.arrays[key] for part in parts]) for key in parts[0].arrays}
    if "xy_px" in arrays:
        arrays["xy_px"] = arrays["xy_px"] + np.stack(offsets)[:, None, :]
    spreads = [part.uncertainty for part in parts if part.uncertainty is not None]
    spread = None
    if len(spreads) == len(parts):
        spread = replace(spreads[0], values=np.concatenate([s.values for s in spreads]))
    return replace(parts[0], arrays=arrays, uncertainty=spread)


def cascade(
    first: Predictor,
    second: Predictor,
    plan: CascadePlan,
    observation: Observation,
    timeout_s: float | None = None,
) -> Prediction:
    """Run the second model on the regions of the first, as one batch, in one time budget."""
    if bad := {h.kind for h in second.artifact.spec.heads} - PER_REGION_KINDS:
        raise InvalidInputError(f"kinds {sorted(bad)} cannot be mapped back from a region")
    began = time.monotonic()
    (base,) = predict(first, (observation,), timeout_s)
    regions = base.heads[plan.region_head]
    order = np.argsort(-regions.arrays["score"], kind="stable")[: plan.max_regions]
    regions = _take(regions, np.sort(order))
    crops: list[Observation] = []
    offsets: list[Array] = []
    for box in regions.arrays["xyxy_px"]:
        crop, offset = _crop(observation.streams[plan.image_stream], box, plan.padding)
        streams = {**observation.streams, plan.image_stream: crop}
        crops.append(replace(observation, streams=streams))
        offsets.append(offset)
    left = None if timeout_s is None else timeout_s - (time.monotonic() - began)
    if left is not None and left <= 0:
        raise DependencyTimeoutError("the first model used the whole time budget")
    local = predict(second, tuple(crops), left)
    names = [head.name for head in second.artifact.spec.heads] if local else []
    added = {name: _stack([p.heads[name] for p in local], offsets) for name in names}
    members = (base.model_id, f"{second.artifact.name}@{second.artifact.version}")
    heads = {**base.heads, plan.region_head: regions, **added}
    return replace(base, model_id="+".join(members), heads=heads, members=members)


def combine(
    predictions: tuple[Prediction, ...], combiners: Mapping[str, CombinerPort]
) -> Prediction:
    """Merge predictions of several models for the same observation into one."""
    if not predictions or len({(p.source_id, p.seq) for p in predictions}) != 1:
        raise InvalidInputError("combine needs predictions of one observation")
    heads: dict[str, Head] = {}
    for name in dict.fromkeys(name for p in predictions for name in p.heads):
        found = tuple(p.heads[name] for p in predictions if name in p.heads)
        if len(found) > 1 and name not in combiners:
            raise InvalidInputError(f"head {name!r} has {len(found)} sources and no combiner")
        heads[name] = combiners[name].combine(found) if len(found) > 1 else found[0]
    members = tuple(p.model_id for p in predictions)
    return replace(predictions[0], model_id="+".join(members), heads=heads, members=members)
