"""Builders shared by the trial tests."""

import numpy as np

from visionarch_trial.adapters.fakes import Counts, PersonCodec, PoseCodec, Runtime
from visionarch_trial.modules.execution import Pipeline, RunPlan
from visionarch_trial.modules.inference import CascadePlan, Predictor
from visionarch_trial.modules.safety import FallbackPlan
from visionarch_trial.shared.types import (
    FileRef,
    HeadSpec,
    License,
    ModelArtifact,
    ModelSpec,
    Reaction,
    RunRecord,
    StreamKind,
    StreamSpec,
)

RUN = RunRecord("run-1", "train", "0" * 64, "abc", {"device": "cpu"}, ())
IMAGE = (StreamSpec("image", StreamKind.IMAGE),)
TWO_BOXES = {"person": np.array([[10.0, 10, 20, 30, 0.6], [40.0, 10, 50, 30, 0.9]])}
POSE = {"pose": np.array([[0.5, 0.0], [0.5, 1.0]])}
CASCADE = CascadePlan(region_head="person", image_stream="image", max_regions=12)


def artifact(name: str, *heads: HeadSpec, fmt: str = "onnx") -> ModelArtifact:
    spec = ModelSpec(name, "fake", IMAGE, heads)
    return ModelArtifact(
        name, "1", spec, fmt, "fp32", (FileRef(name, "0" * 64, 1),), RUN, License.OPEN
    )


def person(*outcomes: object, heads: tuple[str, ...] = ("person",)) -> Predictor:
    specs = [HeadSpec(name, "boxes") for name in heads]
    return Predictor(artifact("det", *specs), PersonCodec(), Runtime(list(outcomes)))  # type: ignore[arg-type]


def pose(*outcomes: object) -> Predictor:
    model = artifact("pose", HeadSpec("pose", "keypoints"))
    return Predictor(model, PoseCodec(), Runtime(list(outcomes)))  # type: ignore[arg-type]


def fallback(on_transient: Reaction = Reaction.MISS, hold: float = 0.0) -> FallbackPlan:
    return FallbackPlan(2, on_transient, Reaction.MISS, Reaction.STOP, hold)


def plan(on_transient: Reaction = Reaction.MISS, hold: float = 0.0) -> RunPlan:
    return RunPlan(fallback(on_transient, hold), history=5)


def pipeline(predict: object, **parts: object) -> Pipeline:
    return Pipeline(("person",), predict, Counts(), **parts)  # type: ignore[arg-type]
