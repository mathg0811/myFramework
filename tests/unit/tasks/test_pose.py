from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

from visionarch.adapters.runtime.fake import FakeBackend
from visionarch.apps.testing import ListSource, MemorySink, ScriptedModel, image_observation
from visionarch.modules.guardrails.chain import GuardChain
from visionarch.modules.guardrails.fallback import DefaultFallbackPolicy
from visionarch.modules.guardrails.rules.pose import PersonCap
from visionarch.modules.pipeline.runner import Runner
from visionarch.modules.tasks.pose.rtmpose import RtmPose, crop_transform, decode_simcc
from visionarch.modules.tasks.pose.top_down import TopDownPose
from visionarch.shared.core import (
    TASK_MODELS,
    BackendCapabilities,
    BackendConfig,
    ConfigError,
    DetectionsResult,
    Device,
    GuardContext,
    KeypointsResult,
    NumericalInstability,
    Precision,
    Result,
    TensorLike,
    TensorSpec,
    Verdict,
    VerdictLevel,
    VerdictSource,
)

pytestmark = pytest.mark.unit

W, H, R, K = 192, 256, 2.0, 17


class PoseStub:
    """Puts every keypoint of every crop at crop pixel ``target`` with peak value ``peak``."""

    capabilities = BackendCapabilities(
        devices=frozenset({Device.CPU}), precisions=frozenset({Precision.FP32}), dynamic_shapes=True
    )

    def __init__(
        self,
        target: tuple[int, int] = (96, 128),
        peak: float = 0.8,
        *,
        batch: int = -1,
        names: tuple[str, str] = ("simcc_x", "simcc_y"),
    ) -> None:
        self.input_specs = [TensorSpec("input", (batch, 3, H, W), np.float32)]
        self.output_specs = [
            TensorSpec(names[0], (batch, K, int(W * R)), np.float32),
            TensorSpec(names[1], (batch, K, int(H * R)), np.float32),
        ]
        self.target, self.peak, self.names = target, peak, names
        self.batches: list[np.ndarray] = []

    def load(self, config: BackendConfig) -> None: ...

    def infer(self, inputs: Mapping[str, TensorLike]) -> dict[str, TensorLike]:
        crops = inputs["input"]
        self.batches.append(crops)
        n = len(crops)
        x = np.zeros((n, K, int(W * R)), np.float32)
        y = np.zeros((n, K, int(H * R)), np.float32)
        x[:, :, int(self.target[0] * R)] = self.peak
        y[:, :, int(self.target[1] * R)] = self.peak
        return {self.names[0]: x, self.names[1]: y}

    def warmup(self, iterations: int = 3) -> None: ...

    def close(self) -> None: ...


def _people(boxes: list[list[float]], classes: list[int] | None = None) -> DetectionsResult:
    n = len(boxes)
    return DetectionsResult(
        stream="cam0",
        boxes=np.array(boxes, np.float32).reshape(-1, 4),
        scores=np.linspace(0.9, 0.6, n).astype(np.float32),
        class_ids=np.array(classes or [0] * n, np.int32),
    )


class Detector(ScriptedModel):
    def __init__(self, result: DetectionsResult) -> None:
        super().__init__(output="detections", model_id="det@1")
        self.result = result

    def predict(self, batch: Any) -> list[Any]:
        return [{"detections": self.result} for _ in batch]


class TestGeometry:
    def test_crop_transform_fixes_aspect_and_pads(self) -> None:
        t = crop_transform(np.array([100, 50, 140, 210], np.float32), (W, H), 1.25)
        # height 160 * 1.25 = 200 wins; width follows the 192:256 aspect = 150
        assert (W / t.scale_x, H / t.scale_y) == pytest.approx((150.0, 200.0))
        assert (t.crop_x0, t.crop_y0) == pytest.approx((120 - 75, 130 - 100))
        centre = t.to_original(np.array([[W / 2, H / 2]]))
        np.testing.assert_allclose(centre, [[120, 130]])

    def test_decode_simcc(self) -> None:
        x = np.zeros((1, 2, 8), np.float32)
        y = np.zeros((1, 2, 6), np.float32)
        x[0, 0, 5], y[0, 0, 3] = 0.9, 0.4
        x[0, 1, 1], y[0, 1, 2] = 0.2, 0.7
        points, scores = decode_simcc(x, y, 2.0)
        np.testing.assert_allclose(points[0], [[2.5, 1.5], [0.5, 1.0]])
        np.testing.assert_allclose(scores[0], [0.4, 0.2])


class TestRtmPose:
    def test_keypoints_map_back_to_the_frame(self) -> None:
        stub = PoseStub(target=(96, 128))  # the crop centre
        pose = RtmPose(stub)
        image = image_observation(0, height=360, width=640).image("cam0")
        boxes = np.array([[100, 50, 140, 210], [300, 100, 380, 300]], np.float32)
        result = pose.estimate(image.pixels, "cam0", boxes, np.array([0.9, 0.8], np.float32))
        assert isinstance(result, KeypointsResult) and len(result) == 2
        centres = (boxes[:, :2] + boxes[:, 2:]) / 2
        np.testing.assert_allclose(result.points[:, 0], centres, atol=1e-4)
        assert result.valid.all() and np.allclose(result.point_scores, 0.8)
        assert len(stub.batches) == 1 and stub.batches[0].shape == (2, 3, H, W)  # batched

    def test_unbatched_models_run_per_person_and_outputs_found_by_shape(self) -> None:
        stub = PoseStub(batch=1, names=("out_a", "out_b"))
        pose = RtmPose(stub)
        boxes = np.array([[0, 0, 10, 20], [5, 5, 30, 40], [1, 1, 9, 9]], np.float32)
        pose.estimate(np.zeros((64, 64, 3), np.uint8), "cam0", boxes, np.ones(3, np.float32))
        assert [b.shape[0] for b in stub.batches] == [1, 1, 1]

    def test_fp16_models_get_fp16_crops(self) -> None:
        stub = PoseStub()
        stub.input_specs = [TensorSpec("input", (-1, 3, H, W), np.float16)]
        result = RtmPose(stub).estimate(
            np.zeros((64, 64, 3), np.uint8),
            "cam0",
            np.array([[0, 0, 20, 40]], np.float32),
            np.ones(1, np.float32),
        )
        assert stub.batches[0].dtype == np.float16
        assert RtmPose(stub).model_id == "rtmpose-192x256-fp16"
        assert result.points.dtype == np.float32

    def test_normalization_and_colour_order(self) -> None:
        stub = PoseStub()
        pose = RtmPose(stub, mean=[0, 0, 0], std=[1, 1, 1])
        red_bgr = np.zeros((300, 300, 3), np.uint8)
        red_bgr[..., 2] = 255
        pose.estimate(
            red_bgr, "cam0", np.array([[100, 100, 200, 200]], np.float32), np.ones(1, np.float32)
        )
        crop = stub.batches[0][0]
        assert crop[0, H // 2, W // 2] == 255 and crop[2, H // 2, W // 2] == 0  # RGB order

    def test_low_scores_are_unknown_and_scores_clipped(self) -> None:
        image = np.zeros((64, 64, 3), np.uint8)
        box = np.array([[0, 0, 20, 40]], np.float32)
        missing = RtmPose(PoseStub(peak=-0.5)).estimate(image, "cam0", box, np.ones(1, np.float32))
        assert not missing.valid.any() and (missing.points == 0).all()
        high = RtmPose(PoseStub(peak=3.0)).estimate(image, "cam0", box, np.ones(1, np.float32))
        assert high.point_scores.max() == 1.0

    def test_no_persons_and_numeric_failure(self) -> None:
        empty = RtmPose(PoseStub()).estimate(
            np.zeros((8, 8, 3), np.uint8),
            "cam0",
            np.zeros((0, 4), np.float32),
            np.zeros(0, np.float32),
        )
        assert len(empty) == 0
        backend = FakeBackend(
            faults=__import__("visionarch.adapters.runtime.fake", fromlist=["FaultPlan"]).FaultPlan(
                nan_on_calls=frozenset({1})
            )
        )
        backend.load(BackendConfig(model_uri="fake://pose"))
        with pytest.raises(NumericalInstability):
            RtmPose(backend).estimate(
                np.zeros((32, 32, 3), np.uint8),
                "cam0",
                np.array([[0, 0, 8, 8]], np.float32),
                np.ones(1, np.float32),
            )

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            (lambda s: setattr(s, "output_specs", s.output_specs[:1]), "two SimCC outputs"),
            (
                lambda s: setattr(
                    s, "input_specs", [TensorSpec("input", (-1, 3, -1, -1), np.float32)]
                ),
                "static size",
            ),
            (
                lambda s: setattr(
                    s,
                    "output_specs",
                    [
                        TensorSpec("a", (-1, K, 10), np.float32),
                        TensorSpec("b", (-1, K, 11), np.float32),
                    ],
                ),
                "cannot identify",
            ),
            (
                lambda s: setattr(
                    s,
                    "output_specs",
                    [
                        TensorSpec("simcc_x", (-1, 5, 384), np.float32),
                        TensorSpec("simcc_y", (-1, 5, 512), np.float32),
                    ],
                ),
                "keypoints",
            ),
        ],
    )
    def test_contract_errors(self, change: Any, message: str) -> None:
        stub = PoseStub()
        change(stub)
        with pytest.raises(ConfigError, match=message):
            RtmPose(stub)
        with pytest.raises(ConfigError, match="invalid padding"):
            RtmPose(PoseStub(), padding=0)


class TestTopDownPose:
    def _model(self, detections: DetectionsResult, guards: list[Any] | None = None) -> TopDownPose:
        return TopDownPose(PoseStub(), detector=Detector(detections), person_guards=guards)

    def test_outputs_and_person_filtering(self) -> None:
        model = self._model(
            _people([[0, 0, 20, 40], [5, 5, 15, 15], [30, 0, 50, 40]], classes=[0, 32, 0])
        )
        assert model.output_spec == {"detections": "detections", "pose": "keypoints"}
        assert model.model_id == "top_down[det@1+rtmpose-192x256]"
        [prediction] = model.predict([image_observation(0)])
        assert len(prediction["detections"]) == 3  # type: ignore[arg-type]  # passed through unchanged
        assert len(prediction["pose"]) == 2  # type: ignore[arg-type]  # persons only
        assert model.take_verdicts() == [[]] and model.take_verdicts() == []
        assert isinstance(model, VerdictSource)

    def test_person_guards_run_between_models_and_their_verdicts_reach_the_record(self) -> None:
        boxes = [[i * 5.0, 0.0, i * 5.0 + 4, 30.0] for i in range(5)]
        model = self._model(_people(boxes), guards=[PersonCap(max_persons=2)])
        sink = MemorySink()
        runner = Runner(
            source=ListSource([image_observation(i) for i in range(3)]),
            model=model,
            guard=GuardChain(),
            sinks=[sink],
            fallback=DefaultFallbackPolicy(),
        )
        runner.run()
        record = sink.records[0]
        assert len(record.predictions["pose"]) == 2  # type: ignore[arg-type]
        [verdict] = record.verdicts
        assert verdict.rule_id == "person_cap" and verdict.output == "persons"

    def test_rejecting_guard_empties_the_pose(self) -> None:
        class Reject:
            rule_id = "no_people"
            applies_to = frozenset({"detections"})

            def check(self, output: str, result: Result, ctx: GuardContext) -> Verdict:
                return Verdict(
                    level=VerdictLevel.REJECTED, rule_id="no_people", output=output, reasons=("x",)
                )

        class TextOnly:
            rule_id = "text_only"
            applies_to = frozenset({"text"})

        model = self._model(_people([[0, 0, 10, 30]]), guards=[TextOnly(), Reject()])
        [prediction] = model.predict([image_observation(0)])
        assert len(prediction["pose"]) == 0  # type: ignore[arg-type]

    def test_assembly_errors(self) -> None:
        not_a_detector = ScriptedModel(output="other")
        with pytest.raises(ConfigError, match="detections output"):
            TopDownPose(PoseStub(), detector=not_a_detector)
        with pytest.raises(ConfigError, match="must differ"):
            TopDownPose(PoseStub(), detector=Detector(_people([])), pose_output="detections")

    def test_registered(self) -> None:
        assert TASK_MODELS.get("top_down_pose") is TopDownPose
