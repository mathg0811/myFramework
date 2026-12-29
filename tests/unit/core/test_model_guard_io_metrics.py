from __future__ import annotations

import json
from collections.abc import Callable

import numpy as np
import pytest

from visionarch.adapters.telemetry.memory import InMemoryMetrics
from visionarch.shared.core import (
    NULL_METRICS,
    ActionResult,
    BackendConfig,
    ConfigError,
    ContractViolation,
    DetectionsResult,
    GuardContext,
    Image,
    ImageTransform,
    Metrics,
    Observation,
    ResultRecord,
    SourceInfo,
    SpanTimer,
    Timestamp,
    Verdict,
    VerdictLevel,
    require_action_shields,
    worst,
)

pytestmark = pytest.mark.unit


class TestImageTransform:
    def test_round_trip_is_sub_half_pixel(self) -> None:
        # letterbox 1920x1080 -> 640x640, plus a crop origin (top-down pose)
        scale = 640 / 1920
        transform = ImageTransform(
            scale_x=scale, scale_y=scale, pad_x=0.0, pad_y=(640 - 1080 * scale) / 2,
            crop_x0=12.0, crop_y0=7.0,
        )  # fmt: skip
        points = np.random.default_rng(0).random((100, 17, 2)) * [1920, 1080]
        back = transform.to_original(transform.to_model(points))
        assert np.max(np.abs(back - points)) < 0.5

    def test_boxes_to_original(self) -> None:
        transform = ImageTransform(scale_x=0.5, scale_y=0.5, pad_x=10.0, pad_y=0.0)
        boxes = np.array([[10.0, 0.0, 20.0, 5.0]])
        np.testing.assert_allclose(transform.boxes_to_original(boxes), [[0.0, 0.0, 20.0, 10.0]])

    def test_identity_default_and_validation(self) -> None:
        points = np.array([[3.0, 4.0]])
        np.testing.assert_allclose(ImageTransform().to_original(points), points)
        with pytest.raises(ContractViolation):
            ImageTransform(scale_x=0.0)


def test_backend_config_validation() -> None:
    config = BackendConfig(model_uri="file://m.onnx", options={"threads": 2})
    with pytest.raises(TypeError):
        config.options["threads"] = 4  # type: ignore[index]
    with pytest.raises(ContractViolation):
        BackendConfig(model_uri="")
    with pytest.raises(ContractViolation):
        BackendConfig(model_uri="x", device_index=-1)


class TestVerdicts:
    def test_worst(self) -> None:
        assert worst([]) is VerdictLevel.PASS
        assert worst([VerdictLevel.FLAGGED, VerdictLevel.PASS]) is VerdictLevel.FLAGGED
        assert worst(list(VerdictLevel)) is VerdictLevel.REJECTED
        assert VerdictLevel.REJECTED.severity == 2

    def test_non_pass_needs_a_reason(self) -> None:
        Verdict(level=VerdictLevel.PASS, rule_id="r", output="o")
        with pytest.raises(ContractViolation):
            Verdict(level=VerdictLevel.FLAGGED, rule_id="r", output="o")

    def test_to_dict(self) -> None:
        refined = DetectionsResult.empty("cam0")
        verdict = Verdict(
            level=VerdictLevel.FLAGGED, rule_id="count_cap", output="det", reasons=("too many",),
            refined=refined,
        )  # fmt: skip
        assert verdict.to_dict() == {
            "level": "flagged",
            "rule_id": "count_cap",
            "output": "det",
            "reasons": ["too many"],
            "refined": True,
        }

    def test_guard_context(self, observation_factory: Callable[..., Observation]) -> None:
        ctx = GuardContext(observation=observation_factory(), model_id="m")
        assert ctx.history == ()


class TestActionShieldRequirement:
    def test_action_output_without_shield_fails_assembly(self) -> None:
        with pytest.raises(ConfigError, match="no ActionShield"):
            require_action_shields({"action": ActionResult.kind, "why": "text"}, {})

    def test_shield_on_non_action_output_fails_assembly(self) -> None:
        with pytest.raises(ConfigError, match="not an action output"):
            require_action_shields({"pose": "keypoints"}, {"pose": object()})  # type: ignore[dict-item]

    def test_shielded_actions_pass(self) -> None:
        require_action_shields({"action": "action"}, {"action": object()})  # type: ignore[dict-item]
        require_action_shields({"pose": "keypoints"}, {})


class TestIo:
    def test_source_info(self) -> None:
        info = SourceInfo(source_id="v", streams={"cam0": Image}, nominal_rate_hz=30.0, length=10)
        assert dict(info.streams) == {"cam0": Image}
        with pytest.raises(ContractViolation):
            SourceInfo(source_id="", streams={"cam0": Image})
        with pytest.raises(ContractViolation):
            SourceInfo(source_id="v", streams={})

    def test_result_record_serializes_to_json(self) -> None:
        record = ResultRecord(
            obs_id=3,
            source_id="v",
            t=Timestamp(5, "cam0"),
            model_id="fake@1/fp32",
            predictions={"det": DetectionsResult.empty("cam0")},
            verdicts=(Verdict(level=VerdictLevel.PASS, rule_id="r", output="det"),),
            timings_s={"infer": 0.01},
        )
        data = json.loads(json.dumps(record.to_dict()))
        assert data["predictions"]["det"]["kind"] == "detections"
        assert data["verdicts"][0]["level"] == "pass"
        assert data["t"] == {"t_ns": 5, "clock": "cam0"}


class TestMetrics:
    def test_null_metrics_accepts_everything(self) -> None:
        assert isinstance(NULL_METRICS, Metrics)
        NULL_METRICS.timing("a", 1.0, k="v")
        NULL_METRICS.gauge("b", 2.0)
        NULL_METRICS.count("c")
        with NULL_METRICS.span("d"):
            pass

    def test_span_timer_records_even_on_error(self) -> None:
        metrics = InMemoryMetrics()
        with pytest.raises(RuntimeError), SpanTimer(metrics, "stage.x", {"k": "v"}):
            raise RuntimeError("boom")
        [sample] = metrics.samples
        assert sample.kind == "timing"
        assert sample.name == "stage.x"
        assert sample.value >= 0.0
        assert sample.tags == {"k": "v"}


def test_ensure_finite() -> None:
    from visionarch.shared.core import NumericalInstability, ensure_finite

    ensure_finite({"a": np.zeros(3, np.float32), "ids": np.array([1, 2])})
    with pytest.raises(NumericalInstability, match="'a'"):
        ensure_finite({"a": np.array([0.0, np.nan], np.float32)})
