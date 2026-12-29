from __future__ import annotations

import numpy as np
import pytest

from visionarch.adapters.runtime.fake import FAKE_MODELS, FakeBackend, FaultPlan
from visionarch.apps.testing import image_observation
from visionarch.modules.tasks.common.letterbox import letterbox, to_nchw_float
from visionarch.modules.tasks.fake_detector import FakeDetector
from visionarch.shared.core import (
    TASK_MODELS,
    BackendConfig,
    ConfigError,
    ContractViolation,
    DetectionsResult,
    NumericalInstability,
)

pytestmark = pytest.mark.unit


class TestLetterbox:
    @pytest.mark.parametrize(("h", "w"), [(48, 64), (64, 48), (100, 100), (7, 300)])
    def test_geometry_round_trip(self, h: int, w: int) -> None:
        pixels = np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)
        out, transform = letterbox(pixels, (32, 40))
        assert out.shape == (40, 32, 3)
        corners = np.array([[0.0, 0.0], [w, h]])
        mapped = transform.to_model(corners)
        assert np.all(mapped >= -0.5) and np.all(mapped <= [32.5, 40.5])
        np.testing.assert_allclose(transform.to_original(mapped), corners, atol=1e-6)

    def test_content_lands_in_the_unpadded_area(self) -> None:
        pixels = np.full((10, 20, 3), 200, np.uint8)
        out, transform = letterbox(pixels, (20, 20), pad_value=0)
        assert transform.pad_y == 5 and transform.pad_x == 0
        assert out[5:15].min() == 200 and out[:5].max() == 0

    def test_invalid(self) -> None:
        with pytest.raises(ContractViolation):
            letterbox(np.zeros((4, 4, 3), np.uint8), (0, 4))
        with pytest.raises(ContractViolation):
            to_nchw_float([])

    def test_tensor_layout(self) -> None:
        tensor = to_nchw_float([np.full((4, 6, 3), 255, np.uint8)] * 2)
        assert tensor.shape == (2, 3, 4, 6) and tensor.dtype == np.float32
        assert tensor.max() == 1.0


def _detector(**faults: object) -> FakeDetector:
    backend = FakeBackend(faults=FaultPlan(**faults) if faults else None)  # type: ignore[arg-type]
    backend.load(BackendConfig(model_uri="fake://detector"))
    return FakeDetector(backend, input_size=(32, 32), labels={0: "person"})


class TestFakeDetector:
    def test_registered_and_contract(self) -> None:
        assert TASK_MODELS.get("fake_detector") is FakeDetector
        detector = _detector()
        assert detector.output_spec == {"detections": "detections"}
        [prediction] = detector.predict([image_observation(0, height=48, width=64)])
        result = prediction["detections"]
        assert isinstance(result, DetectionsResult)
        boxes_spec = dict((s.name, s) for s in FAKE_MODELS["detector"][1])["boxes"]
        assert len(result) == boxes_spec.shape[1]
        assert result.labels == {0: "person"}
        # normalized boxes cover the whole model input, padding included: they map back into the
        # model input's extent in original pixels, maybe outside the frame (guardrail matter, DP-3)
        _, transform = letterbox(np.zeros((48, 64, 3), np.uint8), (32, 32))
        low, high = transform.to_original(np.array([[0.0, 0.0], [32.0, 32.0]]))
        xy = result.boxes.reshape(-1, 2)
        assert np.all(xy >= low - 1e-3) and np.all(xy <= high + 1e-3)

    def test_batch_is_deterministic(self) -> None:
        detector = _detector()
        batch = [image_observation(i) for i in range(3)]
        first, second = detector.predict(batch), detector.predict(batch)
        for a, b in zip(first, second, strict=True):
            np.testing.assert_array_equal(a["detections"].boxes, b["detections"].boxes)  # type: ignore[attr-defined]

    def test_nan_outputs_become_numerical_instability(self) -> None:
        detector = _detector(nan_on_calls=frozenset({1}))
        with pytest.raises(NumericalInstability):
            detector.predict([image_observation(0)])

    def test_invalid_input_size(self) -> None:
        backend = FakeBackend()
        backend.load(BackendConfig(model_uri="fake://detector"))
        with pytest.raises(ConfigError, match="input_size"):
            FakeDetector(backend, input_size=(0, 32))


class TestFakeBackendConfig:
    def test_needs_specs_or_fake_uri(self) -> None:
        with pytest.raises(ConfigError, match="needs specs"):
            FakeBackend().load(BackendConfig(model_uri="file://model.onnx"))
        with pytest.raises(ContractViolation, match="both input and output"):
            FakeBackend(input_specs=FAKE_MODELS["detector"][0])

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            ({"threads": 2}, "unknown FakeBackend options"),
            ({"faults": [1]}, "must be a mapping"),
            ({"faults": {"boom": 1}}, "unknown fault options"),
            ({"faults": {"delay_s": "slow"}}, "invalid fault options"),
        ],
    )
    def test_invalid_options(self, options: dict[str, object], message: str) -> None:
        with pytest.raises(ConfigError, match=message):
            FakeBackend().load(BackendConfig(model_uri="fake://detector", options=options))
