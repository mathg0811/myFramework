"""A detection task model for the ``fake://detector`` tensor contract.

It exercises the whole model boundary — letterbox, backend, numeric check, inverse geometry, result
construction — with outputs that look like a detector's but carry no meaning. Real detectors (YOLOX,
RT-DETR) replace it in M2 with the same structure.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from visionarch.modules.tasks.common.letterbox import letterbox, to_nchw_float
from visionarch.shared.core.backend import InferenceBackend
from visionarch.shared.core.errors import ConfigError
from visionarch.shared.core.metrics import NULL_METRICS, Metrics
from visionarch.shared.core.model import TASK_MODELS, ImageTransform, ensure_finite
from visionarch.shared.core.observation import Image, Observation, ObservationSpec, StreamSpec
from visionarch.shared.core.results import DetectionsResult, Prediction
from visionarch.shared.core.types import TensorLike

_INPUT = "images"
_OUTPUTS = ("boxes", "scores", "class_ids")


class FakeDetector:
    """Detections from any backend speaking the fake detector contract.

    Contract: input ``images`` ``(N, 3, H, W)`` float32 in ``[0, 1]``; outputs ``boxes`` ``(N, K,
        4)``
    normalized ``x1, y1, x2, y2``, ``scores`` ``(N, K)``, ``class_ids`` ``(N, K)``.

    Args:
        backend: Loaded backend (injected by the assembler).
        stream: Image stream to read.
        input_size: Model input ``(width, height)``.
        output: Name of the output in the prediction.
        labels: Optional class id → name mapping.
        num_classes: Fold class ids into ``[0, num_classes)`` (``1`` makes every box a person).
        metrics: Metrics sink.
    """

    def __init__(
        self,
        backend: InferenceBackend,
        *,
        stream: str = "cam0",
        input_size: tuple[int, int] = (320, 320),
        output: str = "detections",
        labels: dict[int, str] | None = None,
        num_classes: int | None = None,
        metrics: Metrics = NULL_METRICS,
    ) -> None:
        inputs = {spec.name for spec in backend.input_specs}
        outputs = {spec.name for spec in backend.output_specs}
        if _INPUT not in inputs or not set(_OUTPUTS) <= outputs:
            raise ConfigError(
                f"fake_detector needs input {_INPUT!r} and outputs {list(_OUTPUTS)}; "
                f"backend has inputs {sorted(inputs)} and outputs {sorted(outputs)}"
            )
        if min(input_size) < 1:
            raise ConfigError(f"fake_detector input_size must be positive, got {input_size}")
        if num_classes is not None and num_classes < 1:
            raise ConfigError("fake_detector num_classes must be >= 1")
        self._num_classes = num_classes
        self._backend = backend
        self._stream = stream
        self._size = input_size
        self._output = output
        self._labels = labels or {}
        self._metrics = metrics
        self.model_id = f"fake_detector-{input_size[0]}x{input_size[1]}"
        self.input_spec = ObservationSpec((StreamSpec(stream, Image),))
        self.output_spec: Mapping[str, str] = {output: DetectionsResult.kind}

    def predict(self, batch: Sequence[Observation]) -> list[Prediction]:
        """Letterbox → backend → numeric check → original-frame detections."""
        with self._metrics.span("model.preprocess_s", model=self.model_id):
            prepared = [letterbox(obs.image(self._stream).pixels, self._size) for obs in batch]
            tensor = to_nchw_float([image for image, _ in prepared])
        with self._metrics.span("model.infer_s", model=self.model_id):
            outputs = self._backend.infer({_INPUT: tensor})
        ensure_finite(outputs)
        return [
            {self._output: self._detections(outputs, i, transform)}
            for i, (_, transform) in enumerate(prepared)
        ]

    def _detections(
        self, outputs: Mapping[str, TensorLike], index: int, transform: ImageTransform
    ) -> DetectionsResult:
        width, height = self._size
        boxes = outputs["boxes"][index] * np.array([width, height, width, height], np.float32)
        return DetectionsResult(
            stream=self._stream,
            boxes=transform.boxes_to_original(boxes).astype(np.float32),
            scores=outputs["scores"][index],
            class_ids=(
                outputs["class_ids"][index] % self._num_classes
                if self._num_classes
                else outputs["class_ids"][index]
            ).astype(np.int32),
            labels=self._labels,
        )


TASK_MODELS.add("fake_detector", FakeDetector)
