"""YOLOX detector over the official ONNX export (D-005, `models://yolox-s`, `models://yolox-nano`).

Contract of the official export: input ``images`` ``(1, 3, H, W)`` float32, BGR, raw 0-255 values,
content aligned top-left and padded with 114; output ``(1, A, 5 + C)`` with grid-relative centres,
log sizes, and sigmoid objectness / class scores for anchors of strides 8, 16, and 32. The input
size is read from the model, so config and model cannot disagree (DP-2).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from visionarch.modules.tasks.common.letterbox import letterbox, to_nchw_float
from visionarch.modules.tasks.common.precision import precision_tag
from visionarch.modules.tasks.detection.coco import COCO80
from visionarch.shared.core.backend import InferenceBackend
from visionarch.shared.core.errors import ConfigError
from visionarch.shared.core.metrics import NULL_METRICS, Metrics
from visionarch.shared.core.model import TASK_MODELS, ImageTransform, ensure_finite
from visionarch.shared.core.observation import Image, Observation, ObservationSpec, StreamSpec
from visionarch.shared.core.results import DetectionsResult, Prediction
from visionarch.shared.ops.boxes import nms

STRIDES = (8, 16, 32)


def yolox_grids(width: int, height: int, strides: Sequence[int] = STRIDES) -> NDArray[np.float32]:
    """Per-anchor ``(grid_x, grid_y, stride)`` rows in the order of the YOLOX output."""
    rows = []
    for stride in strides:
        ys, xs = np.meshgrid(np.arange(height // stride), np.arange(width // stride), indexing="ij")
        cells = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, stride)], axis=1)
        rows.append(cells)
    grids: NDArray[np.float32] = np.concatenate(rows).astype(np.float32)
    return grids


def decode_yolox(
    raw: NDArray[np.floating], grids: NDArray[np.float32]
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.intp]]:
    """Decode one image's ``(A, 5 + C)`` output into model-pixel ``xyxy`` boxes, scores, classes."""
    out = np.asarray(raw, np.float32)
    stride = grids[:, 2:3]
    centres = (out[:, 0:2] + grids[:, 0:2]) * stride
    sizes = np.exp(np.minimum(out[:, 2:4], 20.0)) * stride  # clamp: exp overflow is not a box
    boxes = np.concatenate([centres - sizes / 2, centres + sizes / 2], axis=1)
    class_scores = out[:, 5:] * out[:, 4:5]
    classes = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(len(out)), classes]
    return boxes.astype(np.float32), scores.astype(np.float32), classes


class YoloxDetector:
    """YOLOX detections in original-frame pixels.

    Args:
        backend: Loaded backend running a YOLOX ONNX export (injected by the assembler).
        stream: Image stream to read.
        score_threshold: Minimum ``objectness x class`` score before NMS.
        nms_threshold: IoU threshold of class-aware NMS.
        classes: Keep only these class ids (e.g. ``[0]`` for persons); ``None`` keeps all.
        max_detections: Upper bound on returned boxes per image (highest scores first).
        output: Name of the output in the prediction.
        metrics: Metrics sink.
    """

    def __init__(
        self,
        backend: InferenceBackend,
        *,
        stream: str = "cam0",
        score_threshold: float = 0.25,
        nms_threshold: float = 0.45,
        classes: list[int] | None = None,
        max_detections: int = 100,
        output: str = "detections",
        metrics: Metrics = NULL_METRICS,
    ) -> None:
        if len(backend.input_specs) != 1 or len(backend.output_specs) != 1:
            raise ConfigError("yolox expects a model with one input and one output")
        [image_spec], [output_spec] = backend.input_specs, backend.output_specs
        if len(image_spec.shape) != 4 or image_spec.shape[1] != 3 or min(image_spec.shape[2:]) < 1:
            raise ConfigError(
                f"yolox input must be (N, 3, H, W) with a static size, got {image_spec.shape}"
            )
        height, width = image_spec.shape[2], image_spec.shape[3]
        grids = yolox_grids(width, height)
        anchors, channels = output_spec.shape[1], output_spec.shape[2]
        if anchors != len(grids) or channels < 6:
            raise ConfigError(
                f"yolox output {output_spec.shape} does not match a {width}x{height} input "
                f"({len(grids)} anchors expected)"
            )
        if not 0 <= score_threshold <= 1 or not 0 < nms_threshold <= 1 or max_detections < 1:
            raise ConfigError("yolox: invalid score_threshold, nms_threshold, or max_detections")
        self._backend = backend
        self._input = image_spec.name
        self._dtype = image_spec.dtype  # float32, or float16 for FP16 exports
        self._grids = grids
        self._size = (width, height)
        self._stream = stream
        self._score = score_threshold
        self._nms = nms_threshold
        self._classes = None if classes is None else np.asarray(classes, np.intp)
        self._max = max_detections
        self._output = output
        self._metrics = metrics
        num_classes = channels - 5
        self._labels = dict(enumerate(COCO80)) if num_classes == len(COCO80) else {}
        self.model_id = f"yolox-{width}x{height}{precision_tag(self._dtype)}"
        self.input_spec = ObservationSpec((StreamSpec(stream, Image),))
        self.output_spec: Mapping[str, str] = {output: DetectionsResult.kind}

    def predict(self, batch: Sequence[Observation]) -> list[Prediction]:
        """One forward pass per observation (the official export has a static batch of 1)."""
        return [{self._output: self._detect(obs)} for obs in batch]

    def _detect(self, obs: Observation) -> DetectionsResult:
        with self._metrics.span("model.preprocess_s", model=self.model_id):
            image, transform = letterbox(
                obs.image(self._stream).pixels,
                self._size,
                pad_value=114,
                align="top_left",
                interpolation="bilinear",
            )
            tensor = to_nchw_float([image], scale=1.0).astype(self._dtype, copy=False)
        with self._metrics.span("model.infer_s", model=self.model_id):
            outputs = self._backend.infer({self._input: tensor})
        ensure_finite(outputs)
        with self._metrics.span("model.postprocess_s", model=self.model_id):
            [raw] = outputs.values()
            return self._postprocess(raw[0].astype(np.float32, copy=False), transform)

    def _postprocess(
        self, raw: NDArray[np.floating], transform: ImageTransform
    ) -> DetectionsResult:
        boxes, scores, classes = decode_yolox(raw, self._grids)
        keep = scores >= self._score
        if self._classes is not None:
            keep &= np.isin(classes, self._classes)
        boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
        kept = nms(boxes, scores, self._nms, classes)[: self._max]
        return DetectionsResult(
            stream=self._stream,
            boxes=transform.boxes_to_original(boxes[kept]).astype(np.float32),
            scores=np.clip(scores[kept], 0.0, 1.0),
            class_ids=classes[kept].astype(np.int32),
            labels=self._labels,
        )


TASK_MODELS.add("yolox", YoloxDetector)
