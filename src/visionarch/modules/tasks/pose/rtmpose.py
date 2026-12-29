"""RTMPose estimator for the OpenMMLab ONNX export (`models://rtmpose-m`).

Contract of the export: input ``(N, 3, H, W)`` float32 (e.g. 256 x 192), RGB normalized with
ImageNet mean / std, a person crop produced by an axis-aligned affine transform; outputs ``simcc_x``
``(N, K, W * r)`` and ``simcc_y`` ``(N, K, H * r)`` with split ratio ``r`` (2.0). A keypoint is at
the arg-max of each axis divided by ``r``; its score is the smaller of the two maxima (OpenMMLab
``get_simcc_maximum``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from visionarch.modules.tasks.common.precision import precision_tag
from visionarch.shared.core.backend import InferenceBackend
from visionarch.shared.core.errors import ConfigError
from visionarch.shared.core.metrics import NULL_METRICS, Metrics
from visionarch.shared.core.model import ImageTransform, ensure_finite
from visionarch.shared.core.results import KeypointsResult
from visionarch.shared.core.skeletons import SKELETONS
from visionarch.shared.ops.image import affine_crop

IMAGENET_MEAN = (123.675, 116.28, 103.53)
IMAGENET_STD = (58.395, 57.12, 57.375)


def crop_transform(
    box: NDArray[np.floating], size: tuple[int, int], padding: float
) -> ImageTransform:
    """Transform mapping a padded, aspect-corrected person box onto a ``size`` = ``(w, h)`` crop."""
    width, height = size
    x1, y1, x2, y2 = (float(v) for v in box)
    centre_x, centre_y = (x1 + x2) / 2, (y1 + y2) / 2
    box_w, box_h = max(x2 - x1, 1.0) * padding, max(y2 - y1, 1.0) * padding
    aspect = width / height
    if box_w > box_h * aspect:
        box_h = box_w / aspect
    else:
        box_w = box_h * aspect
    return ImageTransform(
        scale_x=width / box_w,
        scale_y=height / box_h,
        crop_x0=centre_x - box_w / 2,
        crop_y0=centre_y - box_h / 2,
    )


def decode_simcc(
    simcc_x: NDArray[np.floating], simcc_y: NDArray[np.floating], split_ratio: float
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """SimCC ``(N, K, W*r)``, ``(N, K, H*r)`` → points ``(N, K, 2)`` (crop pixels), scores."""
    x = np.argmax(simcc_x, axis=-1).astype(np.float32) / split_ratio
    y = np.argmax(simcc_y, axis=-1).astype(np.float32) / split_ratio
    scores = np.minimum(np.max(simcc_x, axis=-1), np.max(simcc_y, axis=-1)).astype(np.float32)
    return np.stack([x, y], axis=-1), scores


class RtmPose:
    """Keypoints for person boxes on one image.

    Args:
        backend: Loaded backend running an RTMPose export.
        skeleton: Registered skeleton of the model's keypoints.
        padding: Box enlargement before cropping (OpenMMLab uses 1.25).
        split_ratio: SimCC bins per pixel.
        color: Channel order the model expects; BGR input images are converted.
        mean: Per-channel mean, in the model's channel order.
        std: Per-channel standard deviation, in the model's channel order.
        metrics: Metrics sink.
    """

    def __init__(
        self,
        backend: InferenceBackend,
        *,
        skeleton: str = "coco17",
        padding: float = 1.25,
        split_ratio: float = 2.0,
        color: Literal["rgb", "bgr"] = "rgb",
        mean: Sequence[float] = IMAGENET_MEAN,
        std: Sequence[float] = IMAGENET_STD,
        metrics: Metrics = NULL_METRICS,
    ) -> None:
        if len(backend.input_specs) != 1 or len(backend.output_specs) != 2:
            raise ConfigError("rtmpose expects a model with one input and two SimCC outputs")
        [spec] = backend.input_specs
        if len(spec.shape) != 4 or spec.shape[1] != 3 or min(spec.shape[2:]) < 1:
            raise ConfigError(
                f"rtmpose input must be (N, 3, H, W) with a static size, got {spec.shape}"
            )
        self._height, self._width = spec.shape[2], spec.shape[3]
        self._x_name, self._y_name = self._simcc_names(backend, split_ratio)
        keypoints = SKELETONS.get(skeleton).num_keypoints
        for out in backend.output_specs:
            if out.shape[1] not in (-1, keypoints):
                raise ConfigError(
                    f"rtmpose output {out.name} has {out.shape[1]} keypoints, "
                    f"skeleton {skeleton!r} has {keypoints}"
                )
        if padding <= 0 or split_ratio <= 0 or len(mean) != 3 or len(std) != 3 or min(std) <= 0:
            raise ConfigError("rtmpose: invalid padding, split_ratio, mean, or std")
        self._backend = backend
        self._input = spec.name
        self._dtype = spec.dtype  # float32, or float16 for FP16 exports
        self._batched = spec.shape[0] == -1
        self._skeleton = skeleton
        self._padding = padding
        self._ratio = split_ratio
        self._to_rgb = color == "rgb"
        self._mean = np.asarray(mean, np.float32)
        self._std = np.asarray(std, np.float32)
        self._metrics = metrics

    @property
    def model_id(self) -> str:
        """``rtmpose-<w>x<h>`` plus the precision tag of non-FP32 models."""
        return f"rtmpose-{self._width}x{self._height}{precision_tag(self._dtype)}"

    @property
    def input_size(self) -> tuple[int, int]:
        """Model input ``(width, height)``."""
        return self._width, self._height

    def estimate(
        self,
        pixels: NDArray[np.uint8],
        stream: str,
        boxes: NDArray[np.float32],
        box_scores: NDArray[np.float32],
    ) -> KeypointsResult:
        """Keypoints for ``boxes`` (``(N, 4)`` original-frame pixels) on a BGR image."""
        n = len(boxes)
        k = SKELETONS.get(self._skeleton).num_keypoints
        if n == 0:
            return self._result(stream, boxes, box_scores, np.zeros((0, k, 2)), np.zeros((0, k)))
        transforms = [crop_transform(b, self.input_size, self._padding) for b in boxes]
        with self._metrics.span("model.pose_preprocess_s"):
            crops = np.stack([self._crop(pixels, t) for t in transforms])
        with self._metrics.span("model.pose_infer_s"):
            simcc_x, simcc_y = self._infer(crops)
        points, scores = decode_simcc(simcc_x, simcc_y, self._ratio)
        original = np.stack([t.to_original(p) for t, p in zip(transforms, points, strict=True)])
        return self._result(stream, boxes, box_scores, original, scores)

    def _crop(self, pixels: NDArray[np.uint8], transform: ImageTransform) -> NDArray[np.float32]:
        crop = affine_crop(
            pixels,
            (transform.crop_x0, transform.crop_y0),
            (transform.scale_x, transform.scale_y),
            self.input_size,
        )
        if self._to_rgb:
            crop = crop[..., ::-1]
        normalized = (crop.astype(np.float32) - self._mean) / self._std
        return np.ascontiguousarray(normalized.transpose(2, 0, 1))

    def _infer(self, crops: NDArray[np.float32]) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        batches = [crops] if self._batched else [crops[i : i + 1] for i in range(len(crops))]
        xs, ys = [], []
        for batch in batches:
            outputs = self._backend.infer({self._input: batch.astype(self._dtype, copy=False)})
            ensure_finite(outputs)
            xs.append(outputs[self._x_name])
            ys.append(outputs[self._y_name])
        return np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.float32)

    def _result(
        self,
        stream: str,
        boxes: NDArray[np.float32],
        box_scores: NDArray[np.float32],
        points: NDArray[np.floating],
        scores: NDArray[np.floating],
    ) -> KeypointsResult:
        valid = scores > 0  # OpenMMLab marks non-positive maxima as missing
        return KeypointsResult(
            stream=stream,
            skeleton=self._skeleton,
            boxes=boxes,
            box_scores=box_scores,
            points=np.where(valid[..., None], points, 0.0).astype(np.float32),
            point_scores=np.clip(scores, 0.0, 1.0).astype(np.float32),
            valid=valid,
        )

    def _simcc_names(self, backend: InferenceBackend, ratio: float) -> tuple[str, str]:
        names = {spec.name: spec for spec in backend.output_specs}
        if {"simcc_x", "simcc_y"} <= set(names):
            return "simcc_x", "simcc_y"
        by_length = {spec.shape[-1]: spec.name for spec in backend.output_specs}
        x_len, y_len = round(self._width * ratio), round(self._height * ratio)
        if x_len in by_length and y_len in by_length and x_len != y_len:
            return by_length[x_len], by_length[y_len]
        raise ConfigError(
            f"cannot identify SimCC outputs among {sorted(names)} for a "
            f"{self._width}x{self._height} input with split ratio {ratio}"
        )
