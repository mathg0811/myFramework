"""Codecs: one per model family. They know its input size, colour order, and output layout."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from visionarch.shared.errors import ContractViolationError, InvalidInputError
from visionarch.shared.funcs.letterbox import letterbox
from visionarch.shared.ops.boxes import clip_to_frame, nms
from visionarch.shared.types import Array, Head, HeadSpec, ModelSpec, Observation

Sizes = list[tuple[int, int, float]]  # height, width, and scale of each image


def _sizes(context: object) -> Sizes:
    if not isinstance(context, list):
        raise ContractViolationError("decode needs the context that encode returned")
    return context


class _ImageCodec:
    """Letterboxed images as one batch; subclasses decode."""

    input_name = "images"

    def __init__(self, spec: ModelSpec, score: float = 0.3, iou: float = 0.5) -> None:
        shape = spec.inputs[0].shape
        if len(shape) != 3 or shape[0] is None or shape[1] is None:
            raise InvalidInputError(f"{spec.name}: the input shape must be (height, width, 3)")
        self.spec, self.score, self.iou = spec, score, iou
        self.height, self.width = shape[0], shape[1]

    def scaled(self, batch: Array) -> Array:
        """B x H x W x 3, RGB, uint8 to what the network expects, still channels last."""
        return batch.astype(np.float32) / 255

    def encode(self, observations: tuple[Observation, ...]) -> tuple[Mapping[str, Array], object]:
        """Images of one batch, and their sizes."""
        canvases, sizes = [], []
        for observation in observations:
            image = np.asarray(observation.streams[self.spec.inputs[0].name].data)
            canvas, scale = letterbox(image, self.height, self.width)
            canvases.append(canvas)
            sizes.append((image.shape[0], image.shape[1], scale))
        batch = self.scaled(np.stack(canvases)).transpose(0, 3, 1, 2)
        return {self.input_name: np.ascontiguousarray(batch)}, sizes

    def boxes(self, head: HeadSpec, rows: Array, size: tuple[int, int, float]) -> Head:
        """Rows of x1, y1, x2, y2, class scores in model pixels to boxes of the image."""
        classes = np.argmax(rows[:, 4:], axis=1)
        scores = rows[np.arange(len(rows)), 4 + classes]
        keep = scores >= self.score
        rows, scores, classes = rows[keep], scores[keep], classes[keep]
        best = nms(rows[:, :4], scores, self.iou, classes)
        height, width, scale = size
        boxes = clip_to_frame(rows[best, :4] / scale, width, height)
        arrays = {"xyxy_px": boxes, "score": scores[best], "class_id": classes[best]}
        return Head("boxes", arrays, labels=head.labels)


class GridCodec(_ImageCodec):
    """Networks trained by the learning module: one named output per head, boxes decoded."""

    def decode(
        self, tensors: Mapping[str, Array], context: object
    ) -> tuple[Mapping[str, Head], ...]:
        """One dictionary of heads per image."""
        sizes = _sizes(context)
        return tuple(
            {head.name: self._head(head, tensors[head.name][i], size) for head in self.spec.heads}
            for i, size in enumerate(sizes)
        )

    def _head(self, head: HeadSpec, value: Array, size: tuple[int, int, float]) -> Head:
        if head.kind == "boxes":
            return self.boxes(head, value, size)
        if head.kind == "classes":
            return Head("classes", {"score": value[None]}, labels=head.labels)
        return Head(head.kind, {"values": value})


class YoloxCodec(_ImageCodec):
    """Official YOLOX exports: BGR, 0-255, grid-relative output. Batch size is fixed to one."""

    def scaled(self, batch: Array) -> Array:
        """YOLOX takes raw BGR values."""
        return batch[..., ::-1].astype(np.float32)

    def encode(self, observations: tuple[Observation, ...]) -> tuple[Mapping[str, Array], object]:
        """The official export accepts one image at a time."""
        if len(observations) != 1:
            raise InvalidInputError("the official YOLOX export has a batch size of one")
        return super().encode(observations)

    def decode(
        self, tensors: Mapping[str, Array], context: object
    ) -> tuple[Mapping[str, Head], ...]:
        """Boxes of all classes under the one head of the definition."""
        sizes = _sizes(context)
        (raw,) = tensors.values()
        cells = np.concatenate([self._cells(stride) for stride in (8, 16, 32)])
        if raw.shape[1] != len(cells):
            raise ContractViolationError(f"{raw.shape[1]} rows do not fit the input size")
        out, stride = raw[0], cells[:, 2:]
        centre = (out[:, :2] + cells[:, :2]) * stride
        half = np.exp(np.minimum(out[:, 2:4], 20)) * stride / 2
        scores = out[:, 5:] * out[:, 4:5]
        rows = np.concatenate([centre - half, centre + half, scores], axis=1)
        head = self.spec.heads[0]
        return ({head.name: self.boxes(head, rows, sizes[0])},)

    def _cells(self, stride: int) -> Array:
        y, x = np.mgrid[: self.height // stride, : self.width // stride]
        cells: Array = np.stack([x.ravel(), y.ravel(), np.full(x.size, stride)], axis=1)
        return cells


CODECS = {"grid": GridCodec, "yolox": YoloxCodec}
