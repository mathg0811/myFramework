"""Training loop, checkpoint format, and export."""

from __future__ import annotations

import io
import pickle
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional

from visionarch.modules.learning._funcs.nets import STRIDE, BoxesHead, Network, input_size
from visionarch.shared.errors import (
    DependencyFailureError,
    DependencyUnavailableError,
    InvalidInputError,
)
from visionarch.shared.funcs.letterbox import letterbox
from visionarch.shared.types import Array, Head, ModelSpec

Example = tuple[Array, float, Mapping[str, Head]]  # model input, its scale, truth per head
Log = Callable[[int, Mapping[str, float]], None]


def make_example(spec: ModelSpec, image: Array, truth: Mapping[str, Head]) -> Example:
    """Bring one image to the input size of the model."""
    height, width = input_size(spec)
    canvas, scale = letterbox(image, height, width)
    return canvas, scale, truth


def _box_loss(head: BoxesHead, features: Tensor, batch: list[Example], name: str) -> Tensor:
    raw = head.raw(features)
    target = torch.zeros_like(raw[:, 4:])
    total = raw.new_zeros(())
    for index, (_, scale, truths) in enumerate(batch):
        if name not in truths:
            target[index] = -1  # not labelled: no statement about this image
            continue
        arrays = truths[name].arrays
        boxes = np.asarray(arrays["xyxy_px"], np.float32) * scale / STRIDE
        for box, kind in zip(boxes, arrays["class_id"], strict=True):
            centre, size = (box[:2] + box[2:]) / 2, np.maximum(box[2:] - box[:2], 0.1)
            column = int(np.clip(centre[0], 0, raw.shape[3] - 1))
            row = int(np.clip(centre[1], 0, raw.shape[2] - 1))
            wanted = [*(centre - (column + 0.5, row + 0.5)), *np.log(size)]
            found = raw[index, :4, row, column]
            total = total + functional.smooth_l1_loss(found, found.new_tensor(wanted), beta=0.1)
            target[index, int(kind), row, column] = 1
    logits, known = raw[:, 4:], target >= 0
    score = logits.sigmoid()
    weight = torch.where(target > 0, (1 - score) ** 2, 0.25 * score**2) * known
    entropy = functional.binary_cross_entropy_with_logits(
        logits, target.clamp(min=0), reduction="none"
    )
    count = (target > 0).sum().clamp(min=1)
    return ((weight.detach() * entropy).sum() + total) / count


def _vector_loss(raw: Tensor, batch: list[Example], name: str, array: str, scores: bool) -> Tensor:
    rows = [index for index, (_, _, truth) in enumerate(batch) if name in truth]
    if not rows:
        return raw.sum() * 0
    wanted = np.stack([np.asarray(batch[i][2][name].arrays[array]).reshape(-1) for i in rows])
    target = raw.new_tensor(wanted)
    if scores:
        return functional.binary_cross_entropy_with_logits(raw[rows], target)
    return functional.smooth_l1_loss(raw[rows], target)


def _losses(net: Network, spec: ModelSpec, batch: list[Example]) -> dict[str, Tensor]:
    images = torch.from_numpy(np.stack([example[0] for example in batch]))
    device = next(net.parameters()).device
    features = net.backbone(images.to(device).permute(0, 3, 1, 2).float() / 255)
    losses = {}
    for head in spec.heads:
        module: Any = net.heads[head.name]
        if head.kind == "boxes":
            losses[head.name] = _box_loss(module, features, batch, head.name)
        else:
            array = "score" if head.kind == "classes" else "values"
            raw = module.raw(features)
            losses[head.name] = _vector_loss(raw, batch, head.name, array, module.scores)
    return losses


def _options(params: Mapping[str, Any]) -> dict[str, Any]:
    known: dict[str, Any] = {"lr": 1e-3, "batch_size": 16, "weight_decay": 1e-4, "device": "cpu"}
    if unknown := set(params) - set(known):
        raise InvalidInputError(f"unknown training parameters {sorted(unknown)}: {sorted(known)}")
    return {**known, **params}


def _freeze(net: Network, names: tuple[str, ...]) -> list[Any]:
    parts: list[Any] = [net.backbone if name == "backbone" else net.heads[name] for name in names]
    for part in parts:
        for parameter in part.parameters():
            parameter.requires_grad_(False)
    return parts


class Trainer:
    """Network, optimizer, and the number of finished epochs."""

    def __init__(self, spec: ModelSpec, params: Mapping[str, Any], seed: int, epochs: int) -> None:
        torch.manual_seed(seed)
        self.spec, self.seed, self.epochs, self.done = spec, seed, epochs, 0
        self.options = _options(params)
        try:
            self.net = Network(spec).to(self.options["device"])
        except (RuntimeError, AssertionError) as error:  # PyTorch raises both for a missing device
            raise DependencyUnavailableError(f"{self.options['device']}: {error}") from error

    def load(self, content: bytes, *, weights_only: bool) -> None:
        """Continue a checkpoint, or start from weights that fit by name and shape."""
        try:
            state = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
        except (pickle.UnpicklingError, RuntimeError, EOFError) as error:
            raise DependencyFailureError(f"not a readable checkpoint: {error}") from error
        if not weights_only:
            try:
                self.net.load_state_dict(state["network"])
                self.done = int(state["epochs"])
            except (KeyError, TypeError, RuntimeError) as error:
                raise InvalidInputError(
                    f"the checkpoint does not fit the model: {error}"
                ) from error
            return
        own = self.net.state_dict()
        given = state.get("network", state)
        fitting = {k: v for k, v in given.items() if k in own and v.shape == own[k].shape}
        if not fitting:
            raise InvalidInputError("no tensor of the pretrained weights fits the model")
        self.net.load_state_dict({**own, **fitting})

    def dump(self) -> bytes:
        """Weights and progress."""
        buffer = io.BytesIO()
        torch.save({"network": self.net.state_dict(), "epochs": self.done}, buffer)
        return buffer.getvalue()

    def fit(
        self,
        examples: list[Example],
        held_out: list[Example],
        loss_weights: Mapping[str, float],
        freeze: tuple[str, ...],
        log: Log,
    ) -> None:
        """Train the remaining epochs; the learning rate falls along a cosine."""
        frozen = _freeze(self.net, freeze)
        size = int(self.options["batch_size"])
        optimizer = torch.optim.AdamW(
            [p for p in self.net.parameters() if p.requires_grad],
            lr=self.options["lr"],
            weight_decay=self.options["weight_decay"],
        )
        for epoch in range(self.done, self.epochs):
            rate = self.options["lr"] * 0.5 * (1 + np.cos(np.pi * epoch / self.epochs))
            for group in optimizer.param_groups:
                group["lr"] = rate
            order = np.random.default_rng((self.seed, epoch)).permutation(len(examples))
            totals: dict[str, float] = {}
            self.net.train()
            for part in frozen:
                part.eval()  # also stops the running statistics of normalization layers
            starts = range(0, len(order), size)
            for start in starts:
                batch = [examples[i] for i in order[start : start + size]]
                losses = _losses(self.net, self.spec, batch)
                loss = torch.stack([losses[k] * w for k, w in loss_weights.items()]).sum()
                if not torch.isfinite(loss):
                    raise InvalidInputError(f"the loss is not finite in epoch {epoch}")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                for name, value in losses.items():
                    totals[name] = totals.get(name, 0.0) + float(value.detach()) / len(starts)
            self.done = epoch + 1
            log(epoch, {**{f"train/{k}": v for k, v in totals.items()}, **self._check(held_out)})

    def _check(self, held_out: list[Example]) -> dict[str, float]:
        if not held_out:
            return {}
        self.net.eval()
        size = int(self.options["batch_size"])
        totals: dict[str, float] = {}
        with torch.no_grad():
            for start in range(0, len(held_out), size):
                batch = held_out[start : start + size]
                for name, value in _losses(self.net, self.spec, batch).items():
                    share = len(batch) / len(held_out)
                    totals[f"val/{name}"] = totals.get(f"val/{name}", 0.0) + float(value) * share
        return totals


def to_onnx(spec: ModelSpec, content: bytes) -> bytes:
    """ONNX file with a free batch size; input 'images', one output per head."""
    trainer = Trainer(spec, {}, seed=0, epochs=0)
    trainer.load(content, weights_only=False)
    net = trainer.net.eval()
    height, width = input_size(spec)
    images = torch.zeros(2, 3, height, width)
    program: Any = torch.onnx.export(
        net,
        (images,),
        input_names=["images"],
        output_names=[head.name for head in spec.heads],
        dynamic_shapes={"images": {0: torch.export.Dim("batch", min=1)}},
        dynamo=True,
        verbose=False,
    )
    content_onnx: bytes = program.model_proto.SerializeToString()
    return content_onnx
