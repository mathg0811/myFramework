"""Stands for ``learning/_funcs/loop.py`` where PyTorch is not installed.

It "learns" nothing. ``to_onnx`` returns a real ONNX file, so everything after training is real.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from visionarch.shared.types import Array, Head, ModelSpec


def make_example(spec: ModelSpec, image: Array, truth: Mapping[str, Head]) -> object:
    """Mean colour of the image."""
    return float(np.mean(image))


class Trainer:
    """Same methods as the real one."""

    def __init__(self, spec: ModelSpec, params: Mapping[str, Any], seed: int, epochs: int) -> None:
        self.epochs, self.mean = epochs, 0.0

    def load(self, content: bytes, *, weights_only: bool) -> None:
        """Read the number back."""
        self.mean = json.loads(content)["mean"]

    def fit(
        self,
        examples: list[float],
        held_out: list[float],
        loss_weights: Mapping[str, float],
        freeze: tuple[str, ...],
        log: Callable[[int, Mapping[str, float]], None],
    ) -> None:
        """One log row per epoch."""
        for epoch in range(self.epochs):
            self.mean = float(np.mean(examples))
            log(epoch, {"mean": self.mean})

    def dump(self) -> bytes:
        """The number."""
        return json.dumps({"mean": self.mean}).encode()


def red_box_model(spec: ModelSpec) -> bytes:
    """Scores each 8 x 8 cell by its red minus its green; the box is the cell itself."""
    height, width, _ = spec.inputs[0].shape
    assert height is not None and width is not None
    y, x = np.mgrid[: height // 8, : width // 8] * 8.0
    cells = np.stack([x.ravel(), y.ravel(), x.ravel() + 8, y.ravel() + 8], axis=1)
    kernel = np.zeros((1, 3, 8, 8), np.float32)
    kernel[0, 0], kernel[0, 1] = 1 / 64, -1 / 64
    constants: dict[str, Array] = {
        "kernel": kernel,
        "cells": cells[None].astype(np.float32),
        "shape": np.array([0, -1, 1], np.int64),
        "repeats_tail": np.array([1, 1], np.int64),
        "zero": np.array([0], np.int64),
        "one": np.array([1], np.int64),
    }
    nodes = [
        helper.make_node("Conv", ["images", "kernel"], ["difference"], strides=[8, 8]),
        helper.make_node("Relu", ["difference"], ["positive"]),
        helper.make_node("Reshape", ["positive", "shape"], ["score"]),
        helper.make_node("Shape", ["images"], ["size"]),
        helper.make_node("Slice", ["size", "zero", "one"], ["batch"]),
        helper.make_node("Concat", ["batch", "repeats_tail"], ["repeats"], axis=0),
        helper.make_node("Tile", ["cells", "repeats"], ["boxes"]),
        helper.make_node("Concat", ["boxes", "score"], [spec.heads[0].name], axis=2),
    ]
    graph = helper.make_graph(
        nodes,
        "red",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, ["b", 3, height, width])],
        [helper.make_tensor_value_info(spec.heads[0].name, TensorProto.FLOAT, ["b", None, 5])],
        [numpy_helper.from_array(value, name) for name, value in constants.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    content: bytes = model.SerializeToString()
    onnx.checker.check_model(onnx.load_from_string(content))
    return content


def to_onnx(spec: ModelSpec, content: bytes) -> bytes:
    """The fixed detector for models with a complete definition, else a placeholder."""
    return red_box_model(spec) if len(spec.inputs[0].shape) == 3 else b"onnx:" + content
