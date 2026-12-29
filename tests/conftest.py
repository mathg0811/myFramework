from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from visionarch.shared.core import Image, Observation, Timestamp


def make_image(h: int = 48, w: int = 64, t_ns: int = 0, value: int = 0) -> Image:
    return Image(t=Timestamp(t_ns, "cam0"), pixels=np.full((h, w, 3), value, np.uint8))


@pytest.fixture
def without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the PyTorch part of the learning module; tests/system/train runs the real one."""
    from tests import fake_training

    monkeypatch.setattr("visionarch.modules.learning.api._training_code", lambda: fake_training)


def make_observation(obs_id: int = 0, h: int = 48, w: int = 64, value: int = 0) -> Observation:
    image = make_image(h, w, t_ns=obs_id * 1_000_000, value=value)
    return Observation(obs_id=obs_id, source_id="test", t=image.t, streams={"cam0": image})


@pytest.fixture
def observation_factory() -> Callable[..., Observation]:
    return make_observation


def _write_test_video(path: Path, num_frames: int, fps: float) -> None:
    """Write a small MJPG video whose frames have distinct content (no third-party media)."""
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), fps, (64, 48))
    assert writer.isOpened(), "OpenCV cannot write MJPG"
    for i in range(num_frames):
        frame = np.full((48, 64, 3), (i * 20) % 256, np.uint8)
        frame[10:20, (i * 3) % 50 : (i * 3) % 50 + 10] = 255
        writer.write(frame)
    writer.release()


@pytest.fixture
def make_video(tmp_path: Path) -> Callable[..., str]:
    """Factory ``make_video(name, num_frames, fps)`` returning the path of a generated video."""

    def make(name: str = "clip.avi", num_frames: int = 12, fps: float = 25.0) -> str:
        path = tmp_path / name
        _write_test_video(path, num_frames, fps)
        return str(path)

    return make


@pytest.fixture
def video_path(make_video: Callable[..., str]) -> str:
    return make_video()


def _write_onnx(path: Path, dtype: str) -> None:
    """A tiny model: ``y = relu(x)`` (dynamic batch) and ``shape = Shape(x)``."""
    import onnx
    from onnx import TensorProto, helper

    elem = TensorProto.FLOAT16 if dtype == "float16" else TensorProto.FLOAT
    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"]), helper.make_node("Shape", ["x"], ["shape"])],
        "tiny",
        [helper.make_tensor_value_info("x", elem, ["batch", 4])],
        [
            helper.make_tensor_value_info("y", elem, ["batch", 4]),
            helper.make_tensor_value_info("shape", TensorProto.INT64, [2]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


@pytest.fixture
def make_onnx(tmp_path: Path) -> Callable[..., str]:
    """Factory ``make_onnx(dtype="float32")`` returning the path of a tiny generated ONNX model."""

    def make(dtype: str = "float32") -> str:
        path = tmp_path / f"tiny-{dtype}.onnx"
        _write_onnx(path, dtype)
        return str(path)

    return make
