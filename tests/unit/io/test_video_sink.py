from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from visionarch.adapters.io.sinks.video import VideoSink
from visionarch.shared.core import (
    ConfigError,
    ContractViolation,
    DetectionsResult,
    Image,
    KeypointsResult,
    Observation,
    ResultRecord,
    Timestamp,
    Verdict,
    VerdictLevel,
)

pytestmark = pytest.mark.unit

H, W, K = 120, 160, 17


def _observation(
    i: int, value: int = 255, color: Any = "bgr", pixels: np.ndarray | None = None
) -> Observation:
    t = Timestamp(i * 40_000_000, "clip")
    shape = (H, W) if color == "gray" else (H, W, 3)
    pixels = np.full(shape, value, np.uint8) if pixels is None else pixels
    return Observation(
        obs_id=i, source_id="clip", t=t, streams={"cam0": Image(t=t, pixels=pixels, color=color)}
    )


def _pose() -> KeypointsResult:
    points = np.stack([np.linspace(20, 140, K), np.linspace(10, 110, K)], axis=-1)[None]
    scores = np.full((1, K), 0.9, np.float32)
    scores[0, 0] = 0.1  # below the threshold: hidden
    return KeypointsResult(
        stream="cam0",
        skeleton="coco17",
        boxes=np.array([[10, 5, 150, 115]], np.float32),
        box_scores=np.array([0.9], np.float32),
        points=points.astype(np.float32),
        point_scores=scores,
        valid=np.ones((1, K), bool),
    )


def _record(i: int, observation: Observation | None, **predictions: object) -> ResultRecord:
    return ResultRecord(
        obs_id=i,
        source_id="clip",
        t=Timestamp(i * 40_000_000, "clip"),
        model_id="m",
        predictions=predictions,  # type: ignore[arg-type]
        verdicts=(
            Verdict(
                level=VerdictLevel.FLAGGED, rule_id="person_cap", output="pose", reasons=("x",)
            ),
            Verdict(level=VerdictLevel.PASS, rule_id="ok", output="pose"),
        ),
        observation=observation,
    )


def _frames(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    return frames


@pytest.mark.parametrize("suffix", [".avi", ".mp4"])
def test_overlay_keeps_the_source_frame(tmp_path: Path, suffix: str) -> None:
    sink = VideoSink(str(tmp_path / f"out{suffix}"))
    detections = DetectionsResult(
        stream="cam0",
        boxes=np.array([[5, 5, 50, 50]], np.float32),
        scores=np.array([0.8], np.float32),
        class_ids=np.array([0], np.int32),
        labels={0: "person"},
    )
    for i in range(3):
        sink.write(_record(i, _observation(i, value=128), pose=_pose(), detections=detections))
    sink.close()
    sink.close()
    frames = _frames(sink.path)
    assert len(frames) == 3 and frames[0].shape == (H, W, 3)
    assert abs(float(np.median(frames[0])) - 128) < 10  # the source is still there


def test_skeleton_mode_never_writes_source_pixels(tmp_path: Path) -> None:
    sink = VideoSink(str(tmp_path / "out.avi"), mode="skeleton", boxes=False, verdicts=False)
    sink.write(_record(0, _observation(0, value=255)))  # a white frame and nothing to draw
    hidden = DetectionsResult(
        stream="cam0",
        boxes=np.array([[0, 0, W, H]], np.float32),
        scores=np.array([0.9], np.float32),
        class_ids=np.array([0], np.int32),
    )
    sink.write(_record(1, _observation(1, value=255), pose=_pose(), detections=hidden))
    sink.close()
    empty, drawn = _frames(sink.path)
    assert empty.max() < 16  # black (codec noise only), although the source was white
    lit = drawn.max(axis=-1) > 64
    assert 0 < lit.mean() < 0.2  # only the skeleton lines


def test_rgb_and_gray_sources(tmp_path: Path) -> None:
    sink = VideoSink(str(tmp_path / "out.avi"))
    red_rgb = np.zeros((H, W, 3), np.uint8)
    red_rgb[..., 0] = 255  # red in RGB order
    rgb = _observation(0, color="rgb", pixels=red_rgb)
    sink.write(_record(0, rgb))
    sink.write(_record(1, _observation(1, value=90, color="gray")))
    sink.close()
    red, gray = _frames(sink.path)
    assert red[60, 80, 2] > 200 and red[60, 80, 0] < 50  # stored as BGR
    assert abs(int(gray[60, 80, 1]) - 90) < 10


def test_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="unsupported extension"):
        VideoSink(str(tmp_path / "out.gif"))
    with pytest.raises(ConfigError, match="mode"):
        VideoSink(str(tmp_path / "out.avi"), mode="xray")  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="fps"):
        VideoSink(str(tmp_path / "out.avi"), fps=0)
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(ConfigError, match="cannot write video"):
        VideoSink(str(blocker / "out.avi"))
    sink = VideoSink(str(tmp_path / "out.avi"))
    with pytest.raises(ContractViolation, match="carry their observation"):
        sink.write(_record(0, None))
    sink.write(_record(0, _observation(0)))
    small = Observation(
        obs_id=1,
        source_id="clip",
        t=Timestamp(1, "clip"),
        streams={"cam0": Image(t=Timestamp(1, "clip"), pixels=np.zeros((10, 10, 3), np.uint8))},
    )
    with pytest.raises(ContractViolation, match="frame size changed"):
        sink.write(_record(1, small))
    sink.close()


def test_records_serialize_without_the_observation() -> None:
    record = _record(0, _observation(0))
    assert "observation" not in record.to_dict()
