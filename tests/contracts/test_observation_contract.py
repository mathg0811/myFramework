from __future__ import annotations

import numpy as np
import pytest

from visionarch.shared.core import (
    CameraIntrinsics,
    ConfigError,
    ContractViolation,
    Image,
    Observation,
    ObservationSpec,
    StreamSpec,
    Text,
    Timestamp,
)

pytestmark = pytest.mark.contract

T0 = Timestamp(0, "cam0")


def _image(**overrides: object) -> Image:
    fields: dict[str, object] = {"t": T0, "pixels": np.zeros((4, 6, 3), np.uint8)}
    fields.update(overrides)
    return Image(**fields)  # type: ignore[arg-type]


def test_image_pixels_are_read_only_and_shared() -> None:
    pixels = np.zeros((4, 6, 3), np.uint8)
    image = _image(pixels=pixels)
    assert not image.pixels.flags.writeable
    assert np.shares_memory(image.pixels, pixels)  # zero copy
    with pytest.raises(ValueError):
        image.pixels[0, 0, 0] = 1
    assert (image.height, image.width) == (4, 6)


@pytest.mark.parametrize(
    "overrides",
    [
        {"pixels": [[0]]},
        {"pixels": np.zeros((4, 6, 3), np.float32)},
        {"pixels": np.zeros((4, 6), np.uint8)},
        {"pixels": np.zeros((4, 6, 4), np.uint8)},
        {"pixels": np.zeros((0, 6, 3), np.uint8)},
        {"pixels": np.zeros((4, 6, 3), np.uint8), "color": "gray"},
    ],
)
def test_invalid_images_are_rejected(overrides: dict[str, object]) -> None:
    with pytest.raises(ContractViolation):
        _image(**overrides)


def test_gray_image_and_intrinsics() -> None:
    gray = _image(pixels=np.zeros((4, 6), np.uint8), color="gray")
    assert gray.width == 6
    with_k = _image(intrinsics=CameraIntrinsics(fx=500, fy=500, cx=3, cy=2))
    assert with_k.intrinsics is not None
    with pytest.raises(ContractViolation):
        CameraIntrinsics(fx=0, fy=500, cx=3, cy=2)


def test_observation_streams_are_immutable_and_typed() -> None:
    streams: dict[str, Image | Text] = {"cam0": _image(), "instruction": Text(t=T0, text="go")}
    obs = Observation(obs_id=1, source_id="src", t=T0, streams=streams, meta={"k": 1})
    streams.clear()  # the observation keeps its own copy
    assert set(obs.streams) == {"cam0", "instruction"}
    with pytest.raises(TypeError):
        obs.streams["x"] = _image()  # type: ignore[index]
    assert obs.image("cam0").width == 6
    assert obs.stream("instruction", Text).text == "go"
    assert obs.provided() == {"cam0": Image, "instruction": Text}
    with pytest.raises(ContractViolation):
        obs.image("instruction")
    with pytest.raises(ContractViolation):
        obs.image("cam9")


@pytest.mark.parametrize(
    "overrides",
    [
        {"obs_id": -1},
        {"source_id": ""},
        {"streams": {}},
        {"streams": {"": _image()}},
        {"streams": {"cam0": "not a modality"}},
    ],
)
def test_invalid_observations_are_rejected(overrides: dict[str, object]) -> None:
    fields: dict[str, object] = {
        "obs_id": 0,
        "source_id": "s",
        "t": T0,
        "streams": {"cam0": _image()},
    }
    fields.update(overrides)
    with pytest.raises(ContractViolation):
        Observation(**fields)  # type: ignore[arg-type]


def test_spec_checks_sources_at_assembly() -> None:
    spec = ObservationSpec(
        (StreamSpec("cam0", Image), StreamSpec("instruction", Text, required=False))
    )
    spec.check_provided({"cam0": Image})
    spec.check_provided({"cam0": Image, "instruction": Text})
    with pytest.raises(ConfigError, match="required stream 'cam0'"):
        spec.check_provided({"cam1": Image})
    with pytest.raises(ConfigError, match="model needs Image"):
        spec.check_provided({"cam0": Text})
    with pytest.raises(ConfigError, match="duplicate"):
        ObservationSpec((StreamSpec("cam0", Image), StreamSpec("cam0", Image)))


def test_spec_validates_observations() -> None:
    spec = ObservationSpec(
        (StreamSpec("cam0", Image), StreamSpec("instruction", Text, required=False))
    )
    ok = Observation(obs_id=0, source_id="s", t=T0, streams={"cam0": _image()})
    spec.validate(ok)
    wrong = Observation(
        obs_id=0, source_id="s", t=T0, streams={"cam0": _image(), "instruction": _image()}
    )
    with pytest.raises(ContractViolation):
        spec.validate(wrong)
    missing = Observation(obs_id=0, source_id="s", t=T0, streams={"cam1": _image()})
    with pytest.raises(ContractViolation):
        spec.validate(missing)
