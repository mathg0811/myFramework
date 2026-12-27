"""Observation: the input contract (`docs/ARCHITECTURE.md` §5.2, principle P1).

An observation is a timestamped bundle of named, typed streams. A single video frame is the
simplest case: one :class:`Image` stream. Robotics adds more cameras, joint states, and text
instructions without changing any interface.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, TypeVar

import numpy as np
from numpy.typing import NDArray

from visionarch.shared.core.errors import ConfigError, ContractViolation
from visionarch.shared.core.types import Timestamp, freeze_array

ColorOrder = Literal["bgr", "rgb", "gray"]


@dataclass(frozen=True, kw_only=True, eq=False)
class Modality:
    """Base class of every stream payload.

    Attributes:
        t: Capture time of this payload.
    """

    t: Timestamp


M = TypeVar("M", bound=Modality)


@dataclass(frozen=True, kw_only=True, slots=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics in pixels (needed for 3D perception later)."""

    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self) -> None:
        if self.fx <= 0 or self.fy <= 0:
            raise ContractViolation("focal lengths must be positive")


@dataclass(frozen=True, kw_only=True, eq=False)
class Image(Modality):
    """A camera image.

    Attributes:
        pixels: ``H x W x 3`` uint8 for ``bgr`` / ``rgb``, ``H x W`` uint8 for ``gray``.
            Stored read-only.
        color: Channel order.
        intrinsics: Optional camera intrinsics.
    """

    pixels: NDArray[np.uint8]
    color: ColorOrder = "bgr"
    intrinsics: CameraIntrinsics | None = None

    def __post_init__(self) -> None:
        pixels = self.pixels
        if not isinstance(pixels, np.ndarray):
            raise ContractViolation(
                f"Image.pixels must be a numpy array, got {type(pixels).__name__}"
            )
        if pixels.dtype != np.uint8:
            raise ContractViolation(f"Image.pixels must be uint8, got {pixels.dtype}")
        expected_ndim = 2 if self.color == "gray" else 3
        if pixels.ndim != expected_ndim:
            raise ContractViolation(
                f"{self.color} image must have {expected_ndim} dims, got {pixels.ndim}"
            )
        if self.color != "gray" and pixels.shape[2] != 3:
            raise ContractViolation(
                f"{self.color} image must have 3 channels, got {pixels.shape[2]}"
            )
        if pixels.shape[0] == 0 or pixels.shape[1] == 0:
            raise ContractViolation("image must not be empty")
        object.__setattr__(self, "pixels", freeze_array(pixels))

    @property
    def height(self) -> int:
        """Image height in pixels."""
        return int(self.pixels.shape[0])

    @property
    def width(self) -> int:
        """Image width in pixels."""
        return int(self.pixels.shape[1])


@dataclass(frozen=True, kw_only=True, eq=False)
class Text(Modality):
    """A text stream: an instruction, a prompt, or a transcript.

    Attributes:
        text: The text content.
    """

    text: str


@dataclass(frozen=True, kw_only=True, eq=False)
class Observation:
    """A timestamped bundle of named streams from one source.

    Attributes:
        obs_id: Strictly increasing within a source.
        source_id: Identifier of the producing source.
        t: Reference time of the bundle.
        streams: Named payloads, e.g. ``{"cam0": Image(...)}``. Stored read-only.
        meta: Free-form metadata (not interpreted by the framework). Stored read-only.
    """

    obs_id: int
    source_id: str
    t: Timestamp
    streams: Mapping[str, Modality]
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.obs_id < 0:
            raise ContractViolation(f"obs_id must be >= 0, got {self.obs_id}")
        if not self.source_id:
            raise ContractViolation("source_id must not be empty")
        if not self.streams:
            raise ContractViolation("an observation needs at least one stream")
        for name, payload in self.streams.items():
            if not name:
                raise ContractViolation("stream names must not be empty")
            if not isinstance(payload, Modality):
                raise ContractViolation(
                    f"stream {name!r} is not a Modality: {type(payload).__name__}"
                )
        object.__setattr__(self, "streams", MappingProxyType(dict(self.streams)))
        object.__setattr__(self, "meta", MappingProxyType(dict(self.meta)))

    def stream(self, name: str, modality: type[M]) -> M:
        """Return stream ``name`` checked to be of type ``modality``."""
        try:
            payload = self.streams[name]
        except KeyError:
            raise ContractViolation(
                f"observation {self.obs_id} has no stream {name!r}; has {sorted(self.streams)}"
            ) from None
        if not isinstance(payload, modality):
            raise ContractViolation(
                f"stream {name!r} is {type(payload).__name__}, expected {modality.__name__}"
            )
        return payload

    def image(self, name: str) -> Image:
        """Return image stream ``name``."""
        return self.stream(name, Image)

    def provided(self) -> dict[str, type[Modality]]:
        """Stream names mapped to their modality types."""
        return {name: type(payload) for name, payload in self.streams.items()}


@dataclass(frozen=True, slots=True)
class StreamSpec:
    """One stream a model needs.

    Attributes:
        name: Stream name.
        modality: Required modality type (subclasses are accepted).
        required: Whether the stream must be present.
    """

    name: str
    modality: type[Modality]
    required: bool = True


@dataclass(frozen=True)
class ObservationSpec:
    """The streams a model needs; checked against sources at assembly and per observation."""

    streams: tuple[StreamSpec, ...]

    def __post_init__(self) -> None:
        names = [s.name for s in self.streams]
        if len(names) != len(set(names)):
            raise ConfigError(f"duplicate stream names in ObservationSpec: {names}")

    def check_provided(self, provided: Mapping[str, type[Modality]]) -> None:
        """Fail fast at assembly: :class:`ConfigError` if a source cannot satisfy this spec."""
        for spec in self.streams:
            if spec.name not in provided:
                if spec.required:
                    raise ConfigError(
                        f"required stream {spec.name!r} ({spec.modality.__name__}) "
                        f"is not provided; "
                        f"source provides {sorted(provided)}"
                    )
                continue
            if not issubclass(provided[spec.name], spec.modality):
                raise ConfigError(
                    f"stream {spec.name!r} is {provided[spec.name].__name__}, "
                    f"model needs {spec.modality.__name__}"
                )

    def validate(self, obs: Observation) -> None:
        """Raise :class:`ContractViolation` if ``obs`` does not satisfy this spec."""
        for spec in self.streams:
            if spec.name in obs.streams or spec.required:
                obs.stream(spec.name, spec.modality)
