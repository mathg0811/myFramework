"""Hand-made event and court-point labels of one clip (ADR-0002 §2.4.2, #78).

The only human ground truth of the attack metrics: the frames at which a player takes off, hits,
and lands, and the image positions of known court references (for the camera calibration). Frame
indices are exact; everything metric is derived later from these and the venue's nominal geometry.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

from visionarch.shared.core.errors import ContractViolation

EVENT_TYPES: tuple[str, ...] = ("takeoff", "contact", "landing")
"""Event vocabulary of the labelling tool, in the order they happen within one attack."""


def _point(value: Any, where: str) -> tuple[float, float] | None:
    if value is None:
        return None
    try:
        x, y = (float(v) for v in value)
    except (TypeError, ValueError):
        raise ContractViolation(f"{where}: a point is [x, y]") from None
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ContractViolation(f"{where}: point must be finite")
    return (x, y)


@dataclass(frozen=True, kw_only=True)
class EventMark:
    """One labelled event.

    Attributes:
        event_type: One of :data:`EVENT_TYPES`.
        frame: Frame index in the clip (0-based, decoding order).
        player: Free player label, consistent within the clip (e.g. ``"p1"``).
        attack: Attack number within the clip, grouping take-off, contact, and landing.
        point: Optional image position (pixels), e.g. the hitting hand at contact.
    """

    event_type: str
    frame: int
    player: str
    attack: int
    point: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if self.event_type not in EVENT_TYPES:
            raise ContractViolation(f"event mark: unknown event type {self.event_type!r}")
        if self.frame < 0 or self.attack < 0 or not self.player:
            raise ContractViolation(f"event mark: invalid frame / attack / player in {self}")
        object.__setattr__(self, "point", _point(self.point, "event mark"))

    def to_dict(self) -> dict[str, Any]:
        """Serialize."""
        return {
            "event_type": self.event_type,
            "frame": self.frame,
            "player": self.player,
            "attack": self.attack,
            "point": None if self.point is None else list(self.point),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EventMark:
        """Rebuild from :meth:`to_dict` output."""
        return cls(
            event_type=str(data["event_type"]),
            frame=int(data["frame"]),
            player=str(data["player"]),
            attack=int(data["attack"]),
            point=data.get("point"),
        )


@dataclass(frozen=True, kw_only=True)
class CourtPoint:
    """The image position of a named court reference (its world position is in the venue profile).

    Attributes:
        name: Reference name, e.g. ``"antenna_left_top"`` (vocabulary of the venue profile).
        frame: Frame it was clicked on (a moving camera needs points on several frames, D-050).
        point: Image position in pixels.
    """

    name: str
    frame: int
    point: tuple[float, float]

    def __post_init__(self) -> None:
        if not self.name or self.frame < 0:
            raise ContractViolation(f"court point: invalid name / frame in {self}")
        point = _point(self.point, f"court point {self.name!r}")
        object.__setattr__(self, "point", point)

    def to_dict(self) -> dict[str, Any]:
        """Serialize."""
        return {"name": self.name, "frame": self.frame, "point": list(self.point)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CourtPoint:
        """Rebuild from :meth:`to_dict` output."""
        return cls(name=str(data["name"]), frame=int(data["frame"]), point=data["point"])


@dataclass(frozen=True, kw_only=True)
class EventLabels:
    """All labels of one clip.

    Attributes:
        clip: Clip path relative to ``$VISIONARCH_DATA`` (or a clip id).
        fps: Frame rate the frame indices refer to.
        frames: Number of frames in the clip.
        width: Frame width in pixels.
        height: Frame height in pixels.
        venue: Venue profile name (nominal court geometry and tolerances), may be empty.
        events: Event marks, sorted by frame.
        court_points: Court references, at most one per name.
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    clip: str
    fps: float
    frames: int
    width: int
    height: int
    venue: str = ""
    events: tuple[EventMark, ...] = ()
    court_points: tuple[CourtPoint, ...] = ()

    def __post_init__(self) -> None:
        if not self.clip or self.fps <= 0 or min(self.frames, self.width, self.height) < 1:
            raise ContractViolation(f"event labels: invalid clip description for {self.clip!r}")
        events = tuple(sorted(self.events, key=lambda e: (e.frame, e.player, e.event_type)))
        for event in events:
            if event.frame >= self.frames:
                raise ContractViolation(f"event labels: frame {event.frame} beyond the clip")
            self._check_inside(event.point, f"{event.event_type}@{event.frame}")
        names = [p.name for p in self.court_points]
        if len(names) != len(set(names)):
            raise ContractViolation("event labels: a court point is labelled twice")
        for court in self.court_points:
            if court.frame >= self.frames:
                raise ContractViolation(
                    f"event labels: court point frame {court.frame} beyond clip"
                )
            self._check_inside(court.point, court.name)
        seen: set[tuple[str, int, str]] = set()
        for event in events:
            key = (event.player, event.attack, event.event_type)
            if key in seen:
                raise ContractViolation(
                    f"event labels: {event.event_type} of {event.player} attack {event.attack} "
                    "is labelled twice"
                )
            seen.add(key)
        object.__setattr__(self, "events", events)
        object.__setattr__(self, "court_points", tuple(self.court_points))

    def _check_inside(self, point: tuple[float, float] | None, what: str) -> None:
        if point is not None and not (0 <= point[0] <= self.width and 0 <= point[1] <= self.height):
            raise ContractViolation(f"event labels: {what} lies outside the frame")

    def to_dict(self) -> dict[str, Any]:
        """Serialize."""
        return {
            "schema_version": self.SCHEMA_VERSION,
            "clip": self.clip,
            "fps": self.fps,
            "frames": self.frames,
            "width": self.width,
            "height": self.height,
            "venue": self.venue,
            "events": [e.to_dict() for e in self.events],
            "court_points": [p.to_dict() for p in self.court_points],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EventLabels:
        """Rebuild from :meth:`to_dict` output.

        Raises:
            ContractViolation: Unsupported schema version or invalid content.
        """
        if data.get("schema_version") != cls.SCHEMA_VERSION:
            raise ContractViolation(f"event labels: schema {data.get('schema_version')!r}")
        return cls(
            clip=str(data["clip"]),
            fps=float(data["fps"]),
            frames=int(data["frames"]),
            width=int(data["width"]),
            height=int(data["height"]),
            venue=str(data.get("venue", "")),
            events=tuple(EventMark.from_dict(e) for e in data.get("events", ())),
            court_points=tuple(CourtPoint.from_dict(p) for p in data.get("court_points", ())),
        )
