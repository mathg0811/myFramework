"""Camera from labelled court points and a venue profile (ADR-0002 §2.4, #91).

The labelling tool stores where each named court reference was clicked; the venue profile holds
where that reference nominally is in the world, with a tolerance. :func:`calibrate_from_labels`
pairs them and solves the camera with :func:`visionarch.shared.ops.geometry.calibrate_camera`; the
report names every reference with its residual, so a reference that disagrees (a net set up at
the wrong height) is visible, not absorbed. The written file is what ``flight_phases`` reads as
``camera_file``.

A fixed camera only: every court point must come from the same camera position (D-050 moving
cameras: #93).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from visionarch.shared.core.errors import ConfigError
from visionarch.shared.ops.geometry import Calibration, calibrate_camera
from visionarch_data.contracts.events import EventLabels


@dataclass(frozen=True, kw_only=True)
class VenueReference:
    """A nominal world reference of a venue profile.

    Attributes:
        name: Reference name (the labelling vocabulary).
        world: Position in metres (venue frame, z up).
        tolerance_m: How far the real reference may be from ``world``.
    """

    name: str
    world: tuple[float, float, float]
    tolerance_m: float


@dataclass(frozen=True, kw_only=True)
class CourtCalibration:
    """A solved camera with the references used.

    Attributes:
        calibration: Camera and residuals.
        names: Reference names, in the order of the residuals.
    """

    calibration: Calibration
    names: tuple[str, ...]

    def to_dict(self, *, clip: str = "", venue: str = "") -> dict[str, Any]:
        """The camera file: camera, quality, and the per-reference report."""
        cal = self.calibration
        flagged = set(cal.outliers().tolist())
        return {
            "clip": clip,
            "venue": venue,
            "camera": cal.camera.to_dict(),
            "rms_px": float(cal.rms_px),
            "references": [
                {
                    "name": name,
                    "residual_px": float(cal.residuals_px[i]),
                    "normalized": float(cal.normalized[i]),
                    "outlier": i in flagged,
                }
                for i, name in enumerate(self.names)
            ],
        }


def calibrate_from_labels(
    labels: EventLabels, references: tuple[VenueReference, ...], *, click_px: float = 2.0
) -> CourtCalibration:
    """Solve the camera of a clip from its labelled court points.

    Raises:
        ConfigError: A labelled point is not in the venue profile, or fewer than six are labelled.
    """
    known = {r.name: r for r in references}
    unknown = [p.name for p in labels.court_points if p.name not in known]
    if unknown:
        raise ConfigError(f"court points not in the venue profile: {unknown}")
    if len(labels.court_points) < 6:
        raise ConfigError(
            f"{len(labels.court_points)} court point(s) labelled; the camera needs at least 6, "
            "not all on the floor (net top or antenna tops)"
        )
    names = tuple(p.name for p in labels.court_points)
    world = np.array([known[n].world for n in names], np.float64)
    image = np.array([p.point for p in labels.court_points], np.float64)
    tolerance = np.array([known[n].tolerance_m for n in names], np.float64)
    calibration = calibrate_camera(
        world, image, (labels.width, labels.height), tolerance_m=tolerance, click_px=click_px
    )
    return CourtCalibration(calibration=calibration, names=names)
