"""Synthetic scenes with exact answers (ADR-0002 §2.4.2): algorithm error apart from model error."""

from __future__ import annotations

import json

import numpy as np
import pytest

from visionarch.shared.core import ContractViolation
from visionarch.shared.ops.geometry import (
    Camera,
    G,
    calibrate_camera,
    fit_ballistic,
    flight_time_height,
    rodrigues,
    rotation_vector,
)

pytestmark = pytest.mark.unit

SIZE = (1920, 1080)
# Court references of the project's venue profile (indoor-men): x along the sideline, net at x = 9.
REFERENCES = np.array(
    [
        [0, 0, 0], [0, 9, 0], [6, 0, 0], [6, 9, 0], [9, 0, 0], [9, 9, 0], [12, 0, 0], [12, 9, 0],
        [18, 0, 0], [18, 9, 0], [9, 0, 2.43], [9, 9, 2.43], [9, 0, 3.23], [9, 9, 3.23],
    ],
    np.float64,
)  # fmt: skip
TOLERANCE = np.array([0.02] * 10 + [0.05, 0.05, 0.07, 0.07])
NET = [10, 11]


def look_at(position: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    forward = (target - position) / np.linalg.norm(target - position)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack([right, down, forward])  # rows: camera x (right), y (down), z (forward)
    return rotation, -rotation @ position


def rally_camera(k1: float = -0.06) -> Camera:
    """Like the tier-A rally: chest height, beyond the court's end, looking along the court."""
    rotation, translation = look_at(np.array([-9.0, 2.0, 1.4]), np.array([9.0, 4.5, 1.2]))
    return Camera(
        focal_px=1500.0, center=(960.0, 540.0), k1=k1, rotation=rotation,
        translation=translation, size=SIZE,
    )  # fmt: skip


def test_the_synthetic_scene_is_valid() -> None:
    uv = rally_camera().project(REFERENCES)
    assert np.all((uv >= 0) & (uv <= SIZE))


def test_rotation_round_trip() -> None:
    for vector in ([0, 0, 0], [0.1, -0.2, 0.3], [np.pi - 1e-9, 0, 0], [0, 2.0, 1.0]):
        assert np.allclose(rodrigues(rotation_vector(rodrigues(vector))), rodrigues(vector))


def test_exact_references_recover_the_camera() -> None:
    truth = rally_camera()
    calibration = calibrate_camera(
        REFERENCES, truth.project(REFERENCES), SIZE, tolerance_m=TOLERANCE
    )
    camera = calibration.camera
    assert camera.focal_px == pytest.approx(truth.focal_px, rel=1e-3)
    assert camera.k1 == pytest.approx(truth.k1, abs=2e-3)
    assert np.linalg.norm(camera.position - truth.position) < 0.01
    assert calibration.rms_px < 0.05
    assert len(calibration.outliers()) == 0


def test_click_noise_keeps_metric_scale_within_two_percent() -> None:
    truth = rally_camera()
    rng = np.random.default_rng(7)
    errors = []
    for _ in range(10):
        clicks = truth.project(REFERENCES) + rng.normal(0, 1.5, (len(REFERENCES), 2))
        camera = calibrate_camera(REFERENCES, clicks, SIZE, tolerance_m=TOLERANCE).camera
        attacker = np.array([[8.0, 3.0, 1.0]])  # an attacker's hip near the net
        errors.append(
            camera.metres_per_pixel_vertical(attacker)[0]
            / truth.metres_per_pixel_vertical(attacker)[0]
            - 1
        )
    assert np.max(np.abs(errors)) < 0.02


def test_a_net_at_the_wrong_height_is_named_not_absorbed() -> None:
    truth = rally_camera()
    actual = REFERENCES.copy()
    actual[NET, 2] = 2.24  # set up at the women's height, profile says men's
    actual[[12, 13], 2] = 3.04  # the antennas move with the net
    clicks = truth.project(actual)
    calibration = calibrate_camera(REFERENCES, clicks, SIZE, tolerance_m=TOLERANCE)
    flagged = set(calibration.outliers().tolist())
    assert flagged and flagged <= {10, 11, 12, 13}
    # The floor references still agree, so the camera stays usable.
    assert np.max(calibration.normalized[:10]) < 3


def test_floor_back_projection_round_trip() -> None:
    camera = rally_camera()
    floor = np.array([[3.0, 2.0, 0.0], [10.5, 7.0, 0.0], [16.0, 4.5, 0.0]])
    assert np.allclose(camera.on_plane(camera.project(floor)), floor, atol=1e-6)
    with pytest.raises(ContractViolation):
        camera.on_plane([[960.0, 1079.0]], z=50.0)  # a downward ray never meets a plane above


def test_a_point_above_a_known_floor_position_is_recovered() -> None:
    camera = rally_camera()
    above = np.array([[8.0, 3.0, 1.35], [12.0, 6.0, 3.1]])  # a CoM apex, a hand at contact
    found = camera.on_vertical(camera.project(above), above[:, :2])
    assert np.allclose(found, above, atol=1e-6)
    # A floor position 20 cm off along the line of sight moves the height by the ray's slope.
    off = camera.on_vertical(camera.project(above[:1]), above[:1, :2] + [0.2, 0.0])
    assert abs(off[0, 2] - 1.35) < 0.1


def test_camera_file_round_trip() -> None:
    camera = rally_camera()
    again = Camera.from_dict(json.loads(json.dumps(camera.to_dict())))
    points = np.array([[8.0, 3.0, 1.35], [0.0, 0.0, 0.0]])
    assert np.allclose(again.project(points), camera.project(points))
    bad = {**camera.to_dict(), "rotation": (2 * np.eye(3)).tolist()}
    with pytest.raises(ContractViolation):
        Camera.from_dict(bad)
    with pytest.raises(ContractViolation):
        Camera.from_dict({"focal_px": 1.0})


def test_projection_rejects_points_behind_the_camera() -> None:
    with pytest.raises(ContractViolation):
        rally_camera().project([[-20.0, 2.0, 1.4]])


@pytest.mark.parametrize("k1", [0.0, -0.06])
def test_gravity_gives_the_scale_at_the_players_depth(k1: float) -> None:
    camera = rally_camera(k1)
    t = np.arange(0, 0.6, 1 / 60)
    rise = 2.94 * t - G * t**2 / 2  # 0.44 m apex, 0.6 s flight
    hip = np.column_stack([np.full_like(t, 8.0), np.full_like(t, 3.0), 1.0 + rise])
    fit = fit_ballistic(t, camera.project(hip)[:, 1])
    assert fit.rise_m == pytest.approx(rise.max(), rel=0.03)
    assert fit.apex_t == pytest.approx(2.94 / G, abs=0.01)
    assert fit.residual_px < 0.5
    expected = 1 / camera.metres_per_pixel_vertical(hip[[len(t) // 2]])[0]
    assert fit.pixels_per_metre == pytest.approx(expected, rel=0.03)


def test_ballistic_fit_rejects_non_flight() -> None:
    t = np.arange(10) / 60
    with pytest.raises(ContractViolation):
        fit_ballistic(t, 500 - 100 * t**2)  # accelerating upward in the image: not free flight
    with pytest.raises(ContractViolation):
        fit_ballistic(t[:4], t[:4])
    with pytest.raises(ContractViolation):
        fit_ballistic(t, np.full(10, np.nan))


def test_flight_time_height() -> None:
    assert flight_time_height(0.6) == pytest.approx(G * 0.36 / 8)
    with pytest.raises(ContractViolation):
        flight_time_height(-0.1)


def test_calibration_input_errors() -> None:
    uv = rally_camera().project(REFERENCES)
    with pytest.raises(ContractViolation):
        calibrate_camera(REFERENCES[:5], uv[:5], SIZE)
    with pytest.raises(ContractViolation):
        calibrate_camera(REFERENCES[:10], uv[:10], SIZE)  # floor only: one plane
    with pytest.raises(ContractViolation):
        calibrate_camera(REFERENCES, uv, SIZE, tolerance_m=-1.0)
