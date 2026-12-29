"""Camera geometry and ballistics in pure numpy (ADR-0002 §2.4): metres without pixel ratios.

* :func:`calibrate_camera` recovers a fixed camera from known world references (court lines, net,
  antennas) whose positions are *priors with tolerances*, not truths. Each reference is weighted by
  its tolerance as seen from the camera, outliers are down-weighted, and every reference gets a
  normalized residual, so a mis-specified one (a net installed 4 cm low) is named, not absorbed.
* :func:`fit_ballistic` uses gravity as the ruler: an airborne point's vertical image motion is a
  parabola whose acceleration is *g*, which gives pixels per metre at that point's depth.
* :func:`flight_time_height` is the calibration-free rise of a ballistic flight of duration *T*.

Conventions: world in metres with z up; image in pixels with y down; the camera looks along +z of
its own frame. One focal length (square pixels), principal point at the image centre, and one
radial distortion term — enough for phone cameras, few enough parameters for ~10 references.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from visionarch.shared.core.errors import ContractViolation

G: Final = 9.80665
"""Standard gravity, m/s²."""

F64 = NDArray[np.float64]


def rodrigues(rvec: ArrayLike) -> F64:
    """Rotation matrix of an axis-angle vector."""
    r = np.asarray(rvec, np.float64).reshape(3)
    theta = float(np.linalg.norm(r))
    if theta < 1e-12:
        return np.eye(3)
    k = r / theta
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    rotation: F64 = np.eye(3) + np.sin(theta) * kx + (1 - np.cos(theta)) * (kx @ kx)
    return rotation


def rotation_vector(rotation: ArrayLike) -> F64:
    """Axis-angle vector of a rotation matrix (inverse of :func:`rodrigues`)."""
    m = np.asarray(rotation, np.float64)
    cos = np.clip((np.trace(m) - 1) / 2, -1.0, 1.0)
    theta = float(np.arccos(cos))
    if theta < 1e-12:
        return np.zeros(3)
    if np.pi - theta < 1e-6:  # near 180°: the axis from the symmetric part
        axis = np.sqrt(np.clip((np.diag(m) + 1) / 2, 0, None))
        axis[1] = np.copysign(axis[1], m[0, 1] + m[1, 0])
        axis[2] = np.copysign(axis[2], m[0, 2] + m[2, 0])
        result: F64 = axis / np.linalg.norm(axis) * theta
        return result
    axis = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]]) / (2 * np.sin(theta))
    vector: F64 = axis * theta
    return vector


@dataclass(frozen=True, kw_only=True)
class Camera:
    """A pinhole camera with one radial distortion term.

    Attributes:
        focal_px: Focal length in pixels.
        center: Principal point ``(cx, cy)`` in pixels.
        k1: Radial distortion on normalized coordinates, ``x_d = x (1 + k1 r²)``.
        rotation: World → camera rotation (3 x 3).
        translation: World → camera translation (metres).
        size: Image ``(width, height)``.
    """

    focal_px: float
    center: tuple[float, float]
    k1: float
    rotation: F64
    translation: F64
    size: tuple[int, int]

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form (lists and floats)."""
        return {
            "focal_px": float(self.focal_px),
            "center": [float(c) for c in self.center],
            "k1": float(self.k1),
            "rotation": np.asarray(self.rotation, np.float64).tolist(),
            "translation": np.asarray(self.translation, np.float64).reshape(3).tolist(),
            "size": [int(s) for s in self.size],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Camera:
        """Rebuild from :meth:`to_dict` output.

        Raises:
            ContractViolation: Missing fields, or a rotation that is not a rotation.
        """
        try:
            rotation = np.asarray(data["rotation"], np.float64).reshape(3, 3)
            camera = cls(
                focal_px=float(data["focal_px"]),
                center=(float(data["center"][0]), float(data["center"][1])),
                k1=float(data["k1"]),
                rotation=rotation,
                translation=np.asarray(data["translation"], np.float64).reshape(3),
                size=(int(data["size"][0]), int(data["size"][1])),
            )
        except (KeyError, TypeError, ValueError, IndexError) as error:
            raise ContractViolation(f"camera: invalid description ({error})") from None
        if camera.focal_px <= 0 or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6):
            raise ContractViolation("camera: focal length must be positive, rotation orthonormal")
        return camera

    def to_camera(self, world: ArrayLike) -> F64:
        """World points ``(N, 3)`` in camera coordinates."""
        points = np.asarray(world, np.float64).reshape(-1, 3)
        result: F64 = points @ self.rotation.T + self.translation
        return result

    def project(self, world: ArrayLike) -> F64:
        """Image positions ``(N, 2)`` of world points ``(N, 3)``.

        Raises:
            ContractViolation: A point lies behind the camera.
        """
        cam = self.to_camera(world)
        if np.any(cam[:, 2] <= 1e-9):
            raise ContractViolation("project: a point lies behind the camera")
        xy = cam[:, :2] / cam[:, 2:3]
        r2 = np.sum(xy * xy, axis=1, keepdims=True)
        image: F64 = xy * (1 + self.k1 * r2) * self.focal_px + np.asarray(self.center)
        return image

    def undistort(self, image: ArrayLike) -> F64:
        """Normalized, undistorted rays ``(N, 2)`` of image positions (fixed-point inversion)."""
        uv = np.asarray(image, np.float64).reshape(-1, 2)
        distorted = (uv - np.asarray(self.center)) / self.focal_px
        xy: F64 = distorted.copy()
        for _ in range(20):
            r2 = np.sum(xy * xy, axis=1, keepdims=True)
            xy = distorted / (1 + self.k1 * r2)
        return xy

    @property
    def position(self) -> F64:
        """Camera centre in world coordinates."""
        centre: F64 = -self.rotation.T @ self.translation
        return centre

    def on_plane(self, image: ArrayLike, z: float = 0.0) -> F64:
        """World points ``(N, 3)`` where the rays of image positions meet the plane ``z``.

        Raises:
            ContractViolation: A ray is parallel to the plane or meets it behind the camera.
        """
        rays = np.column_stack([self.undistort(image), np.ones(len(np.atleast_2d(image)))])
        directions = rays @ self.rotation  # camera → world (rotation is orthonormal)
        origin = self.position
        if np.any(np.abs(directions[:, 2]) < 1e-12):
            raise ContractViolation("on_plane: a ray is parallel to the plane")
        scale = (z - origin[2]) / directions[:, 2]
        if np.any(scale <= 0):
            raise ContractViolation("on_plane: the plane lies behind the camera for a ray")
        points: F64 = origin + directions * scale[:, None]
        return points

    def on_vertical(self, image: ArrayLike, ground: ArrayLike) -> F64:
        """World points ``(N, 3)`` seen at image positions above floor positions ``(N, 2)``.

        Each ray is intersected with the vertical line through its ``(x, y)`` floor position (the
        point of the ray horizontally closest to it): the height of something whose floor position
        is known, e.g. a jumping player above the line between take-off and landing.

        Raises:
            ContractViolation: A ray is vertical, or the point lies behind the camera.
        """
        rays = np.column_stack([self.undistort(image), np.ones(len(np.atleast_2d(image)))])
        directions = rays @ self.rotation
        origin = self.position
        horizontal = directions[:, :2]
        norm2 = np.sum(horizontal * horizontal, axis=1)
        if np.any(norm2 < 1e-12):
            raise ContractViolation("on_vertical: a ray is vertical")
        target = np.asarray(ground, np.float64).reshape(-1, 2) - origin[:2]
        scale = np.sum(target * horizontal, axis=1) / norm2
        if np.any(scale <= 0):
            raise ContractViolation("on_vertical: the point lies behind the camera")
        points: F64 = origin + directions * scale[:, None]
        return points

    def on_facing_plane(self, image: ArrayLike, ground: ArrayLike) -> F64:
        """World points ``(N, 3)`` where rays meet the vertical plane through a floor position.

        The plane passes through the ``(x, y)`` floor position and faces the camera (its normal is
        the horizontal direction from the camera): a person's body plane when only their feet are
        located. Motion along the line of sight is lost, as in any single view.

        Raises:
            ContractViolation: A ray is parallel to the plane or meets it behind the camera.
        """
        rays = np.column_stack([self.undistort(image), np.ones(len(np.atleast_2d(image)))])
        directions = rays @ self.rotation
        origin = self.position
        ground_xy = np.asarray(ground, np.float64).reshape(-1, 2)
        normal = ground_xy - origin[:2]
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        facing = np.sum(directions[:, :2] * normal, axis=1)
        if np.any(np.abs(facing) < 1e-12):
            raise ContractViolation("on_facing_plane: a ray is parallel to the plane")
        scale = np.sum((ground_xy - origin[:2]) * normal, axis=1) / facing
        if np.any(scale <= 0):
            raise ContractViolation("on_facing_plane: the plane lies behind the camera")
        points: F64 = origin + directions * scale[:, None]
        return points

    def metres_per_pixel_vertical(self, world: ArrayLike) -> F64:
        """Metres per image pixel for vertical motion at each world point ``(N, 3)``.

        Uses the projected length of a 1 cm vertical step, so perspective and distortion at that
        point are included.
        """
        points = np.asarray(world, np.float64).reshape(-1, 3)
        step = np.array([0.0, 0.0, 0.01])
        pixels = np.linalg.norm(self.project(points + step) - self.project(points), axis=1)
        result: F64 = 0.01 / pixels
        return result


def _dlt(world: F64, image: F64) -> F64:
    rows = []
    for (x, y, z), (u, v) in zip(world, image, strict=True):
        rows.append([x, y, z, 1, 0, 0, 0, 0, -u * x, -u * y, -u * z, -u])
        rows.append([0, 0, 0, 0, x, y, z, 1, -v * x, -v * y, -v * z, -v])
    a = np.asarray(rows)
    _, singular, vt = np.linalg.svd(a)
    if singular[-2] < 1e-9 * singular[0]:
        raise ContractViolation("calibrate_camera: references are degenerate (all on one plane?)")
    projection: F64 = vt[-1].reshape(3, 4)
    return projection


def _decompose(projection: F64) -> tuple[float, F64, F64]:
    """Focal length, rotation, and translation of a 3 x 4 projection (RQ decomposition)."""
    m = projection[:, :3]
    flip = np.eye(3)[::-1]
    q, r = np.linalg.qr((flip @ m).T)
    k = flip @ r.T @ flip
    rotation = flip @ q.T
    signs = np.diag(np.sign(np.diag(k)))
    k, rotation = k @ signs, signs @ rotation
    translation = np.linalg.solve(k, projection[:, 3])
    if np.linalg.det(rotation) < 0:
        rotation, translation = -rotation, -translation
    k = k / k[2, 2]
    return float((k[0, 0] + k[1, 1]) / 2), rotation, translation


@dataclass(frozen=True, kw_only=True)
class Calibration:
    """A camera recovered from references, and how well each reference agrees.

    Attributes:
        camera: The camera.
        residuals_px: Reprojection error of each reference, in pixels.
        normalized: Each residual divided by the reference's expected error (its tolerance seen
            from the camera, plus click noise). Above ~3 the reference disagrees with the others.
        rms_px: Root-mean-square reprojection error.
    """

    camera: Camera
    residuals_px: F64
    normalized: F64
    rms_px: float

    def outliers(self, threshold: float = 3.0) -> NDArray[np.intp]:
        """Indices of references whose normalized residual exceeds ``threshold``."""
        flagged: NDArray[np.intp] = np.flatnonzero(self.normalized > threshold)
        return flagged


def calibrate_camera(
    world: ArrayLike,
    image: ArrayLike,
    size: tuple[int, int],
    *,
    tolerance_m: ArrayLike | float = 0.02,
    click_px: float = 2.0,
    distortion: bool = True,
    iterations: int = 50,
) -> Calibration:
    """Recover a fixed camera from world references and their clicked image positions.

    Starts from a direct linear transform, then refines focal length, one radial term, rotation,
    and translation by iteratively reweighted least squares. Weights come from each reference's
    tolerance projected into the image (a net-top tolerance of 5 cm counts less than a court corner
    of 2 cm) plus click noise; residuals beyond three expected errors are down-weighted (Cauchy).

    Args:
        world: ``(N, 3)`` nominal reference positions in metres, ``N >= 6``, not all on one plane.
        image: ``(N, 2)`` clicked positions in pixels.
        size: Image ``(width, height)``; the principal point is fixed at its centre.
        tolerance_m: Per-reference (or one shared) world tolerance in metres.
        click_px: Expected click error in pixels.
        distortion: Estimate the radial term (off: ``k1 = 0``).
        iterations: Maximum refinement iterations.

    Raises:
        ContractViolation: Too few, mismatched, or degenerate references.
    """
    w = np.asarray(world, np.float64).reshape(-1, 3)
    uv = np.asarray(image, np.float64).reshape(-1, 2)
    if len(w) != len(uv) or len(w) < 6:
        raise ContractViolation("calibrate_camera: needs >= 6 matching world / image references")
    tolerance = np.broadcast_to(np.asarray(tolerance_m, np.float64), (len(w),)).copy()
    if np.any(tolerance < 0) or click_px <= 0:
        raise ContractViolation("calibrate_camera: tolerances must be >= 0 and click_px > 0")
    center = (size[0] / 2.0, size[1] / 2.0)
    focal, rotation, translation = _decompose(_dlt(w, uv))

    def camera_of(p: F64) -> Camera:
        return Camera(
            focal_px=float(p[0]),
            center=center,
            k1=float(p[1]),
            rotation=rodrigues(p[2:5]),
            translation=p[5:8],
            size=size,
        )

    params = np.concatenate([[focal, 0.0], rotation_vector(rotation), translation])
    free = np.ones(8, np.bool_)
    free[1] = distortion

    def sigma_of(cam: Camera) -> F64:
        depth = np.clip(cam.to_camera(w)[:, 2], 1e-3, None)
        result: F64 = np.sqrt(click_px**2 + (tolerance * cam.focal_px / depth) ** 2)
        return result

    def residual(p: F64, scale: F64) -> F64:
        try:
            error = camera_of(p).project(w) - uv
        except ContractViolation:
            return np.full(2 * len(w), 1e6)
        result: F64 = (error / scale[:, None]).ravel()
        return result

    damping = 1e-3
    for _ in range(iterations):
        cam = camera_of(params)
        sigma = sigma_of(cam)
        current = residual(params, sigma)
        per_point = np.hypot(current[0::2], current[1::2])
        robust = 1.0 / np.sqrt(1.0 + (per_point / 3.0) ** 2)  # Cauchy weights, c = 3 sigma
        scale = sigma / robust
        r0 = residual(params, scale)
        jacobian = np.zeros((len(r0), 8))
        for j in np.flatnonzero(free):
            step = 1e-6 * max(abs(params[j]), 1.0)
            bumped = params.copy()
            bumped[j] += step
            jacobian[:, j] = (residual(bumped, scale) - r0) / step
        jf = jacobian[:, free]
        normal = jf.T @ jf
        gradient = jf.T @ r0
        improved = False
        for _ in range(10):
            delta = np.linalg.solve(normal + damping * np.diag(np.diag(normal) + 1e-12), -gradient)
            trial = params.copy()
            trial[free] += delta
            if np.sum(residual(trial, scale) ** 2) < np.sum(r0**2):
                params, damping, improved = trial, max(damping / 10, 1e-9), True
                break
            damping *= 10
        if not improved or np.max(np.abs(delta)) < 1e-10 * max(1.0, np.max(np.abs(params))):
            break

    cam = camera_of(params)
    error = cam.project(w) - uv
    residuals = np.hypot(error[:, 0], error[:, 1])
    return Calibration(
        camera=cam,
        residuals_px=residuals,
        normalized=residuals / sigma_of(cam),
        rms_px=float(np.sqrt(np.mean(residuals**2))),
    )


@dataclass(frozen=True, kw_only=True)
class BallisticFit:
    """A constant-acceleration fit of an airborne point's vertical image position.

    Attributes:
        pixels_per_metre: Image scale at the point's depth, from the fitted acceleration and *g*.
        apex_t: Time of the highest point (seconds, same clock as the input).
        apex_y: Image row of the highest point (pixels, y down).
        rise_px: Height of the apex above the first sample, in pixels.
        residual_px: Root-mean-square deviation from the parabola.
        samples: Number of samples used.
    """

    pixels_per_metre: float
    apex_t: float
    apex_y: float
    rise_px: float
    residual_px: float
    samples: int

    @property
    def rise_m(self) -> float:
        """Rise from the first sample to the apex, in metres at the point's depth."""
        return self.rise_px / self.pixels_per_metre


def fit_ballistic(t_s: ArrayLike, y_px: ArrayLike, *, g: float = G) -> BallisticFit:
    """Fit ``y = a + b t + c t²`` to an airborne point and read the scale from ``c = g s / 2``.

    Valid for motion in a plane roughly facing the camera, away from strong distortion; the
    residual and the agreement with other estimates say how far to trust it.

    Raises:
        ContractViolation: Fewer than 5 samples, or a fit that does not curve downward in space
            (``c <= 0``: no free flight, or wrong samples).
    """
    t = np.asarray(t_s, np.float64).ravel()
    y = np.asarray(y_px, np.float64).ravel()
    if len(t) != len(y) or len(t) < 5:
        raise ContractViolation("fit_ballistic: needs >= 5 matching samples")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(y))):
        raise ContractViolation("fit_ballistic: samples must be finite")
    tc = t - t[0]
    c, b, a = np.polyfit(tc, y, 2)
    if c <= 0:
        raise ContractViolation("fit_ballistic: no downward acceleration — not a free flight")
    apex_tc = -b / (2 * c)
    apex_y = a + b * apex_tc + c * apex_tc**2
    fitted = a + b * tc + c * tc**2
    return BallisticFit(
        pixels_per_metre=float(2 * c / g),
        apex_t=float(t[0] + apex_tc),
        apex_y=float(apex_y),
        rise_px=float(y[0] - apex_y),
        residual_px=float(np.sqrt(np.mean((y - fitted) ** 2))),
        samples=len(t),
    )


def flight_time_height(flight_time_s: float, *, g: float = G) -> float:
    """Rise of a ballistic flight that leaves and returns to the same height: ``g T² / 8``.

    Raises:
        ContractViolation: A negative or non-finite flight time.
    """
    if not np.isfinite(flight_time_s) or flight_time_s < 0:
        raise ContractViolation(f"flight_time_height: invalid flight time {flight_time_s}")
    return float(g * flight_time_s**2 / 8)
