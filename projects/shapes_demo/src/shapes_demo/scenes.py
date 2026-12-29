"""Moving shapes on a noisy background, drawn with exact ground truth."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from visionarch.shared.types import Array, Head

HEIGHT, WIDTH, FPS = 96, 160, 25
SHAPES = ("circle", "square", "triangle")
LIGHT = ("bright", "dark")


@dataclass(frozen=True, slots=True)
class Shape:
    """Straight motion that bounces off the border."""

    kind: int
    size: float
    start: tuple[float, float]
    speed: tuple[float, float]  # pixels per frame
    colour: tuple[int, int, int]

    def centre(self, frame: int) -> tuple[float, float]:
        """Centre in pixels."""
        x, y = (
            _bounce(self.start[i] + self.speed[i] * frame, self.size, limit - self.size)
            for i, limit in enumerate((WIDTH, HEIGHT))
        )
        return x, y


def _bounce(value: float, low: float, high: float) -> float:
    span = high - low
    phase = (value - low) % (2 * span)
    return low + (phase if phase <= span else 2 * span - phase)


def random_shapes(rng: np.random.Generator) -> tuple[Shape, ...]:
    """One to three shapes."""
    return tuple(
        Shape(
            kind=int(rng.integers(len(SHAPES))),
            size=float(rng.uniform(7, 14)),
            start=(float(rng.uniform(15, 145)), float(rng.uniform(15, 81))),
            speed=(float(rng.uniform(-2, 2)), float(rng.uniform(-1.5, 1.5))),
            colour=tuple(int(v) for v in rng.integers(0, 256, 3)),  # type: ignore[arg-type]
        )
        for _ in range(rng.integers(1, 4))
    )


def draw(shapes: tuple[Shape, ...], frame: int, dark: bool, rng: np.random.Generator) -> Array:
    """One RGB image."""
    level = 50 if dark else 175
    canvas = np.full((HEIGHT, WIDTH, 3), level, np.uint8)
    for shape in shapes:
        x, y = shape.centre(frame)
        s, middle = shape.size, (round(x), round(y))
        colour = tuple(int(c * (0.5 if dark else 1.0)) for c in shape.colour)
        if shape.kind == 0:
            cv2.circle(canvas, middle, round(s), colour, -1, cv2.LINE_AA)
            continue
        corners = (
            [(-s, -s), (s, -s), (s, s), (-s, s)] if shape.kind == 1 else [(0, -s), (s, s), (-s, s)]
        )
        points = np.array([(x + dx, y + dy) for dx, dy in corners]).round().astype(np.int32)
        cv2.fillPoly(canvas, [points], colour, cv2.LINE_AA)
    noisy = canvas + rng.normal(0, 8, canvas.shape)
    image: Array = np.clip(noisy, 0, 255).astype(np.uint8)
    return image


def truth(shapes: tuple[Shape, ...], frame: int, dark: bool) -> dict[str, Head]:
    """What a perfect model would say."""
    centres = np.array([shape.centre(frame) for shape in shapes])
    sizes = np.array([[shape.size] for shape in shapes])
    boxes = np.concatenate([centres - sizes, centres + sizes], axis=1)
    arrays = {
        "xyxy_px": boxes,
        "score": np.ones(len(shapes)),
        "class_id": np.array([shape.kind for shape in shapes]),
    }
    light = np.array([[1.0 - dark, float(dark)]])
    return {
        "shape": Head("boxes", arrays, labels=SHAPES),
        "light": Head("classes", {"score": light}, labels=LIGHT),
    }
