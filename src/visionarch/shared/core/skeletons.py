"""Keypoint skeleton definitions referenced by keypoint results and pose guardrails."""

from __future__ import annotations

from dataclasses import dataclass

from visionarch.shared.core.errors import ContractViolation
from visionarch.shared.core.registry import Registry


@dataclass(frozen=True, slots=True)
class Skeleton:
    """Names and topology of a keypoint set.

    Attributes:
        name: Registry name, e.g. ``"coco17"``.
        keypoints: Keypoint names in index order.
        edges: Bones as index pairs (used by bone-length and joint-angle guardrails).
        flip_pairs: Left/right counterparts as index pairs (used by the left/right swap guardrail).
        oks_sigmas: Per-keypoint falloff of the Object Keypoint Similarity (evaluation); empty if
            the skeleton has no published constants.
    """

    name: str
    keypoints: tuple[str, ...]
    edges: tuple[tuple[int, int], ...]
    flip_pairs: tuple[tuple[int, int], ...]
    oks_sigmas: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        k = len(self.keypoints)
        if k == 0:
            raise ContractViolation(f"skeleton {self.name!r} has no keypoints")
        if len(set(self.keypoints)) != k:
            raise ContractViolation(f"skeleton {self.name!r} has duplicate keypoint names")
        if self.oks_sigmas and (len(self.oks_sigmas) != k or min(self.oks_sigmas) <= 0):
            raise ContractViolation(f"skeleton {self.name!r}: oks_sigmas needs {k} positive values")
        for a, b in (*self.edges, *self.flip_pairs):
            if not (0 <= a < k and 0 <= b < k) or a == b:
                raise ContractViolation(f"skeleton {self.name!r}: invalid index pair ({a}, {b})")

    @property
    def num_keypoints(self) -> int:
        """Number of keypoints K."""
        return len(self.keypoints)


SKELETONS: Registry[Skeleton] = Registry("skeleton")

COCO17 = SKELETONS.add(
    "coco17",
    Skeleton(
        name="coco17",
        keypoints=(
            "nose",
            "left_eye",
            "right_eye",
            "left_ear",
            "right_ear",
            "left_shoulder",
            "right_shoulder",
            "left_elbow",
            "right_elbow",
            "left_wrist",
            "right_wrist",
            "left_hip",
            "right_hip",
            "left_knee",
            "right_knee",
            "left_ankle",
            "right_ankle",
        ),
        edges=(
            (15, 13),
            (13, 11),
            (16, 14),
            (14, 12),
            (11, 12),
            (5, 11),
            (6, 12),
            (5, 6),
            (5, 7),
            (6, 8),
            (7, 9),
            (8, 10),
            (1, 2),
            (0, 1),
            (0, 2),
            (1, 3),
            (2, 4),
            (3, 5),
            (4, 6),
        ),
        flip_pairs=((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)),
        # COCO keypoint evaluation constants (cocoapi, pycocotools/cocoeval.py)
        oks_sigmas=(
            0.026,
            0.025,
            0.025,
            0.035,
            0.035,
            0.079,
            0.079,
            0.072,
            0.072,
            0.062,
            0.062,
            0.107,
            0.107,
            0.087,
            0.087,
            0.089,
            0.089,
        ),
    ),
)
