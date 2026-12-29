from __future__ import annotations

import numpy as np
import pytest

from visionarch.apps.testing import STANDING_COCO17
from visionarch.shared.core import ContractViolation
from visionarch.shared.ops.kinematics import COCO17_SEGMENTS, centre_of_mass

pytestmark = pytest.mark.unit


def standing(height_px: float = 100.0, x: float = 0.0, foot_y: float = 0.0) -> np.ndarray:
    """(17, 2) COCO17 keypoints of a person standing with the ankles at ``(x, foot_y)``."""
    return STANDING_COCO17 * height_px + (x - 0.5 * height_px, foot_y - 0.98 * height_px)


def test_segment_masses_sum_to_one() -> None:
    assert sum(s.mass for s in COCO17_SEGMENTS) == pytest.approx(1.0)


def test_symmetric_person_has_the_com_on_the_midline_near_the_hips() -> None:
    points = standing(100.0, x=50.0, foot_y=200.0)[None]
    com, coverage = centre_of_mass(points, np.ones((1, 17), bool))
    assert com[0, 0] == pytest.approx(50.0)
    # Humans stand with the CoM at about 55-57 % of their height.
    assert 0.52 < (200.0 - com[0, 1]) / 100.0 < 0.60
    assert coverage[0] == pytest.approx(1.0)


def test_com_translates_with_the_body() -> None:
    valid = np.ones((2, 17), bool)
    com, _ = centre_of_mass(np.stack([standing(), standing() + np.array([7.0, -30.0])]), valid)
    assert com[1] - com[0] == pytest.approx([7.0, -30.0])


def test_missing_segments_are_dropped_and_reported_in_coverage() -> None:
    valid = np.ones((1, 17), bool)
    valid[0, 9] = False  # left wrist: the left forearm-hand segment is gone
    _, coverage = centre_of_mass(standing()[None], valid)
    assert coverage[0] == pytest.approx(1.0 - 0.022)
    _, none = centre_of_mass(standing()[None], np.zeros((1, 17), bool))
    assert none[0] == 0.0


def test_one_missing_side_of_the_trunk_still_gives_a_trunk() -> None:
    valid = np.ones((1, 17), bool)
    valid[0, [5, 11]] = False  # left shoulder and hip: trunk from the right side only
    _, coverage = centre_of_mass(standing()[None], valid)
    assert coverage[0] == pytest.approx(1.0 - 0.028 - 0.100)


def test_shape_mismatch_is_a_contract_violation() -> None:
    with pytest.raises(ContractViolation):
        centre_of_mass(np.zeros((1, 17, 2)), np.ones((1, 16), bool))
    with pytest.raises(ContractViolation):
        centre_of_mass(np.zeros((1, 5, 2)), np.ones((1, 5), bool))
