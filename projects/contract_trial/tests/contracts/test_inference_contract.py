from dataclasses import replace

import numpy as np
import pytest

from tests_helpers import CASCADE, POSE, TWO_BOXES, person, pose
from visionarch_trial.adapters.fakes import MeanVector, camera
from visionarch_trial.modules.inference import cascade, combine, predict
from visionarch_trial.shared.errors import (
    ContractViolationError,
    DependencyTimeoutError,
    InvalidInputError,
    InvalidOutputError,
)
from visionarch_trial.shared.types import Head, Prediction, Stream


@pytest.mark.contract
def test_multi_head_batch_keeps_order_and_identity() -> None:
    model = person({**TWO_BOXES, "ball": np.array([[1.0, 1, 3, 3, 0.5]])}, heads=("person", "ball"))
    found = predict(model, (camera("a", 1), camera("b", 7)))
    assert [(p.source_id, p.seq) for p in found] == [("a", 1), ("b", 7)]
    assert set(found[0].heads) == {"person", "ball"}
    assert model.runtime.calls == 1  # type: ignore[attr-defined]


@pytest.mark.contract
def test_faults() -> None:
    with pytest.raises(InvalidOutputError):
        predict(person({"person": np.full((1, 5), np.nan)}), (camera("a", 0),))
    with pytest.raises(DependencyTimeoutError):
        predict(person(DependencyTimeoutError("late")), (camera("a", 0),), 0.01)
    with pytest.raises(ContractViolationError):
        predict(person({"other": TWO_BOXES["person"]}), (camera("a", 0),))
    with pytest.raises(InvalidInputError):
        predict(person(TWO_BOXES), (replace(camera("a", 0), streams=_renamed()),))


def _renamed() -> dict[str, Stream]:
    return {"left": camera("a", 0).streams["image"]}


@pytest.mark.contract
def test_cascade_maps_back_to_the_image_in_one_batch() -> None:
    second = pose(POSE)
    result = cascade(person(TWO_BOXES), second, CASCADE, camera("a", 0))
    assert second.runtime.calls == 1  # type: ignore[attr-defined]
    expected = [[[15, 10], [15, 30]], [[45, 10], [45, 30]]]
    np.testing.assert_allclose(result.heads["pose"].arrays["xy_px"], expected)
    spread = result.heads["pose"].uncertainty
    assert spread is not None
    assert spread.values.shape == (2, 2)
    assert result.members == ("det@1", "pose@1")
    best = cascade(person(TWO_BOXES), pose(POSE), replace(CASCADE, max_regions=1), camera("a", 0))
    assert best.heads["person"].arrays["score"].tolist() == [0.9]


@pytest.mark.contract
def test_cascade_without_regions_leaves_the_second_head_out() -> None:
    result = cascade(person({"person": np.zeros((0, 5))}), pose(POSE), CASCADE, camera("a", 0))
    assert set(result.heads) == {"person"}


@pytest.mark.contract
def test_ensemble_reports_disagreement() -> None:
    base = predict(person(TWO_BOXES), (camera("a", 0),))[0]
    members = tuple(
        Prediction(f"m{v}", "a", 0, base.t, {"speed": Head("vector", {"values": np.array([v])})})
        for v in (1.0, 3.0)
    )
    result = combine((*members, base), {"speed": MeanVector()})
    assert result.heads["speed"].arrays["values"].tolist() == [2.0]
    assert result.heads["speed"].uncertainty is not None
    assert "person" in result.heads
    with pytest.raises(InvalidInputError):
        combine(members, {})
