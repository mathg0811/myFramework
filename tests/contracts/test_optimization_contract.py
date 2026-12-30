from dataclasses import replace

import numpy as np
import pytest

from tests.contract_helpers import TWO_BOXES, artifact, person
from tests.fakes import Optimizer, camera
from visionarch.modules.inference import predict
from visionarch.modules.optimization import check_parity, optimize
from visionarch.shared.errors import InvalidInputError
from visionarch.shared.types import Head, HeadSpec, Level, OptimizePlan, Prediction


@pytest.mark.contract
def test_definition_survives_and_lineage_points_back() -> None:
    model = artifact("det", HeadSpec("person", "boxes"))
    result = optimize(model, OptimizePlan("fp16", "onnx"), Optimizer())
    assert (result.spec, result.precision) == (model.spec, "fp16")
    assert result.run.inputs == ("det@1",)
    with pytest.raises(InvalidInputError):
        optimize(model, OptimizePlan("int8", "onnx"), Optimizer())
    with pytest.raises(InvalidInputError):
        optimize(replace(model, format="torch"), OptimizePlan("fp16", "onnx"), Optimizer())


@pytest.mark.contract
def test_parity() -> None:
    moved = {"person": TWO_BOXES["person"] + np.array([0.5, 0, 0, 0, 0])}
    fewer = {"person": TWO_BOXES["person"][:1]}
    a, b, c = (predict(person(out), (camera("a", 0),))[0] for out in (TWO_BOXES, moved, fewer))
    key = "person.xyxy_px"
    assert check_parity(((a, b),), {key: 1.0})[0].level is Level.ACCEPT
    assert check_parity(((a, b),), {key: 0.1})[0].level is Level.REJECT
    assert check_parity(((a, c),), {key: 1.0})[0].level is Level.REJECT
    assert check_parity(((a, b),), {"ball.score": 1.0})[0].level is Level.REJECT


def detections(*rows: tuple[float, float, int]) -> Prediction:
    """Boxes of 10 x 10 pixels, given by left edge, score, and class."""
    head = Head(
        "boxes",
        {
            "xyxy_px": np.array([[x, 0, x + 10, 10] for x, _, _ in rows], np.float64).reshape(
                -1, 4
            ),
            "score": np.array([score for _, score, _ in rows], np.float64),
            "class_id": np.array([kind for _, _, kind in rows], np.int64),
        },
    )
    frame = camera("a", 0)
    return Prediction("m@1", "a", 0, frame.t, {"person": head})


@pytest.mark.contract
def test_boxes_are_compared_by_overlap_and_unmatched_boxes_are_limited() -> None:
    a = detections((0, 0.9, 0), (50, 0.8, 0), (90, 0.31, 0))
    swapped = detections((51, 0.82, 0), (0, 0.81, 0))  # other order; the weak box is gone
    keys = {"person.xyxy_px": 1.0, "person.score": 0.1}

    def levels(other: Prediction, tolerances: dict[str, float]) -> list[Level]:
        return [verdict.level for verdict in check_parity(((a, other),), tolerances)]

    accept, reject = Level.ACCEPT, Level.REJECT
    assert levels(swapped, {**keys, "person.unmatched": 0.2}) == [accept] * 3  # 1 of 5 boxes
    assert levels(swapped, {**keys, "person.unmatched": 0.19}) == [reject] * 3
    assert levels(swapped, keys) == [reject] * 2
    assert levels(swapped, {"person.score": 0.05, "person.unmatched": 0.2}) == [reject, accept]
    other_class = detections((0, 0.9, 1), (50, 0.8, 0), (90, 0.31, 0))
    assert levels(other_class, {"person.unmatched": 0.3}) == [reject]
    empty = detections()
    assert check_parity(((empty, empty),), keys)[0].level is accept


@pytest.mark.contract
def test_parity_names_what_cannot_be_compared() -> None:
    a = detections((0, 0.9, 0))
    assert "missing" in check_parity(((a, a),), {"person.depth": 1.0})[0].reason
    vector = replace(a, heads={"person": Head("vector", {"values": np.zeros(1)})})
    assert check_parity(((a, vector),), {"person.score": 1.0})[0].level is Level.REJECT
    with pytest.raises(InvalidInputError):
        check_parity(((vector, vector),), {"person.unmatched": 0.0})
