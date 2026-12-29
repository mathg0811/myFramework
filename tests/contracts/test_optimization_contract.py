from dataclasses import replace

import numpy as np
import pytest

from tests.contract_helpers import TWO_BOXES, artifact, person
from tests.fakes import Optimizer, camera
from visionarch.modules.inference import predict
from visionarch.modules.optimization import check_parity, optimize
from visionarch.shared.errors import InvalidInputError
from visionarch.shared.types import HeadSpec, Level, OptimizePlan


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
