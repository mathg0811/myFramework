"""Project code enters by configuration, and only from the project package."""

from typing import cast

import numpy as np
import pytest

from tests_helpers import TWO_BOXES, person, pipeline, plan
from visionarch_trial.adapters.fakes import ListSink, ListSource, camera
from visionarch_trial.apps.assembly import build_part
from visionarch_trial.modules.execution import Pipeline, run
from visionarch_trial.modules.inference import predict
from visionarch_trial.modules.reasoning import AnalyzerPort
from visionarch_trial.shared.errors import InvalidInputError
from visionarch_trial.shared.types import Observation, Prediction

BALL = {"type": "project_parts:BallHeight", "params": {"line_px": 5.0}}


def test_project_analyzer_runs_from_config() -> None:
    model = person({**TWO_BOXES, "ball": np.array([[1.0, 1, 3, 3, 0.5]])}, heads=("person", "ball"))

    def call(observation: Observation, timeout_s: float | None) -> Prediction:
        return predict(model, (observation,), timeout_s)[0]

    analyzer = cast(AnalyzerPort, build_part(BALL, {}, "project_parts"))
    parts = Pipeline(("person", "ball"), call, pipeline(None).metrics, analyzers=(analyzer,))
    sink = ListSink()
    run(ListSource("a", [camera("a", 0)]), parts, plan(), sink)
    state = sink.records[0].decision.state
    assert state is not None
    assert state.values["ball_above"].arrays["values"].tolist() == [1.0]


@pytest.mark.parametrize(
    "entry",
    [
        {"type": "nothing"},
        {"type": "os:system", "params": {}},
        {**BALL, "params": {"typo": 1}},
        {**BALL, "extra": 1},
        {"type": "project_parts:Missing"},
    ],
)
def test_config_mistakes_are_named_at_assembly(entry: dict[str, object]) -> None:
    with pytest.raises(InvalidInputError):
        build_part(entry, {}, "project_parts")
