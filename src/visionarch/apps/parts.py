"""The framework's own parts by name, and models by reference."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from visionarch.adapters.codecs import CODECS
from visionarch.adapters.combiners import MeanValues, MergeBoxes
from visionarch.adapters.files import FileStore, read_document
from visionarch.adapters.iou_tracker import IouTracker
from visionarch.adapters.machine import code_version, describe_machine
from visionarch.adapters.ort_runtime import OrtRuntime
from visionarch.adapters.registry import ModelRegistry
from visionarch.apps.assembly import build_part
from visionarch.apps.lifecycle.flow import LifecycleState
from visionarch.apps.settings import Entry, Machine, ModelFile, load
from visionarch.modules.execution import PredictPort
from visionarch.modules.inference import CascadePlan, Predictor, cascade, combine, predict
from visionarch.shared.errors import InvalidInputError
from visionarch.shared.funcs.serialize import content_sha256
from visionarch.shared.types import (
    ModelArtifact,
    ModelSpec,
    Observation,
    Prediction,
    RunRecord,
)

ANALYZERS = {"iou_tracker": IouTracker}
COMBINERS = {"merge_boxes": MergeBoxes, "mean_values": MeanValues}


def make_record(kind: str, config: object, inputs: tuple[str, ...] = ()) -> RunRecord:
    """Origin of a result made on this machine."""
    digest = content_sha256(config)
    run_id = f"{kind}-{digest[:12]}"
    return RunRecord(run_id, kind, digest, code_version(), describe_machine(), inputs)


class Workshop:
    """Builds the parts of one configuration file on one machine."""

    def __init__(self, project: str, machine: Machine) -> None:
        self.project, self.machine = project, machine
        self.root = Path(machine.root)
        self.store = FileStore(self.root / "store")
        self.registry = ModelRegistry(self.root / "models")

    def part(
        self, entry: Entry, known: dict[str, Callable[..., Any]], given: tuple[object, ...] = ()
    ) -> Any:
        """One part of this framework or of the project."""
        return build_part(entry.model_dump(), known, self.project, given)

    def codec(self, spec: ModelSpec) -> Any:
        """The codec named by the model definition; trained models use the grid codec."""
        entry = Entry.model_validate(spec.params.get("codec", {"type": "grid"}))
        return self.part(entry, dict(CODECS), (spec,))

    def artifact(self, reference: str) -> ModelArtifact:
        """A model by reference.

        ``name@number`` is a released model, a YAML file describes an external one, and the state
        file of a build stands for its candidate, so that a person can try it before approving.
        """
        if reference.endswith("-state.json"):
            state = read_document(LifecycleState, Path(reference))
            if state.candidate is None:
                raise InvalidInputError(f"{reference}: no candidate in stage {state.stage}")
            return state.candidate
        if not reference.endswith((".yaml", ".yml")):
            return self.registry.get(reference)
        file = load(ModelFile, reference)
        if file.model.weights is None:
            raise InvalidInputError(f"{reference}: model.weights is required")
        return ModelArtifact(
            name=file.model.name,
            version=file.version,
            spec=file.model,
            format=file.format,
            precision=file.precision,
            files=(file.model.weights,),
            run=RunRecord(f"external-{file.version}", "external", "", "", {}, ()),
            license=file.license,
            license_notes=file.license_notes,
        )

    def predictor(self, artifact: ModelArtifact) -> Predictor:
        """Load a model on the configured device."""
        if artifact.format != "onnx":
            raise InvalidInputError(f"no runtime for format {artifact.format!r}")
        path = self.store.path(artifact.files[0])
        device, threads = self.machine.device, self.machine.threads
        runtime = OrtRuntime(path, device, threads, artifact.precision)
        return Predictor(artifact, self.codec(artifact.spec), runtime)

    def predict_port(self, entry: Entry) -> PredictPort:
        """One model, a cascade of two, or an ensemble."""
        known: dict[str, Callable[..., Any]] = {
            "model": self._model,
            "cascade": self._cascade,
            "ensemble": self._ensemble,
        }
        port: PredictPort = self.part(entry, known)
        return port

    def _model(self, model: str) -> PredictPort:
        predictor = self.predictor(self.artifact(model))

        def call(observation: Observation, timeout_s: float | None, /) -> Prediction:
            return predict(predictor, (observation,), timeout_s)[0]

        return call

    def _cascade(self, first: str, second: str, **plan: Any) -> PredictPort:
        one, two = (self.predictor(self.artifact(name)) for name in (first, second))
        settings = CascadePlan(**plan)

        def call(observation: Observation, timeout_s: float | None, /) -> Prediction:
            return cascade(one, two, settings, observation, timeout_s)

        return call

    def _ensemble(self, models: list[str], combiners: dict[str, Any]) -> PredictPort:
        predictors = [self.predictor(self.artifact(name)) for name in models]
        merge = {
            head: self.part(Entry.model_validate(entry), dict(COMBINERS))
            for head, entry in combiners.items()
        }

        def call(observation: Observation, timeout_s: float | None, /) -> Prediction:
            share = None if timeout_s is None else timeout_s / len(predictors)
            found = [predict(p, (observation,), share)[0] for p in predictors]
            return combine(tuple(found), merge)

        return call
