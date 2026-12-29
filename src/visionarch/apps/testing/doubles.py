"""In-memory sources, sinks, and models for tests and notebooks."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from visionarch.shared.core.errors import InferenceError, SourceError
from visionarch.shared.core.io import ResultRecord, SourceInfo
from visionarch.shared.core.observation import Image, Observation, ObservationSpec, StreamSpec
from visionarch.shared.core.results import DetectionsResult, Prediction
from visionarch.shared.core.types import Timestamp


def image_observation(
    obs_id: int,
    *,
    source_id: str = "test",
    stream: str = "cam0",
    height: int = 48,
    width: int = 64,
    fps: float = 30.0,
) -> Observation:
    """A one-image observation whose pixel values encode ``obs_id`` (deterministic content)."""
    t = Timestamp(round(obs_id * 1e9 / fps), stream)
    pixels = np.full((height, width, 3), obs_id % 256, np.uint8)
    return Observation(
        obs_id=obs_id, source_id=source_id, t=t, streams={stream: Image(t=t, pixels=pixels)}
    )


class ListSource:
    """Serve a fixed list of observations, raising ``SourceError`` at scripted read positions.

    Args:
        observations: Observations in order.
        errors: Read positions (0-based, counting failed reads too) that raise instead of returning.
        source_id: Source id reported in ``info``.
    """

    def __init__(
        self,
        observations: Sequence[Observation],
        *,
        errors: Iterable[int] = (),
        source_id: str = "test",
    ) -> None:
        streams = observations[0].provided() if observations else {"cam0": Image}
        self.info = SourceInfo(source_id=source_id, streams=streams, length=len(observations))
        self._observations = list(observations)
        self._errors = set(errors)
        self._reads = 0
        self._next = 0
        self.opened = False
        self.closed = False

    def open(self) -> None:
        """Mark the source open."""
        self.opened = True

    def read(self) -> Observation | None:
        """Next observation, ``None`` at the end, or ``SourceError`` at a scripted position."""
        position = self._reads
        self._reads += 1
        if position in self._errors:
            raise SourceError(f"scripted read failure at position {position}")
        if self._next >= len(self._observations):
            return None
        obs = self._observations[self._next]
        self._next += 1
        return obs

    def close(self) -> None:
        """Mark the source closed."""
        self.closed = True


class MemorySink:
    """Keeps every record in a list."""

    def __init__(self) -> None:
        self.records: list[ResultRecord] = []
        self.flushed = False
        self.closed = False

    def write(self, record: ResultRecord) -> None:
        """Store the record."""
        self.records.append(record)

    def flush(self) -> None:
        """Mark flushed."""
        self.flushed = True

    def close(self) -> None:
        """Flush and mark closed."""
        self.flush()
        self.closed = True


class ScriptedModel:
    """A task model with one ``detections`` output and scripted failures.

    Each observation yields one box whose score is ``scores[obs_id % len(scores)]``.

    Args:
        failures: ``obs_id`` → errors raised on successive attempts for that observation.
        scores: Score cycle for the produced boxes.
        stream: Image stream the model reads.
        output: Output name.
        model_id: Reported model id.
    """

    def __init__(
        self,
        *,
        failures: Mapping[int, Sequence[InferenceError]] | None = None,
        scores: Sequence[float] = (0.9,),
        stream: str = "cam0",
        output: str = "det",
        model_id: str = "scripted@1",
    ) -> None:
        self.model_id = model_id
        self.input_spec = ObservationSpec((StreamSpec(stream, Image),))
        self.output_spec: Mapping[str, str] = {output: DetectionsResult.kind}
        self._failures = {k: list(v) for k, v in (failures or {}).items()}
        self._scores = tuple(scores)
        self._stream = stream
        self._output = output
        self.calls = 0

    def predict(self, batch: Sequence[Observation]) -> list[Prediction]:
        """One detection per observation, or the next scripted error."""
        self.calls += 1
        results: list[Prediction] = []
        for obs in batch:
            pending = self._failures.get(obs.obs_id)
            if pending:
                raise pending.pop(0)
            image = obs.image(self._stream)
            score = self._scores[obs.obs_id % len(self._scores)]
            box = np.array([[0, 0, image.width / 2, image.height / 2]], np.float32)
            results.append(
                {
                    self._output: DetectionsResult(
                        stream=self._stream,
                        boxes=box,
                        scores=np.array([score], np.float32),
                        class_ids=np.array([0], np.int32),
                    )
                }
            )
        return results
