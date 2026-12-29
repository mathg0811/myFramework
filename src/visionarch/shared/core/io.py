"""I/O contracts: observation sources and result sinks (`docs/ARCHITECTURE.md` §5.6).

Sinks receive a :class:`ResultRecord` defined here, never the pipeline's internal packet, so ``io``
depends only
on ``core`` (ER-2, `docs/ENGINEERING.md`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol

from visionarch.shared.core.errors import ContractViolation
from visionarch.shared.core.guard import Verdict
from visionarch.shared.core.observation import Modality, Observation
from visionarch.shared.core.registry import Registry
from visionarch.shared.core.results import Prediction, result_from_dict
from visionarch.shared.core.types import Timestamp


@dataclass(frozen=True, kw_only=True)
class SourceInfo:
    """What a source provides.

    Attributes:
        source_id: Identifier of the source.
        streams: Stream name → modality type; checked against each model's ``ObservationSpec``.
        is_live: Live sources may drop data under backpressure; files never do.
        nominal_rate_hz: Expected observation rate, if known.
        length: Number of observations, if known.
    """

    source_id: str
    streams: Mapping[str, type[Modality]]
    is_live: bool = False
    nominal_rate_hz: float | None = None
    length: int | None = None

    def __post_init__(self) -> None:
        if not self.source_id:
            raise ContractViolation("SourceInfo.source_id must not be empty")
        if not self.streams:
            raise ContractViolation("a source must provide at least one stream")
        object.__setattr__(self, "streams", MappingProxyType(dict(self.streams)))


class ObservationSource(Protocol):
    """Produces observations with strictly increasing ``obs_id`` until it returns ``None``.

    ``read`` may raise :class:`~visionarch.shared.core.errors.SourceError` for a single bad item;
    the next ``read`` continues with the following item. The pipeline aborts after too many
    consecutive failures (FM-IN-01).
    """

    info: SourceInfo

    def open(self) -> None:
        """Acquire the underlying resource."""
        ...

    def read(self) -> Observation | None:
        """Next observation, or ``None`` at the end of the stream."""
        ...

    def close(self) -> None:
        """Release the underlying resource."""
        ...


@dataclass(frozen=True, kw_only=True, eq=False)
class ResultRecord:
    """The outcome for one observation, as delivered to sinks.

    Attributes:
        obs_id: Observation id.
        source_id: Source id.
        t: Observation reference time.
        model_id: Model that produced the predictions.
        predictions: Named outputs after guardrails.
        verdicts: Every guardrail decision, in order.
        timings_s: Stage name → seconds.
        observation: The input itself, for sinks that render it (video overlays). Never
            serialized: records written to files stay free of source pixels (DATA_POLICY).
    """

    obs_id: int
    source_id: str
    t: Timestamp
    model_id: str
    predictions: Prediction
    verdicts: tuple[Verdict, ...] = ()
    timings_s: Mapping[str, float] = field(default_factory=dict)
    observation: Observation | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "predictions", MappingProxyType(dict(self.predictions)))
        object.__setattr__(self, "timings_s", MappingProxyType(dict(self.timings_s)))

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible data."""
        return {
            "obs_id": self.obs_id,
            "source_id": self.source_id,
            "t": {"t_ns": self.t.t_ns, "clock": self.t.clock},
            "model_id": self.model_id,
            "predictions": {name: r.to_dict() for name, r in self.predictions.items()},
            "verdicts": [v.to_dict() for v in self.verdicts],
            "timings_s": dict(self.timings_s),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ResultRecord:
        """Rebuild from :meth:`to_dict` output (results through the result-kind registry)."""
        try:
            return cls(
                obs_id=int(data["obs_id"]),
                source_id=str(data["source_id"]),
                t=Timestamp(int(data["t"]["t_ns"]), str(data["t"]["clock"])),
                model_id=str(data["model_id"]),
                predictions={name: result_from_dict(r) for name, r in data["predictions"].items()},
                verdicts=tuple(Verdict.from_dict(v) for v in data.get("verdicts", ())),
                timings_s={k: float(v) for k, v in data.get("timings_s", {}).items()},
            )
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ContractViolation(f"invalid serialized record: {exc!r}") from None


class ResultSink(Protocol):
    """Consumes result records (JSON files, video overlays, metrics, ...)."""

    def write(self, record: ResultRecord) -> None:
        """Accept one record."""
        ...

    def flush(self) -> None:
        """Persist buffered records."""
        ...

    def close(self) -> None:
        """Flush and release resources."""
        ...


SOURCES: Registry[type[ObservationSource]] = Registry("source")
SINKS: Registry[type[ResultSink]] = Registry("sink")
