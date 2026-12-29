"""The internal packet that travels between pipeline stages.

It never leaves the pipeline: sinks receive a :class:`~visionarch.shared.core.io.ResultRecord`
instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from visionarch.shared.core.guard import Verdict
from visionarch.shared.core.observation import Observation
from visionarch.shared.core.results import Result


@dataclass(eq=False)
class Packet:
    """Work item for one observation, filled in progressively by the stages.

    Attributes:
        observation: The input.
        model_id: Model that produced the predictions (changes after a backend switch).
        predictions: Named outputs; after the guard stage only accepted outputs remain.
        verdicts: Every guardrail, shield, and fallback decision, in order.
        timings_s: Stage name → seconds spent on this packet.
        born_s: ``time.perf_counter()`` when the source handed the observation over (a live
            frame's arrival); the sink stage measures end-to-end latency (queueing included) from
            it.
    """

    observation: Observation
    model_id: str = ""
    predictions: dict[str, Result] = field(default_factory=dict)
    verdicts: list[Verdict] = field(default_factory=list)
    timings_s: dict[str, float] = field(default_factory=dict)
    born_s: float = 0.0
