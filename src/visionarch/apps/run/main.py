"""``visionarch run``: one source, from start to end."""

from __future__ import annotations

import signal
from pathlib import Path
from threading import Event as Flag
from types import FrameType

from visionarch.adapters.files import JsonlSink, Sinks, write_document
from visionarch.adapters.media import VideoSource
from visionarch.adapters.overlay import OverlaySink
from visionarch.apps.parts import Workshop, make_record
from visionarch.apps.run.config import RunConfig, assemble
from visionarch.apps.settings import load
from visionarch.modules.execution import run
from visionarch.shared.errors import InvalidInputError
from visionarch.shared.funcs.serialize import to_plain

SOURCES = {"video_file": VideoSource}
SINKS = {"jsonl": JsonlSink, "overlay": OverlaySink}


def main(path: str) -> dict[str, object]:
    """Run until the source ends or Ctrl-C; returns what happened."""
    config = load(RunConfig, path)
    if config.source is None:
        raise InvalidInputError(f"{path}: source is required")
    workshop, stopped = Workshop(config.project, config.machine), Flag()

    def stop(number: int, frame: FrameType | None) -> None:
        stopped.set()

    source = workshop.part(config.source, dict(SOURCES))
    parts = assemble(config, workshop, source)
    sink = Sinks(tuple(workshop.part(entry, dict(SINKS)) for entry in config.sinks))
    before = signal.signal(signal.SIGINT, stop)
    try:
        summary = run(source, parts.pipeline, parts.plan, sink, stopped.is_set)
    finally:
        signal.signal(signal.SIGINT, before)
    result = {
        "summary": to_plain(summary),
        "metrics": parts.metrics.summary(),
        "run": to_plain(make_record("run", config.model_dump(mode="json"))),
    }
    if config.report:
        write_document(Path(config.report), result)
    return result
