"""``visionarch serve``: the same steps as a run, one HTTP request per observation."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from visionarch.adapters.files import record_to_plain
from visionarch.adapters.media import decode_image
from visionarch.apps.parts import Workshop
from visionarch.apps.run.config import Assembled, RunConfig, assemble
from visionarch.apps.settings import load
from visionarch.modules.execution import Loop, advance_step, start
from visionarch.shared.errors import InvalidInputError, VisionArchError
from visionarch.shared.types import Clock, Observation, Timestamp

MAX_BYTES = 20_000_000
MAX_SOURCES = 64


@dataclass
class Session:
    """The loop of one source; its steps run one after another."""

    loop: Loop
    lock: Lock = field(default_factory=Lock)


class Service:
    """Loops by source."""

    def __init__(self, parts: Assembled, stream: str = "image") -> None:
        self.parts, self._stream = parts, stream
        self._sessions: dict[str, Session] = {}
        self._lock = Lock()

    def _session(self, source_id: str) -> Session:
        with self._lock:
            if source_id not in self._sessions:
                if len(self._sessions) >= MAX_SOURCES:
                    raise InvalidInputError(f"more than {MAX_SOURCES} sources")
                loop = start(source_id, self.parts.pipeline, self.parts.plan)
                self._sessions[source_id] = Session(loop)
            return self._sessions[source_id]

    def step(self, source_id: str, content: bytes) -> dict[str, object]:
        """Handle one encoded image; time is the arrival on this machine."""
        image = decode_image(content)
        session = self._session(source_id)
        with session.lock:
            now = Timestamp(time.monotonic_ns(), Clock.MONO)
            streams = {self._stream: replace(image, t=now)}
            observation = Observation(source_id, session.loop.last_seq + 1, now, streams)
            session.loop, record = advance_step(
                self.parts.pipeline, self.parts.plan, session.loop, observation
            )
        return record_to_plain(record)


def create_app(path: str) -> FastAPI:
    """The HTTP interface: ``POST /v1/steps/{source_id}`` with an encoded image as the body."""
    config = load(RunConfig, path)
    if config.control is not None or config.source is not None:
        raise InvalidInputError(f"{path}: a server has neither a source nor an actuator")
    service = Service(assemble(config, Workshop(config.project, config.machine)))
    app = FastAPI(title="visionarch", version="1")

    @app.get("/v1/health")
    def health() -> dict[str, object]:
        """Ready, with counters since the start."""
        return {"status": "ready", **service.parts.metrics.summary()}

    @app.post("/v1/steps/{source_id}")
    async def step(source_id: str, request: Request) -> dict[str, object]:
        """One observation in, one record out."""
        content = b""
        async for chunk in request.stream():
            content += chunk
            if len(content) > MAX_BYTES:
                raise HTTPException(413, f"more than {MAX_BYTES} bytes")
        try:
            return await run_in_threadpool(service.step, source_id, content)
        except InvalidInputError as error:
            raise HTTPException(422, str(error)) from error
        except VisionArchError as error:
            raise HTTPException(503, f"{type(error).__name__}: {error}") from error

    return app


def main(path: str, host: str, port: int) -> None:
    """Serve until stopped. The default host is reachable from this machine only."""
    import uvicorn

    uvicorn.run(create_app(path), host=host, port=port, log_level="warning")
