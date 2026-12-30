"""``visionarch serve``: the same steps as a run, one HTTP request per observation."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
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
from visionarch.modules.reasoning import finish
from visionarch.shared.errors import InvalidInputError, VisionArchError
from visionarch.shared.funcs.serialize import to_plain
from visionarch.shared.types import Clock, Event, Observation, Timestamp

MAX_BYTES = 20_000_000
MAX_SOURCES = 64
IDLE_S = 600.0

logger = logging.getLogger(__name__)


@dataclass
class Session:
    """The loop of one source; its steps run one after another."""

    loop: Loop
    lock: Lock = field(default_factory=Lock)
    used_s: float = 0.0
    closed: bool = False


class Busy(Exception):
    """Every place for a source is taken by one in use."""


class Service:
    """Loops by source. A source ends when it is closed, or idle while its place is needed."""

    def __init__(self, parts: Assembled, stream: str = "image") -> None:
        self.parts, self._stream = parts, stream
        self._sessions: dict[str, Session] = {}
        self._lock = Lock()

    def _session(self, source_id: str) -> Session:
        with self._lock:
            if source_id not in self._sessions:
                if len(self._sessions) >= MAX_SOURCES:
                    self._end_longest_idle()
                loop = start(source_id, self.parts.pipeline, self.parts.plan)
                self._sessions[source_id] = Session(loop, used_s=time.monotonic())
            return self._sessions[source_id]

    def _end_longest_idle(self) -> None:
        source_id, session = min(self._sessions.items(), key=lambda item: item[1].used_s)
        idle = time.monotonic() - session.used_s >= IDLE_S
        if not idle or not session.lock.acquire(blocking=False):
            raise Busy(f"{MAX_SOURCES} sources are in use; close one or try again later")
        try:
            del self._sessions[source_id]
            self._end(session, "idle")
        finally:
            session.lock.release()

    def _end(self, session: Session, why: str) -> tuple[Event, ...]:
        """Close the memory of a source. The caller holds its lock."""
        session.closed = True
        events = finish(session.loop.memory, self.parts.pipeline.analyzers)
        self.parts.metrics.count("source_closed", {"reason": why})
        source_id = session.loop.memory.source_id
        logger.info("source %s closed (%s), events: %s", source_id, why, to_plain(events))
        return events

    def step(self, source_id: str, content: bytes) -> dict[str, object]:
        """Handle one encoded image; time is the arrival on this machine."""
        image = decode_image(content)
        while True:
            session = self._session(source_id)
            with session.lock:
                if session.closed:
                    continue  # it ended while this request waited; begin a new one
                now = Timestamp(time.monotonic_ns(), Clock.MONO)
                streams = {self._stream: replace(image, t=now)}
                observation = Observation(source_id, session.loop.last_seq + 1, now, streams)
                session.loop, record = advance_step(
                    self.parts.pipeline, self.parts.plan, session.loop, observation
                )
                session.used_s = time.monotonic()
            return record_to_plain(record)

    def close(self, source_id: str, why: str = "request") -> tuple[Event, ...] | None:
        """End one source and return its closing events; None if it is unknown."""
        with self._lock:
            session = self._sessions.pop(source_id, None)
        if session is None:
            return None
        with session.lock:
            return self._end(session, why)

    def close_all(self) -> None:
        """End every source when the server stops."""
        with self._lock:
            known = tuple(self._sessions)
        for source_id in known:
            self.close(source_id, "shutdown")


def _service(path: str) -> Service:
    config = load(RunConfig, path)
    if config.control is not None or config.source is not None:
        raise InvalidInputError(f"{path}: a server has neither a source nor an actuator")
    if config.sinks or config.report:
        raise InvalidInputError(f"{path}: a server answers its callers; it has no sinks or report")
    return Service(assemble(config, Workshop(config.project, config.machine)))


async def _body(request: Request) -> bytes:
    content = bytearray()
    async for chunk in request.stream():
        content.extend(chunk)
        if len(content) > MAX_BYTES:
            raise HTTPException(413, f"more than {MAX_BYTES} bytes")
    return bytes(content)


async def _answer(service: Service, source_id: str, content: bytes) -> dict[str, object]:
    """One step on a worker thread, with errors as status codes."""
    try:
        return await run_in_threadpool(service.step, source_id, content)
    except InvalidInputError as error:
        raise HTTPException(422, str(error)) from error
    except Busy as error:
        raise HTTPException(503, str(error)) from error
    except VisionArchError as error:
        raise HTTPException(503, f"{type(error).__name__}: {error}") from error


def create_app(path: str) -> FastAPI:
    """The HTTP interface: ``POST /v1/steps/{source_id}`` with an encoded image as the body."""
    service = _service(path)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield
        await run_in_threadpool(service.close_all)

    app = FastAPI(title="visionarch", version="1", lifespan=lifespan)

    @app.get("/v1/health")
    def health() -> dict[str, object]:
        """Ready, with counters since the start."""
        return {"status": "ready", **service.parts.metrics.summary()}

    @app.post("/v1/steps/{source_id}")
    async def step(source_id: str, request: Request) -> dict[str, object]:
        """One observation in, one record out."""
        return await _answer(service, source_id, await _body(request))

    @app.delete("/v1/steps/{source_id}")
    def close(source_id: str) -> dict[str, object]:
        """End a source; the answer holds its closing events."""
        events = service.close(source_id)
        if events is None:
            raise HTTPException(404, f"no source {source_id!r}")
        return {"schema_version": 1, "closing_events": to_plain(events)}

    return app


def main(path: str, host: str, port: int) -> None:
    """Serve until stopped. The default host is reachable from this machine only."""
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    uvicorn.run(create_app(path), host=host, port=port, log_level="warning")
