"""Event and court-point labelling tool (#78): a local web page served by the standard library.

``visionarch-data label`` starts a server on ``127.0.0.1`` that serves one clip and one page; the
page steps through frames, marks take-off / contact / landing per player and attack, clicks court
references, and saves :class:`~visionarch_data.contracts.events.EventLabels` back through the
server, which validates them before writing. Nothing leaves the machine.
"""

from __future__ import annotations

import json
import mimetypes
import re
from collections.abc import Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any

from visionarch.shared.core.errors import ConfigError, ContractViolation
from visionarch_data.contracts.events import EVENT_TYPES, EventLabels

_RANGE = re.compile(r"bytes=(\d*)-(\d*)$")
_CHUNK = 1 << 20


class LabelSession:
    """One clip being labelled: where it is, what it is, and where its labels go.

    Args:
        clip_path: The video file.
        clip_name: How the labels refer to the clip (relative to ``$VISIONARCH_DATA``).
        labels_path: JSON file to read existing labels from and write to.
        fps: Frame rate the frame indices refer to.
        frames: Frame count.
        width: Frame width.
        height: Frame height.
        venue: Venue profile name stored with the labels.
        court_points: Names of the court references to click, in order.
    """

    def __init__(
        self,
        *,
        clip_path: Path,
        clip_name: str,
        labels_path: Path,
        fps: float,
        frames: int,
        width: int,
        height: int,
        venue: str = "",
        court_points: Sequence[str] = (),
    ) -> None:
        if not clip_path.is_file():
            raise ConfigError(f"clip not found: {clip_path}")
        self.clip_path = clip_path
        self.labels_path = labels_path
        self.court_points = tuple(court_points)
        self.empty = EventLabels(
            clip=clip_name, fps=fps, frames=frames, width=width, height=height, venue=venue
        )

    def info(self) -> dict[str, Any]:
        """What the page needs to know about the clip and the vocabulary."""
        return {
            **self.empty.to_dict(),
            "event_types": list(EVENT_TYPES),
            "court_point_names": list(self.court_points),
        }

    def load(self) -> EventLabels:
        """Existing labels, or empty ones for this clip.

        Raises:
            ConfigError: The existing file belongs to another clip or cannot be read.
        """
        if not self.labels_path.is_file():
            return self.empty
        try:
            labels = EventLabels.from_dict(json.loads(self.labels_path.read_text("utf-8")))
        except (ValueError, KeyError, ContractViolation) as exc:
            raise ConfigError(f"{self.labels_path}: cannot read labels: {exc}") from None
        if labels.clip != self.empty.clip:
            raise ConfigError(f"{self.labels_path} labels {labels.clip!r}, not {self.empty.clip!r}")
        return labels

    def save(self, data: dict[str, Any]) -> EventLabels:
        """Validate and write labels sent by the page (atomically, so a crash never corrupts them).

        Raises:
            ContractViolation: Invalid labels, or labels of another clip or frame geometry.
        """
        labels = EventLabels.from_dict(data)
        mine = self.empty
        same = (labels.clip, labels.frames, labels.width, labels.height) == (
            mine.clip,
            mine.frames,
            mine.width,
            mine.height,
        )
        if not same:
            raise ContractViolation("labels describe another clip")
        self.labels_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.labels_path.with_suffix(self.labels_path.suffix + ".tmp")
        temporary.write_text(json.dumps(labels.to_dict(), indent=1) + "\n", encoding="utf-8")
        temporary.replace(self.labels_path)
        return labels


def _page() -> bytes:
    return resources.files("visionarch_data").joinpath("labeller.html").read_bytes()


def make_handler(session: LabelSession) -> type[BaseHTTPRequestHandler]:
    """A request handler bound to ``session``."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass  # quiet: the page reports what matters

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, _page(), "text/html; charset=utf-8")
            elif self.path == "/api/info":
                self._json(HTTPStatus.OK, session.info())
            elif self.path == "/api/labels":
                try:
                    self._json(HTTPStatus.OK, session.load().to_dict())
                except ConfigError as exc:
                    self._json(HTTPStatus.CONFLICT, {"error": str(exc)})
            elif self.path == "/video":
                self._video()
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

        def do_POST(self) -> None:
            if self.path != "/api/labels":
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            try:
                labels = session.save(json.loads(self.rfile.read(length)))
            except (ValueError, KeyError, TypeError, ContractViolation) as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._json(
                HTTPStatus.OK,
                {"saved": str(session.labels_path), "events": len(labels.events)},
            )

        def _video(self) -> None:
            size = session.clip_path.stat().st_size
            start, end = 0, size - 1
            status = HTTPStatus.OK
            match = _RANGE.match(self.headers.get("Range", ""))
            if match and (match.group(1) or match.group(2)):
                if match.group(1):
                    start = int(match.group(1))
                    end = int(match.group(2)) if match.group(2) else size - 1
                else:  # suffix range: the last N bytes
                    start = max(size - int(match.group(2)), 0)
                end = min(end, size - 1)
                if start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                status = HTTPStatus.PARTIAL_CONTENT
            kind = mimetypes.guess_type(session.clip_path.name)[0] or "video/mp4"
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if status is HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with session.clip_path.open("rb") as file:
                file.seek(start)
                remaining = end - start + 1
                try:
                    while remaining > 0:
                        chunk = file.read(min(_CHUNK, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the browser cancels range requests while seeking

        def _json(self, status: HTTPStatus, data: dict[str, Any]) -> None:
            self._send(status, json.dumps(data).encode("utf-8"), "application/json")

        def _send(self, status: HTTPStatus, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    return Handler


def serve(session: LabelSession, *, port: int = 8765) -> ThreadingHTTPServer:
    """A server for ``session`` on ``127.0.0.1:port`` (port 0 picks a free one); not started."""
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(session))
