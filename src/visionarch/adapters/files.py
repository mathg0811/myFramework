"""Files on this machine: model files, documents, results, label tasks."""

from __future__ import annotations

import hashlib
import http.client
import json
import shutil
import urllib.request
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol, TypeVar
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from visionarch.shared.errors import (
    DependencyFailureError,
    DependencyUnavailableError,
    InvalidInputError,
)
from visionarch.shared.funcs.serialize import from_document, to_document, to_plain
from visionarch.shared.types import Event, FileRef, Label, ReviewItem, StepRecord

T = TypeVar("T")


@contextmanager
def _replacing(path: Path) -> Iterator[Path]:
    """A temporary file of its own beside the target; it takes the place only on success."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{uuid4().hex}")
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_atomic(path: Path, content: bytes) -> None:
    """Write beside the target, then replace it: a crash never leaves half a file."""
    with _replacing(path) as temporary:
        temporary.write_bytes(content)


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_document(path: Path, value: object) -> None:
    """Store a shared type as a versioned JSON document."""
    write_atomic(path, to_document(value).encode())


def read_document(kind: type[T], path: Path) -> T:
    """Read what ``write_document`` wrote."""
    if not path.is_file():
        raise InvalidInputError(f"{path} does not exist")
    return from_document(kind, path.read_text(encoding="utf-8"))


class FileStore:
    """A folder of files, verified by SHA-256 on every read. Remote files are fetched once."""

    def __init__(self, root: str | Path, timeout_s: float = 60.0) -> None:
        self.root, self._timeout_s = Path(root).resolve(), timeout_s

    def _inside(self, name: str) -> Path:
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root):
            raise InvalidInputError(f"{name!r} leaves the store")
        return path

    def save(self, name: str, content: bytes) -> FileRef:
        """Store content under a name."""
        write_atomic(self._inside(name), content)
        return FileRef(name, hashlib.sha256(content).hexdigest(), len(content))

    def put(self, uri: str) -> FileRef:
        """Copy a file into the store, named by its content."""
        source = Path(uri)
        if not source.is_file():
            raise InvalidInputError(f"{uri} does not exist")
        digest = _sha256(source)
        name = f"{digest[:16]}{source.suffix.lower()}"
        target = self._inside(name)
        if not target.exists():
            with _replacing(target) as partial:
                shutil.copyfile(source, partial)
        return FileRef(name, digest, source.stat().st_size)

    def path(self, file: FileRef) -> Path:
        """Local path of a verified file."""
        if file.uri.startswith("https://"):
            name = Path(unquote(urlsplit(file.uri).path)).name
            path = self._inside(f"{file.sha256[:16]}-{name}")
            if not path.is_file() or _sha256(path) != file.sha256:
                self._fetch(file, path)
            return path
        path = self._inside(file.uri)
        if not path.is_file():
            raise InvalidInputError(f"{file.uri} is not in {self.root}")
        _require_hash(file, path)
        return path

    def load(self, file: FileRef) -> bytes:
        """Verified content."""
        return self.path(file).read_bytes()

    def _fetch(self, file: FileRef, path: Path) -> None:
        """Only verified content gets the final name, so a bad download can be repeated."""
        with _replacing(path) as partial:
            try:
                with (
                    urllib.request.urlopen(file.uri, timeout=self._timeout_s) as response,
                    partial.open("wb") as target,
                ):
                    shutil.copyfileobj(response, target)
            except (OSError, http.client.HTTPException) as error:
                raise DependencyUnavailableError(f"cannot fetch {file.uri}: {error}") from error
            _require_hash(file, partial)


def _require_hash(file: FileRef, path: Path) -> None:
    if _sha256(path) != file.sha256:
        raise DependencyFailureError(f"{file.uri}: the content does not match its hash")


class Sink(Protocol):
    """What ``Sinks`` needs from its parts."""

    def write(self, record: StepRecord) -> None:
        """Store one step."""
        ...

    def close(self, events: tuple[Event, ...]) -> None:
        """Store the last events and release resources."""
        ...


class JsonlSink:
    """One JSON object per step, without the input data; the last line holds the closing events."""

    def __init__(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._file = target.open("w", encoding="utf-8")

    def write(self, record: StepRecord) -> None:
        """Append one step."""
        self._line(record_to_plain(record))

    def close(self, events: tuple[Event, ...]) -> None:
        """Append the closing events."""
        if not self._file.closed:
            self._line({"schema_version": 1, "closing_events": to_plain(events)})
            self._file.close()

    def _line(self, content: object) -> None:
        self._file.write(json.dumps(content) + "\n")


def record_to_plain(record: StepRecord) -> dict[str, object]:
    """What is worth keeping of a step."""
    seen = record.step.observation
    return {
        "schema_version": 1,
        "source_id": seen.source_id,
        "seq": seen.seq,
        "t": to_plain(seen.t),
        "status": str(record.step.status),
        "prediction": to_plain(record.step.prediction),
        "verdicts": to_plain(record.step.verdicts),
        "decision": to_plain(record.decision),
        "action": to_plain(record.action),
        "seconds": dict(record.seconds),
    }


def steps_to_review(path: Path) -> tuple[ReviewItem, ...]:
    """Steps of a stored run that a rule flagged or rejected, or that have no fresh prediction."""
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if "closing_events" in row:
            continue
        rules = {v["rule"]: v["level"] for v in row["verdicts"] if v["level"] != "accept"}
        if row["status"] != "new":
            rules[f"status:{row['status']}"] = "reject"
        if rules:
            priority = 1.0 if "reject" in rules.values() else 0.5
            items.append(ReviewItem(row["source_id"], row["seq"], priority, tuple(sorted(rules))))
    return tuple(items)


class Sinks:
    """Several sinks as one; each is closed even if another one fails."""

    def __init__(self, sinks: tuple[Sink, ...]) -> None:
        self._sinks = sinks

    def write(self, record: StepRecord) -> None:
        """Pass on."""
        for sink in self._sinks:
            sink.write(record)

    def close(self, events: tuple[Event, ...]) -> None:
        """Close all; a failure is reported after the others are closed."""
        if self._sinks:
            try:
                self._sinks[0].close(events)
            finally:
                Sinks(self._sinks[1:]).close(events)


class JsonlTracker:
    """Training log: one JSON object per epoch."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    def log(self, step: int, values: Mapping[str, float]) -> None:
        """Append one row."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"step": step, **values}) + "\n")


class LabelFolder:
    """Labelling by files: a task folder holds ``request.json``; the answer is ``labels.json``."""

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)

    def push(self, items: tuple[ReviewItem, ...]) -> str:
        """Create a task; the same request gives the same ticket."""
        content = to_document(items)
        ticket = f"task-{hashlib.sha256(content.encode()).hexdigest()[:12]}"
        write_atomic(self._root / ticket / "request.json", content.encode())
        return ticket

    def pull(self, ticket: str) -> tuple[Label, ...] | None:
        """Finished labels, or None while the answer is missing."""
        folder = self._root / ticket
        if not folder.is_dir():
            raise InvalidInputError(f"unknown labelling task {ticket!r}")
        answer = folder / "labels.json"
        return read_document(tuple[Label, ...], answer) if answer.exists() else None
