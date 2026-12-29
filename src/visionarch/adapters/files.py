"""Files on this machine: model files, documents, results, label tasks."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol, TypeVar

from visionarch.shared.errors import (
    DependencyFailureError,
    DependencyUnavailableError,
    InvalidInputError,
)
from visionarch.shared.funcs.serialize import from_document, to_document, to_plain
from visionarch.shared.types import Event, FileRef, Label, ReviewItem, StepRecord

T = TypeVar("T")


def write_atomic(path: Path, content: bytes) -> None:
    """Write beside the target, then replace it: a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}")
    temporary.write_bytes(content)
    temporary.replace(path)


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
        with source.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        name = f"{digest[:16]}{source.suffix.lower()}"
        target = self._inside(name)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(f".{name}")
            shutil.copyfile(source, partial)
            partial.replace(target)
        return FileRef(name, digest, source.stat().st_size)

    def path(self, file: FileRef) -> Path:
        """Local path of a verified file."""
        remote = file.uri.startswith("https://")
        path = self._inside(f"{file.sha256[:16]}-{Path(file.uri).name}" if remote else file.uri)
        if remote and not path.exists():
            self._fetch(file.uri, path)
        if not path.is_file():
            raise InvalidInputError(f"{file.uri} is not in {self.root}")
        with path.open("rb") as content:
            digest = hashlib.file_digest(content, "sha256").hexdigest()
        if digest != file.sha256:
            raise DependencyFailureError(f"{file.uri}: the content does not match its hash")
        return path

    def load(self, file: FileRef) -> bytes:
        """Verified content."""
        return self.path(file).read_bytes()

    def _fetch(self, url: str, path: Path) -> None:
        try:
            with urllib.request.urlopen(url, timeout=self._timeout_s) as response:
                write_atomic(path, response.read())
        except (urllib.error.URLError, TimeoutError) as error:
            raise DependencyUnavailableError(f"cannot fetch {url}: {error}") from error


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
