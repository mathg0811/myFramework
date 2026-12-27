"""JSON-lines sink: one :class:`~visionarch.shared.core.io.ResultRecord` per line."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import TextIO

from visionarch.shared.core.errors import ConfigError, ContractViolation
from visionarch.shared.core.io import SINKS, ResultRecord


class JsonLinesSink:
    """Writes records as JSON lines (UTF-8, LF line endings on every platform).

    The file is created at construction, so an unwritable path fails at assembly (DP-2).
    Each record is versioned through the ``schema_version`` of its results (DP-9).

    Args:
        path: Output file; parent directories are created.
        append: Append to an existing file instead of replacing it.
    """

    def __init__(self, path: str, *, append: bool = False) -> None:
        file = Path(path)
        try:
            file.parent.mkdir(parents=True, exist_ok=True)
            self._file: TextIO | None = file.open(
                "a" if append else "w", encoding="utf-8", newline="\n"
            )
        except OSError as exc:
            raise ConfigError(f"cannot write results to {file}: {exc}") from exc
        self.path = file
        self.written = 0

    def write(self, record: ResultRecord) -> None:
        """Append one record."""
        if self._file is None:
            raise ConfigError(f"sink {self.path} is closed")
        self._file.write(json.dumps(record.to_dict(), separators=(",", ":")) + "\n")
        self.written += 1

    def flush(self) -> None:
        """Flush buffered lines to disk."""
        if self._file is not None:
            self._file.flush()

    def close(self) -> None:
        """Flush and close the file; closing twice is harmless."""
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None


def read_records(path: str | Path) -> Iterator[ResultRecord]:
    """Read back a file written by :class:`JsonLinesSink`, one record at a time.

    Raises:
        ConfigError: If the file cannot be read or a line is not a valid record (with its number).
    """
    file = Path(path)
    try:
        handle = file.open(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read results from {file}: {exc}") from exc
    with handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield ResultRecord.from_dict(json.loads(line))
            except (ValueError, ContractViolation) as exc:
                raise ConfigError(f"{file}:{number}: not a result record ({exc})") from None


SINKS.add("jsonl", JsonLinesSink)
