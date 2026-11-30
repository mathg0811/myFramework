"""JSON-lines sink: one :class:`~visionarch.core.io.ResultRecord` per line."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TextIO

from visionarch.core.errors import ConfigError
from visionarch.core.io import SINKS, ResultRecord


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


SINKS.add("jsonl", JsonLinesSink)
