"""Per-call time budget for model inference (FM-RT-06, FM-TI-01; `docs/ARCHITECTURE.md` §3).

A Python thread cannot be cancelled, so a budget cannot stop a call: it stops *waiting* for it.
:class:`CallWorker` runs calls on one daemon thread and gives up on a call that misses its budget
with :class:`InferenceTimeout`, which the fallback policy then handles like any inference failure.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from concurrent.futures import Future, wait
from typing import Any, Final, TypeVar

from visionarch.core.errors import ConfigError, InferenceError, InferenceTimeout

_T = TypeVar("_T")
_Job = tuple["Future[Any]", Callable[[], Any]]
_STOP: Final = None


class CallWorker:
    """Runs calls one at a time on a daemon thread; waits for each at most ``timeout_s``.

    - Calls are **serialized**: the callee (a task model) is never entered concurrently.
    - A call that misses its budget raises :class:`InferenceTimeout` to the caller. If it had not
      started yet it is cancelled; if it is running it keeps running and its result is discarded.
      The next call therefore waits behind an abandoned one, within its own budget, and at most
      one call is ever queued behind a running one (no backlog).
    - The thread is a daemon, so a call that never returns cannot keep the process alive.

    Args:
        name: Thread name (diagnostics).
        timeout_s: Budget per call, measured from submission.

    Raises:
        ConfigError: If ``timeout_s`` is not positive.
    """

    def __init__(self, name: str, timeout_s: float) -> None:
        if not timeout_s > 0:
            raise ConfigError(f"call timeout must be > 0, got {timeout_s}")
        self._name = name
        self._timeout_s = float(timeout_s)
        self._jobs: queue.SimpleQueue[_Job | None] = queue.SimpleQueue()
        self._closed = False
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self._thread.start()

    @property
    def timeout_s(self) -> float:
        """Budget per call in seconds."""
        return self._timeout_s

    def call(self, fn: Callable[[], _T]) -> _T:
        """Run ``fn`` on the worker thread and return its result.

        Raises:
            InferenceTimeout: ``fn`` did not finish within the budget.
            InferenceError: The worker is closed.
            BaseException: Whatever ``fn`` raised, unchanged.
        """
        if self._closed:
            raise InferenceError(f"{self._name} is closed")
        future: Future[_T] = Future()
        self._jobs.put((future, fn))
        done, _ = wait([future], timeout=self._timeout_s)
        if future not in done:
            future.cancel()  # succeeds only if it never started
            raise InferenceTimeout(f"no answer within {self._timeout_s:g} s")
        return future.result()

    def close(self) -> None:
        """Stop the thread after the call it is running, if any (does not wait for it)."""
        if not self._closed:
            self._closed = True
            self._jobs.put(_STOP)

    def _loop(self) -> None:
        while True:
            job = self._jobs.get()
            if job is _STOP:
                return
            future, fn = job
            if not future.set_running_or_notify_cancel():
                continue  # its caller gave up before it started
            try:
                result = fn()
            except BaseException as exc:  # delivered to the caller, never lost
                future.set_exception(exc)
            else:
                future.set_result(result)
