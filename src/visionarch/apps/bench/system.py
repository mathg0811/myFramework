"""Process and GPU resource probes used while a benchmark runs.

Everything here is best effort: a probe that is not available on this machine reports ``None`` (and
the report says so) instead of failing the benchmark.
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
import threading
from collections.abc import Sequence
from types import TracebackType
from typing import Any

GPU_FIELDS = ("memory.used", "power.draw", "utilization.gpu", "clocks.sm")
_POLL_MS = 200
_FIRST_SAMPLE_WAIT_S = 2.0


def peak_rss_bytes() -> int | None:
    """Peak resident memory of this process so far (lifetime high-water mark), if measurable."""
    if sys.platform == "win32":  # pragma: no cover - exercised on the Windows CI runner
        return _windows_peak_working_set()
    try:
        import resource
    except ImportError:  # pragma: no cover - every supported non-Windows platform has it
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)  # Linux reports KiB


def _windows_peak_working_set() -> int | None:  # pragma: no cover - Windows only
    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    windll: Any = getattr(ctypes, "windll", None)
    if windll is None:
        return None
    # Declare the handle type: by default ctypes passes ints as 32-bit, which turns the
    # pseudo-handle (-1) into an invalid 64-bit handle and the call fails (ERROR_INVALID_HANDLE).
    get_process = windll.kernel32.GetCurrentProcess
    get_process.restype = ctypes.c_void_p
    get_info = windll.psapi.GetProcessMemoryInfo
    get_info.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    if not get_info(get_process(), ctypes.byref(counters), counters.cb):
        return None
    return int(counters.PeakWorkingSetSize)


class GpuMonitor:
    """Samples GPU memory, power, utilization, and SM clock with ``nvidia-smi`` while active.

    One long-lived ``nvidia-smi --loop-ms`` process is used, so polling costs almost nothing. Memory
    is device-wide (other processes included): close other GPU applications (ENVIRONMENT §5).

    Args:
        device_index: GPU to sample.
        command: Override of the sampling command (tests); it must print CSV lines with the
            :data:`GPU_FIELDS` values, without header or units.
    """

    def __init__(self, device_index: int = 0, *, command: Sequence[str] | None = None) -> None:
        if command is None:
            executable = shutil.which("nvidia-smi")
            command = (
                [
                    executable,
                    f"--query-gpu={','.join(GPU_FIELDS)}",
                    "--format=csv,noheader,nounits",
                    f"--loop-ms={_POLL_MS}",
                    f"--id={device_index}",
                ]
                if executable
                else []
            )
        self._command = list(command)
        self._samples: list[tuple[float, ...]] = []
        self._process: subprocess.Popen[str] | None = None
        self._reader: threading.Thread | None = None
        self._sampled = threading.Event()

    @property
    def available(self) -> bool:
        """Whether a sampling command exists on this machine."""
        return bool(self._command)

    def __enter__(self) -> GpuMonitor:
        if self._command:
            try:
                self._process = subprocess.Popen(
                    self._command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
                )
            except OSError:
                self._process = None
            else:
                self._reader = threading.Thread(target=self._read, daemon=True)
                self._reader.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._process is not None:
            # A run shorter than the sampler's start-up would otherwise end with no sample at all.
            self._sampled.wait(_FIRST_SAMPLE_WAIT_S)
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:  # pragma: no cover - defensive
                self._process.kill()
        if self._reader is not None:
            self._reader.join(timeout=5)

    def _read(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        for line in self._process.stdout:
            try:
                values = tuple(float(part) for part in line.split(","))
            except ValueError:
                continue  # "[N/A]" fields, e.g. power on some laptop GPUs
            if len(values) == len(GPU_FIELDS):
                self._samples.append(values)
                self._sampled.set()

    def summary(self) -> dict[str, float | int] | None:
        """Sample statistics, or ``None`` if nothing was sampled."""
        if not self._samples:
            return None
        memory, power, utilization, clocks = zip(*self._samples, strict=True)
        return {
            "samples": len(self._samples),
            "memory_used_first_mib": memory[0],
            "memory_used_peak_mib": max(memory),
            "power_mean_w": sum(power) / len(power),
            "power_max_w": max(power),
            "utilization_mean_pct": sum(utilization) / len(utilization),
            "clock_sm_mean_mhz": sum(clocks) / len(clocks),
        }
