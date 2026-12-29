"""Capture the environment a benchmark ran in, so results are never compared blindly.

ENVIRONMENT §5 (benchmark hygiene) requires the power state, clocks, driver, and runtime versions
with every result. Every probe is best effort and reports ``None`` when unavailable.
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

_PACKAGES = (
    "visionarch",
    "numpy",
    "onnxruntime",
    "onnxruntime-gpu",
    "opencv-python",
    "opencv-python-headless",
)
_GPU_QUERY = (
    "name",
    "driver_version",
    "memory.total",
    "power.limit",
    "pstate",
    "clocks.sm",
    "clocks.max.sm",
    "clocks.mem",
    "temperature.gpu",
)


def capture_environment(*, repository: Path | None = None) -> dict[str, Any]:
    """Machine, software, GPU, power, and source-revision facts for a benchmark report."""
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cpu": cpu_name(),
        "cpu_count": os.cpu_count(),
        "packages": package_versions(),
        "onnxruntime": _onnxruntime(),
        "gpus": nvidia_gpus(),
        "power_source": power_source(),
        "git": git_revision(repository or Path.cwd()),
    }


def package_versions() -> dict[str, str]:
    """Installed versions of the packages that change benchmark results."""
    versions: dict[str, str] = {}
    for name in _PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def cpu_name() -> str:
    """Human-readable CPU model."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def nvidia_gpus(run: Any = subprocess.run) -> list[dict[str, str]] | None:
    """One entry per NVIDIA GPU from ``nvidia-smi``, or ``None`` if it is not installed."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return None
    try:
        done = run(
            [executable, f"--query-gpu={','.join(_GPU_QUERY)}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    return parse_gpu_query(done.stdout)


def parse_gpu_query(text: str) -> list[dict[str, str]]:
    """Parse ``nvidia-smi --query-gpu`` CSV output (no header) into one mapping per GPU."""
    gpus = []
    for line in text.strip().splitlines():
        values = [part.strip() for part in line.split(",")]
        if len(values) == len(_GPU_QUERY):
            gpus.append(dict(zip(_GPU_QUERY, values, strict=True)))
    return gpus


def power_source(supplies: Path = Path("/sys/class/power_supply")) -> str:
    """``"ac"``, ``"battery"``, or ``"unknown"`` (laptops throttle hard on battery).

    ``supplies`` is the Linux power-supply directory (overridable for tests).
    """
    if sys.platform == "win32":  # pragma: no cover - exercised on the Windows CI runner
        return _windows_power_source()
    if not supplies.is_dir():
        return "unknown"
    mains = [
        entry
        for entry in supplies.iterdir()
        if (entry / "type").is_file()
        and (entry / "type").read_text(encoding="utf-8").strip() == "Mains"
    ]
    if not mains:
        return "unknown"
    online = any(
        (entry / "online").is_file()
        and (entry / "online").read_text(encoding="utf-8").strip() == "1"
        for entry in mains
    )
    return "ac" if online else "battery"


def _windows_power_source() -> str:  # pragma: no cover - Windows only
    class Status(ctypes.Structure):
        _fields_ = [
            ("ACLineStatus", ctypes.c_ubyte),
            ("BatteryFlag", ctypes.c_ubyte),
            ("BatteryLifePercent", ctypes.c_ubyte),
            ("SystemStatusFlag", ctypes.c_ubyte),
            ("BatteryLifeTime", ctypes.c_ulong),
            ("BatteryFullLifeTime", ctypes.c_ulong),
        ]

    windll: Any = getattr(ctypes, "windll", None)
    status = Status()
    if windll is None or not windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return "unknown"
    return {0: "battery", 1: "ac"}.get(status.ACLineStatus, "unknown")


def git_revision(directory: Path, run: Any = subprocess.run) -> dict[str, Any] | None:
    """Commit and dirty state of the working tree, or ``None`` outside a git checkout."""
    executable = shutil.which("git")
    if executable is None:
        return None
    try:
        commit = run(
            [executable, "rev-parse", "HEAD"],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        status = run(
            [executable, "status", "--porcelain", "--untracked-files=no"],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if commit.returncode != 0:
        return None
    return {"commit": commit.stdout.strip(), "dirty": bool(status.stdout.strip())}


def _onnxruntime() -> dict[str, object] | None:
    try:
        from visionarch.adapters.runtime.onnxruntime_backend import runtime_info
    except ImportError:
        return None
    return runtime_info()
