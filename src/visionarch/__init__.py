"""visionarch: a model-agnostic, low-latency edge vision inference framework.

Architecture: ``docs/ARCHITECTURE.md``. Agent and contributor entry point: ``AGENTS.md``.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("visionarch")
except PackageNotFoundError:  # pragma: no cover - only when running from an uninstalled source tree
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
