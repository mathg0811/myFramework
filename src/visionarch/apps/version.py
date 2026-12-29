"""Installed package version (the package root holds no code, `AGENTS.md` §1)."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("visionarch")
except PackageNotFoundError:  # pragma: no cover - only when running from an uninstalled source tree
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
