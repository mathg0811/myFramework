"""Test doubles for building and testing pipelines without media files, models, or GPUs.

Production code never imports this package (import-linter contract in ``pyproject.toml``).
"""

from visionarch.testing.doubles import ListSource, MemorySink, ScriptedModel, image_observation

__all__ = ["ListSource", "MemorySink", "ScriptedModel", "image_observation"]
