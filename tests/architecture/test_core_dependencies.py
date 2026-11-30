"""Enforce that ``visionarch.core`` imports only the standard library and numpy.

ER-2 in docs/ENGINEERING.md. An allowlist is stricter than a list of forbidden packages:
any new third-party import in ``core`` fails here, not only the ones we thought of.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

CORE_DIR = Path(__file__).resolve().parents[2] / "src" / "visionarch" / "core"
ALLOWED_THIRD_PARTY = frozenset({"numpy"})
ALLOWED_INTERNAL_PREFIX = "visionarch.core"


def _imported_modules(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.lineno, node.module))
    return found


def _is_allowed(module: str) -> bool:
    top = module.split(".")[0]
    if top in sys.stdlib_module_names or top in ALLOWED_THIRD_PARTY:
        return True
    return module == ALLOWED_INTERNAL_PREFIX or module.startswith(ALLOWED_INTERNAL_PREFIX + ".")


def _core_files() -> list[Path]:
    return sorted(CORE_DIR.rglob("*.py"))


def test_core_directory_exists() -> None:
    assert _core_files(), f"no Python files found under {CORE_DIR}"


@pytest.mark.parametrize("path", _core_files(), ids=lambda p: p.relative_to(CORE_DIR).as_posix())
def test_core_imports_only_stdlib_and_numpy(path: Path) -> None:
    violations = [
        f"{path.name}:{lineno} imports {module!r}"
        for lineno, module in _imported_modules(path)
        if not _is_allowed(module)
    ]
    assert not violations, "visionarch.core must depend only on stdlib + numpy:\n" + "\n".join(
        violations
    )


@pytest.mark.parametrize(
    ("module", "allowed"),
    [
        ("typing", True),
        ("numpy.typing", True),
        ("visionarch.core.types", True),
        ("onnxruntime", False),
        ("cv2", False),
        ("visionarch.runtime", False),
        ("visionarch.core_extra", False),
    ],
)
def test_allowlist_rule(module: str, allowed: bool) -> None:
    assert _is_allowed(module) is allowed
