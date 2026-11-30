"""Enforce that ``visionarch.core`` and ``visionarch.ops`` import only stdlib and numpy.

ER-2 in docs/ENGINEERING.md. An allowlist is stricter than a list of forbidden packages:
any new third-party import fails here, not only the ones we thought of.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "visionarch"
ALLOWED_THIRD_PARTY = frozenset({"numpy"})
# package → internal packages it may import (besides the standard library and numpy)
PACKAGES: dict[str, tuple[str, ...]] = {
    "core": ("visionarch.core",),
    "ops": ("visionarch.core", "visionarch.ops"),
}


def _imported_modules(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.lineno, node.module))
    return found


def _is_allowed(module: str, internal: tuple[str, ...]) -> bool:
    top = module.split(".")[0]
    if top in sys.stdlib_module_names or top in ALLOWED_THIRD_PARTY:
        return True
    return any(module == prefix or module.startswith(prefix + ".") for prefix in internal)


FILES = [
    pytest.param(package, path, id=f"{package}/{path.relative_to(SRC / package).as_posix()}")
    for package in PACKAGES
    for path in sorted((SRC / package).rglob("*.py"))
]


@pytest.mark.parametrize("package", sorted(PACKAGES))
def test_package_has_files(package: str) -> None:
    assert list((SRC / package).rglob("*.py")), f"no Python files under {SRC / package}"


@pytest.mark.parametrize(("package", "path"), FILES)
def test_imports_only_stdlib_numpy_and_allowed_internals(package: str, path: Path) -> None:
    internal = PACKAGES[package]
    violations = [
        f"{path.name}:{lineno} imports {module!r}"
        for lineno, module in _imported_modules(path)
        if not _is_allowed(module, internal)
    ]
    assert not violations, (
        f"visionarch.{package} may import stdlib, numpy, {internal}:\n" + "\n".join(violations)
    )


@pytest.mark.parametrize(
    ("module", "internal", "allowed"),
    [
        ("typing", PACKAGES["core"], True),
        ("numpy.typing", PACKAGES["core"], True),
        ("visionarch.core.types", PACKAGES["core"], True),
        ("onnxruntime", PACKAGES["core"], False),
        ("cv2", PACKAGES["ops"], False),
        ("visionarch.runtime", PACKAGES["core"], False),
        ("visionarch.ops.boxes", PACKAGES["core"], False),
        ("visionarch.ops.boxes", PACKAGES["ops"], True),
        ("visionarch.core_extra", PACKAGES["core"], False),
    ],
)
def test_allowlist_rule(module: str, internal: tuple[str, ...], allowed: bool) -> None:
    assert _is_allowed(module, internal) is allowed
