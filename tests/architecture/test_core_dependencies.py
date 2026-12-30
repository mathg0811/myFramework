"""Enforce that everything in ``visionarch.shared`` imports only stdlib and numpy.

ER-2 in docs/ENGINEERING.md. An allowlist is stricter than a list of forbidden packages:
any new third-party import fails here, not only the ones we thought of.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "visionarch" / "shared"
ALLOWED_THIRD_PARTY = frozenset({"numpy"})
# package → internal packages it may import (besides the standard library and numpy)
PACKAGES: dict[str, tuple[str, ...]] = {
    "core": ("visionarch.shared.core",),
    "ops": ("visionarch.shared.core", "visionarch.shared.ops"),
    "errors": (),
    "types": ("visionarch.shared.errors",),
    "funcs": (
        "visionarch.shared.errors",
        "visionarch.shared.types",
        "visionarch.shared.funcs",
        "visionarch.shared.ops",
    ),
}


def _files(package: str) -> list[Path]:
    """All files of a package, or the one file of a module."""
    folder = SRC / package
    return sorted(folder.rglob("*.py")) if folder.is_dir() else [folder.with_suffix(".py")]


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
    pytest.param(package, path, id=path.relative_to(SRC).as_posix())
    for package in PACKAGES
    for path in _files(package)
]


@pytest.mark.parametrize("package", sorted(PACKAGES))
def test_package_has_files(package: str) -> None:
    assert all(path.is_file() for path in _files(package))
    assert _files(package), f"no Python files under {SRC / package}"


def test_every_file_of_shared_is_checked() -> None:
    checked = {path for package in PACKAGES for path in _files(package)}
    unchecked = set(SRC.rglob("*.py")) - checked - {SRC / "__init__.py"}
    assert not unchecked, f"add to PACKAGES: {sorted(p.name for p in unchecked)}"


@pytest.mark.parametrize(("package", "path"), FILES)
def test_imports_only_stdlib_numpy_and_allowed_internals(package: str, path: Path) -> None:
    internal = PACKAGES[package]
    violations = [
        f"{path.name}:{lineno} imports {module!r}"
        for lineno, module in _imported_modules(path)
        if not _is_allowed(module, internal)
    ]
    assert not violations, (
        f"visionarch.shared.{package} may import stdlib, numpy, {internal}:\n"
        + "\n".join(violations)
    )


@pytest.mark.parametrize(
    ("module", "internal", "allowed"),
    [
        ("typing", PACKAGES["core"], True),
        ("numpy.typing", PACKAGES["core"], True),
        ("visionarch.shared.core.types", PACKAGES["core"], True),
        ("onnxruntime", PACKAGES["core"], False),
        ("cv2", PACKAGES["ops"], False),
        ("visionarch.adapters.runtime", PACKAGES["core"], False),
        ("visionarch.shared.ops.boxes", PACKAGES["core"], False),
        ("visionarch.shared.ops.boxes", PACKAGES["ops"], True),
        ("visionarch.shared.core_extra", PACKAGES["core"], False),
        ("torch", PACKAGES["types"], False),
        ("visionarch.shared.types", PACKAGES["errors"], False),
        ("visionarch.modules.data", PACKAGES["funcs"], False),
    ],
)
def test_allowlist_rule(module: str, internal: tuple[str, ...], allowed: bool) -> None:
    assert _is_allowed(module, internal) is allowed
