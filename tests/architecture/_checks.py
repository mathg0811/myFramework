from __future__ import annotations

import ast
import re
from pathlib import Path

ALLOWED_LAYERS = frozenset({"apps", "modules", "adapters", "shared"})
SKIP_DIRS = frozenset(
    {
        ".venv",
        ".git",
        ".worktrees",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
    }
)
FORBIDDEN_IO_MODULES = frozenset(
    {
        "aiohttp",
        "boto3",
        "ftplib",
        "http",
        "httpx",
        "importlib",
        "psycopg",
        "psycopg2",
        "pymysql",
        "redis",
        "requests",
        "smtplib",
        "socket",
        "sqlite3",
        "ssl",
        "subprocess",
        "urllib",
    }
)
ALLOWED_PURE_SUBMODULES = frozenset({"urllib.parse", "urllib.error", "http.HTTPStatus"})
FORBIDDEN_PATH_IO_METHODS = frozenset(
    {"read_bytes", "read_text", "write_bytes", "write_text"}
)
FORBIDDEN_OS_ENV_ATTRS = frozenset({"environ", "getenv"})
FORBIDDEN_OS_ATTRS = frozenset({"environ", "getenv", "popen", "system"})
FORBIDDEN_NOQA_CODES = frozenset({"C901", "PLR0912", "PLR0913", "PLR0915", "S110"})
FORBIDDEN_SHADOW_CONFIGS = frozenset(
    {
        ".mypy.ini",
        ".pytest.ini",
        ".ruff.toml",
        "mypy.ini",
        "pytest.ini",
        "ruff.toml",
        "setup.cfg",
        "tox.ini",
    }
)
MAX_SRC_FILE_LINES = 500
_NOQA_RE = re.compile(r"#\s*(?:ruff:\s*)?noqa(?::\s*([A-Z0-9,\s]+))?", re.IGNORECASE)
_EXPLICIT_SPLIT_RE = re.compile(
    r"(?:^|_)(?:part|chunk|split|segment|slice|helper|utils?)_?\d+$",
    re.IGNORECASE,
)
_NUMERIC_SUFFIX_RE = re.compile(r"^(.+?)_(\d+)$")
_RESERVED_ROOT_DIRS = frozenset({"src", "tests", "docs", "contracts", "STATE"})


def find_package_root(repo_root: Path) -> Path | None:
    """Locate the single top-level package directory under src/ (e.g. src/app_harness/)."""
    src_root = repo_root / "src"
    if not src_root.exists():
        return None
    dirs = [
        d for d in sorted(src_root.iterdir())
        if d.is_dir() and d.name != "__pycache__" and not d.name.endswith(".egg-info")
    ]
    return dirs[0] if len(dirs) == 1 else None


def iter_layer_py_files(repo_root: Path, layer: str) -> list[Path]:
    pkg_root = find_package_root(repo_root)
    if pkg_root is None:
        return []
    target = pkg_root / layer
    if not target.exists():
        return []
    return sorted(p for p in target.rglob("*.py") if "__pycache__" not in p.parts)


def iter_all_src_py_files(repo_root: Path) -> list[Path]:
    src_root = repo_root / "src"
    if not src_root.exists():
        return []
    return sorted(p for p in src_root.rglob("*.py") if "__pycache__" not in p.parts)


def _strip_pkg_prefix(target: str, pkg_name: str) -> str:
    cleaned = target.removeprefix("src.")
    if cleaned == pkg_name:
        return ""
    prefix = f"{pkg_name}."
    return cleaned.removeprefix(prefix) if cleaned.startswith(prefix) else cleaned


def _resolve_import_from(
    node: ast.ImportFrom,
    pkg_parts: list[str],
) -> list[tuple[str, int]]:
    results: list[tuple[str, int]] = []
    if node.level > 0:
        up = node.level - 1
        base_parts = pkg_parts[:-up] if up > 0 else list(pkg_parts)
        prefix = ".".join(base_parts)
        base_mod = (
            f"{prefix}.{node.module}"
            if (prefix and node.module)
            else (prefix or node.module or "")
        )
    else:
        base_mod = (node.module or "").removeprefix("src.")

    for alias in node.names:
        if alias.name == "*":
            if base_mod:
                results.append((base_mod, node.lineno))
        elif base_mod:
            results.append((f"{base_mod}.{alias.name}", node.lineno))
        else:
            results.append((alias.name.removeprefix("src."), node.lineno))
    return results


def dir_has_py_files(directory: Path) -> bool:
    """Return True if a directory contains at least one non-pycache .py file."""
    return any(p for p in directory.rglob("*.py") if "__pycache__" not in p.parts)


def read_utf8_text(file_path: Path) -> str | None:
    """Read UTF-8 text or return None on decode error (reported by NO_UTF8_BOM gate)."""
    try:
        return file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None


def _is_forbidden_io_import(target: str) -> bool:
    if target in ALLOWED_PURE_SUBMODULES or any(
        target.startswith(f"{allowed}.") for allowed in ALLOWED_PURE_SUBMODULES
    ):
        return False
    parts = target.split(".")
    return bool(parts and parts[0] in FORBIDDEN_IO_MODULES)


def resolve_imports(file_path: Path, src_root: Path, pkg_name: str) -> list[tuple[str, int]]:
    """Return normalized (layer_or_external_module_path, lineno) pairs."""
    text = read_utf8_text(file_path)
    if text is None:
        return []
    tree = ast.parse(text, filename=str(file_path))
    pkg_parts = list(file_path.relative_to(src_root).parts[:-1])
    raw: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                raw.append((alias.name.removeprefix("src."), node.lineno))
        elif isinstance(node, ast.ImportFrom):
            raw.extend(_resolve_import_from(node, pkg_parts))
    return [(_strip_pkg_prefix(target, pkg_name), ln) for target, ln in raw]


def _check_modules_dir_packages(modules_root: Path, repo_root: Path) -> list[str]:
    if not modules_root.exists():
        return []
    violations: list[str] = []
    for entry in sorted(modules_root.iterdir()):
        if entry.name in {"__pycache__", "__init__.py"}:
            continue
        if entry.is_dir() and not dir_has_py_files(entry):
            continue
        rel = entry.relative_to(repo_root)
        if not entry.is_dir():
            violations.append(f"{rel}: loose file forbidden (use package directory)")
        elif entry.name.startswith("_"):
            violations.append(f"{rel}: underscore-prefixed module package is forbidden")
        elif not (entry / "__init__.py").exists():
            violations.append(f"{rel}: missing __init__.py")
    return violations


def _check_clean_container_init(init_file: Path, repo_root: Path) -> list[str]:
    if not init_file.exists():
        return []
    text = read_utf8_text(init_file)
    if text is None:
        return []
    tree = ast.parse(text, filename=str(init_file))
    violations: list[str] = []
    rel = init_file.relative_to(repo_root)
    for idx, stmt in enumerate(tree.body):
        is_doc = (
            idx == 0
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )
        is_future = isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__"
        if not (is_doc or is_future):
            violations.append(
                f"{rel}:{stmt.lineno}: container __init__.py may only contain "
                f"a docstring and __future__ imports"
            )
    return violations


def check_src_layout_allowlist(repo_root: Path) -> list[str]:
    src_root = repo_root / "src"
    if not src_root.exists():
        return ["missing src/ directory"]
    top_entries = [
        e for e in sorted(src_root.iterdir())
        if e.name != "__pycache__" and not e.name.endswith(".egg-info")
    ]
    pkg_dirs = [e for e in top_entries if e.is_dir()]
    violations = [
        f"src/{e.name}: loose top-level file under src/ is forbidden"
        for e in top_entries
        if not e.is_dir()
    ]
    if len(pkg_dirs) != 1:
        names = [d.name for d in pkg_dirs]
        violations.append(
            f"src/ must contain exactly 1 package directory (e.g. src/<project>/), found {names}"
        )
        return violations

    pkg_root = pkg_dirs[0]
    if not (pkg_root / "__init__.py").exists():
        violations.append(f"src/{pkg_root.name}/__init__.py: missing package __init__.py")
    else:
        violations.extend(_check_clean_container_init(pkg_root / "__init__.py", repo_root))

    for entry in sorted(pkg_root.iterdir()):
        if entry.name in {"__pycache__", "__init__.py"}:
            continue
        if entry.name == "py.typed" and entry.is_file():  # PEP 561 marker of the whole package
            continue
        if not entry.is_dir() or entry.name not in ALLOWED_LAYERS:
            allowed = sorted(ALLOWED_LAYERS)
            violations.append(
                f"src/{pkg_root.name}/{entry.name}: not in allowed layers {allowed}"
            )
        else:
            violations.extend(_check_clean_container_init(entry / "__init__.py", repo_root))

    violations.extend(_check_modules_dir_packages(pkg_root / "modules", repo_root))
    if not iter_all_src_py_files(repo_root):
        violations.append("src/ contains zero Python files (possible wrong working directory)")
    return violations


def _collect_root_local_modules(repo_root: Path) -> set[str]:
    local_names: set[str] = set()
    for entry in repo_root.iterdir():
        name = entry.name
        if name.startswith(".") or name in SKIP_DIRS or name in _RESERVED_ROOT_DIRS:
            continue
        if entry.is_dir():
            if any(entry.rglob("*.py")):
                local_names.add(name)
        elif entry.suffix == ".py":
            local_names.add(entry.stem)
    return local_names


def check_layer_boundaries(repo_root: Path) -> list[str]:
    pkg_root = find_package_root(repo_root)
    if pkg_root is None:
        return ["cannot determine single package under src/"]
    src_root = repo_root / "src"
    root_locals = _collect_root_local_modules(repo_root)
    rules: dict[str, tuple[str, ...]] = {
        "apps": (),
        "modules": ("apps", "adapters"),
        "adapters": ("apps", "modules"),
        "shared": ("apps", "modules", "adapters"),
    }
    violations: list[str] = []
    for layer, forbidden in rules.items():
        for file_path in iter_layer_py_files(repo_root, layer):
            rel = file_path.relative_to(repo_root)
            for target, lineno in resolve_imports(file_path, src_root, pkg_root.name):
                root_pkg = target.split(".")[0] if target else ""
                if root_pkg in forbidden:
                    violations.append(
                        f"{rel}:{lineno}: forbidden {layer}->{root_pkg} import '{target}'"
                    )
                elif root_pkg in root_locals:
                    violations.append(
                        f"{rel}:{lineno}: forbidden repo-root local import '{target}'"
                    )
    return violations


def check_no_private_module_imports(repo_root: Path) -> list[str]:
    pkg_root = find_package_root(repo_root)
    if pkg_root is None:
        return ["cannot determine single package under src/"]
    src_root = repo_root / "src"
    violations: list[str] = []
    for layer in ("apps", "modules", "adapters", "shared"):
        for file_path in iter_layer_py_files(repo_root, layer):
            current_mod: str | None = None
            if layer == "modules":
                rel_parts = file_path.relative_to(pkg_root / "modules").parts
                current_mod = rel_parts[0] if len(rel_parts) >= 2 else None
            for target, lineno in resolve_imports(file_path, src_root, pkg_root.name):
                tokens = target.split(".")
                if len(tokens) < 3 or tokens[0] != "modules":
                    continue
                if tokens[1] == current_mod:
                    continue
                if any(tok.startswith("_") for tok in tokens[2:]):
                    violations.append(
                        f"{file_path.relative_to(repo_root)}:{lineno}: "
                        f"forbidden private module import '{target}'"
                    )
    return violations


def _find_cycles(graph: dict[str, set[str]]) -> list[str]:
    visited: set[str] = set()
    stack: list[str] = []
    cycles: list[str] = []

    def dfs(node: str) -> None:
        visited.add(node)
        stack.append(node)
        for nxt in sorted(graph[node]):
            if nxt in stack:
                idx = stack.index(nxt)
                cycles.append(" -> ".join([*stack[idx:], nxt]))
            elif nxt not in visited:
                dfs(nxt)
        stack.pop()

    for node in sorted(graph):
        if node not in visited:
            dfs(node)
    return cycles


def check_no_module_cycles(repo_root: Path) -> list[str]:
    pkg_root = find_package_root(repo_root)
    if pkg_root is None:
        return []
    modules_root = pkg_root / "modules"
    if not modules_root.exists():
        return []
    src_root = repo_root / "src"
    graph: dict[str, set[str]] = {
        d.name: set()
        for d in sorted(modules_root.iterdir())
        if d.is_dir() and not d.name.startswith("_")
    }
    for file_path in iter_layer_py_files(repo_root, "modules"):
        parts = file_path.relative_to(modules_root).parts
        if len(parts) < 2 or parts[0] not in graph:
            continue
        current = parts[0]
        for target, _ in resolve_imports(file_path, src_root, pkg_root.name):
            tokens = target.split(".")
            if len(tokens) >= 2 and tokens[0] == "modules":
                peer = tokens[1]
                if peer in graph and peer != current:
                    graph[current].add(peer)
    return _find_cycles(graph)


def _collect_import_aliases(tree: ast.Module) -> tuple[set[str], set[str], set[str]]:
    os_aliases: set[str] = set()
    io_aliases: set[str] = set()
    path_ctor_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name
                if alias.name == "os":
                    os_aliases.add(local)
                elif alias.name == "io":
                    io_aliases.add(local)
        elif isinstance(node, ast.ImportFrom) and node.module == "pathlib":
            for alias in node.names:
                if alias.name == "Path":
                    path_ctor_names.add(alias.asname or alias.name)
    return os_aliases, io_aliases, path_ctor_names


def _collect_module_aliases(tree: ast.Module) -> tuple[set[str], set[str], set[str], set[str]]:
    os_aliases, io_aliases, path_ctor_names = _collect_import_aliases(tree)
    path_var_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            if _is_path_constructor_call(node.value, path_ctor_names):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        path_var_names.add(tgt.id)
    return os_aliases, io_aliases, path_ctor_names, path_var_names


def _is_path_constructor_call(call: ast.Call, path_ctor_names: set[str]) -> bool:
    if isinstance(call.func, ast.Name) and call.func.id in (path_ctor_names | {"Path"}):
        return True
    return isinstance(call.func, ast.Attribute) and call.func.attr == "Path"


def _inspect_env_and_io_node(
    node: ast.AST,
    rel: Path,
    aliases: tuple[set[str], set[str], set[str], set[str]],
) -> str | None:
    os_aliases, io_aliases, path_ctors, path_vars = aliases
    if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_OS_ATTRS:
        if isinstance(node.value, ast.Name) and node.value.id in os_aliases:
            return f"{rel}:{node.lineno}: direct os.{node.attr} access"
    if not isinstance(node, ast.Call):
        return None
    if isinstance(node.func, ast.Name) and node.func.id in {"open", "__import__", "print"}:
        return f"{rel}:{node.lineno}: direct {node.func.id}() call forbidden"
    if not isinstance(node.func, ast.Attribute):
        return None
    if node.func.attr in FORBIDDEN_PATH_IO_METHODS:
        return f"{rel}:{node.lineno}: direct .{node.func.attr}() file I/O forbidden"
    if node.func.attr == "open":
        recv = node.func.value
        is_io = isinstance(recv, ast.Name) and recv.id in io_aliases
        is_path_var = isinstance(recv, ast.Name) and recv.id in path_vars
        is_path_call = isinstance(recv, ast.Call) and _is_path_constructor_call(recv, path_ctors)
        if is_io or is_path_var or is_path_call:
            return f"{rel}:{node.lineno}: direct file .open() I/O forbidden"
    return None


def _check_adapter_no_env_reads(
    repo_root: Path,
    src_root: Path,
    pkg_name: str,
) -> list[str]:
    violations: list[str] = []
    for file_path in iter_layer_py_files(repo_root, "adapters"):
        rel = file_path.relative_to(repo_root)
        for target, lineno in resolve_imports(file_path, src_root, pkg_name):
            if target in {f"os.{attr}" for attr in FORBIDDEN_OS_ENV_ATTRS}:
                violations.append(f"{rel}:{lineno}: direct env import '{target}' forbidden")
        text = read_utf8_text(file_path)
        if text is None:
            continue
        tree = ast.parse(text, filename=str(file_path))
        os_aliases, _, _, _ = _collect_module_aliases(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_OS_ENV_ATTRS:
                if isinstance(node.value, ast.Name) and node.value.id in os_aliases:
                    violations.append(
                        f"{rel}:{node.lineno}: direct os.{node.attr} access forbidden in adapters"
                    )
    return violations


def _check_app_flow_no_external_io(
    repo_root: Path,
    src_root: Path,
    pkg_name: str,
) -> list[str]:
    violations: list[str] = []
    for file_path in iter_layer_py_files(repo_root, "apps"):
        if file_path.name != "flow.py":
            continue
        rel = file_path.relative_to(repo_root)
        for target, lineno in resolve_imports(file_path, src_root, pkg_name):
            if _is_forbidden_io_import(target):
                violations.append(f"{rel}:{lineno}: forbidden I/O import '{target}' in flow.py")
            if target in {"os.system", "os.popen", "io.open"}:
                violations.append(f"{rel}:{lineno}: forbidden I/O import '{target}' in flow.py")
        text = read_utf8_text(file_path)
        if text is None:
            continue
        tree = ast.parse(text, filename=str(file_path))
        aliases = _collect_module_aliases(tree)
        for node in ast.walk(tree):
            issue = _inspect_env_and_io_node(node, rel, aliases)
            if issue and not any(tok in issue for tok in ("print()", "os.environ", "os.getenv")):
                violations.append(issue)
    return violations


def _check_pure_layer_file_env_io(
    file_path: Path,
    repo_root: Path,
    src_root: Path,
    pkg_name: str,
) -> list[str]:
    violations: list[str] = []
    rel = file_path.relative_to(repo_root)
    for target, lineno in resolve_imports(file_path, src_root, pkg_name):
        if _is_forbidden_io_import(target):
            violations.append(f"{rel}:{lineno}: forbidden I/O/dynamic import '{target}'")
        if target in {f"os.{attr}" for attr in FORBIDDEN_OS_ATTRS}:
            violations.append(f"{rel}:{lineno}: forbidden os import '{target}'")
        if target == "io.open":
            violations.append(f"{rel}:{lineno}: forbidden io.open import")
    text = read_utf8_text(file_path)
    if text is None:
        return violations
    tree = ast.parse(text, filename=str(file_path))
    aliases = _collect_module_aliases(tree)
    for node in ast.walk(tree):
        issue = _inspect_env_and_io_node(node, rel, aliases)
        if issue:
            violations.append(issue)
    return violations


def check_no_direct_env_or_io_in_pure_layers(repo_root: Path) -> list[str]:
    pkg_root = find_package_root(repo_root)
    if pkg_root is None:
        return []
    src_root = repo_root / "src"
    violations: list[str] = []
    for layer in ("modules", "shared"):
        for file_path in iter_layer_py_files(repo_root, layer):
            violations.extend(
                _check_pure_layer_file_env_io(file_path, repo_root, src_root, pkg_root.name)
            )
    violations.extend(_check_adapter_no_env_reads(repo_root, src_root, pkg_root.name))
    violations.extend(_check_app_flow_no_external_io(repo_root, src_root, pkg_root.name))
    return violations


def _is_broad_exception_type(exc_type: ast.expr | None) -> bool:
    if exc_type is None:
        return True
    if isinstance(exc_type, ast.Name):
        return exc_type.id in {"Exception", "BaseException"}
    if isinstance(exc_type, ast.Tuple):
        return any(_is_broad_exception_type(elt) for elt in exc_type.elts)
    return False


def _handler_raises(handler: ast.ExceptHandler) -> bool:
    return any(isinstance(node, ast.Raise) for node in ast.walk(handler))


def _check_noqa_lines(file_path: Path, rel: Path) -> list[str]:
    text = read_utf8_text(file_path)
    if text is None:
        return []
    violations: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        match = _NOQA_RE.search(line)
        if not match:
            continue
        is_file_level = "ruff:" in match.group(0).lower()
        raw_codes = match.group(1)
        if is_file_level or raw_codes is None:
            violations.append(f"{rel}:{lineno}: file-level or blanket noqa is forbidden")
            continue
        codes = {c.strip().upper() for c in raw_codes.split(",") if c.strip()}
        blocked = sorted(codes & FORBIDDEN_NOQA_CODES)
        if blocked:
            violations.append(f"{rel}:{lineno}: forbidden '# noqa' for {blocked}")
    return violations


def check_no_silent_except_or_noqa_bypass(repo_root: Path) -> list[str]:
    violations: list[str] = []
    for file_path in iter_all_src_py_files(repo_root):
        rel = file_path.relative_to(repo_root)
        violations.extend(_check_noqa_lines(file_path, rel))
        text = read_utf8_text(file_path)
        if text is None:
            continue
        tree = ast.parse(text, filename=str(file_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                if _is_broad_exception_type(node.type) and not _handler_raises(node):
                    violations.append(
                        f"{rel}:{node.lineno}: broad except without re-raise (silent fallback)"
                    )
            elif isinstance(node, ast.Call):
                is_suppress = (
                    isinstance(node.func, ast.Name) and node.func.id == "suppress"
                ) or (
                    isinstance(node.func, ast.Attribute) and node.func.attr == "suppress"
                )
                if is_suppress:
                    violations.append(f"{rel}:{node.lineno}: contextlib.suppress is forbidden")
    return violations


def _find_consecutive_numbered_splits(files: list[Path], repo_root: Path) -> list[str]:
    groups: dict[tuple[Path, str], list[tuple[int, Path]]] = {}
    for file_path in files:
        if file_path.stem == "__init__":
            continue
        match = _NUMERIC_SUFFIX_RE.match(file_path.stem)
        if match:
            prefix, num_str = match.group(1), match.group(2)
            groups.setdefault((file_path.parent, prefix), []).append((int(num_str), file_path))

    violations: list[str] = []
    for (_, prefix), items in sorted(groups.items()):
        if len(items) < 2:
            continue
        ordered = sorted(items, key=lambda pair: pair[0])
        nums = [n for n, _ in ordered]
        if any(b - a == 1 for a, b in zip(nums, nums[1:], strict=False)):
            names = [p.relative_to(repo_root).as_posix() for _, p in ordered]
            violations.append(
                f"consecutive numbered split files for '{prefix}': {names}"
            )
    return violations


def check_source_line_budget_and_split_names(repo_root: Path) -> list[str]:
    files = iter_all_src_py_files(repo_root)
    if not files:
        return ["src/ contains zero Python files"]
    violations: list[str] = []
    for file_path in files:
        rel = file_path.relative_to(repo_root)
        text = read_utf8_text(file_path)
        if text is not None:
            line_count = len(text.splitlines())
            if line_count > MAX_SRC_FILE_LINES:
                violations.append(f"{rel}: {line_count} lines (limit: {MAX_SRC_FILE_LINES})")
        if file_path.stem != "__init__" and _EXPLICIT_SPLIT_RE.search(file_path.stem):
            violations.append(
                f"{rel}: numbered split filename '{file_path.name}' is forbidden"
            )
    violations.extend(_find_consecutive_numbered_splits(files, repo_root))
    return violations


def _normalized_func_body(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    body = list(node.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    return ast.dump(ast.Module(body=body, type_ignores=[]), include_attributes=False)


def _top_level_public_funcs(file_path: Path) -> list[tuple[str, int, str]]:
    text = read_utf8_text(file_path)
    if text is None:
        return []
    tree = ast.parse(text, filename=str(file_path))
    return [
        (node.name, node.lineno, _normalized_func_body(node))
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and not node.name.startswith("_")
    ]


def _collect_shared_func_names(repo_root: Path, pkg_root: Path) -> dict[str, Path]:
    shared_funcs: dict[str, Path] = {}
    shared_dir = pkg_root / "shared" / "funcs"
    if not shared_dir.exists():
        return shared_funcs
    for py_file in sorted(shared_dir.rglob("*.py")):
        if py_file.name == "__init__.py" or "__pycache__" in py_file.parts:
            continue
        for fn_name, _, _ in _top_level_public_funcs(py_file):
            shared_funcs[fn_name] = py_file.relative_to(repo_root)
    return shared_funcs


def check_no_duplicate_helper_functions(repo_root: Path) -> list[str]:
    pkg_root = find_package_root(repo_root)
    if pkg_root is None:
        return []
    shared_funcs = _collect_shared_func_names(repo_root, pkg_root)
    seen_in_modules: dict[tuple[str, str], tuple[str, Path]] = {}
    violations: list[str] = []
    modules_dir = pkg_root / "modules"
    if not modules_dir.exists():
        return violations
    for py_file in sorted(modules_dir.rglob("*.py")):
        if "_funcs" not in py_file.parts or py_file.name == "__init__.py":
            continue
        mod_name = py_file.relative_to(modules_dir).parts[0]
        rel = py_file.relative_to(repo_root)
        for fn_name, lineno, norm_body in _top_level_public_funcs(py_file):
            if fn_name in shared_funcs:
                violations.append(
                    f"{rel}:{lineno}: duplicates shared function '{fn_name}' "
                    f"(already in {shared_funcs[fn_name]})"
                )
            elif (fn_name, norm_body) in seen_in_modules:
                prev_mod, prev_rel = seen_in_modules[(fn_name, norm_body)]
                if prev_mod != mod_name:
                    violations.append(
                        f"{rel}:{lineno}: identical helper '{fn_name}' duplicated across "
                        f"'{prev_mod}' ({prev_rel}) and '{mod_name}' -> promote to shared/funcs/"
                    )
            else:
                seen_in_modules[(fn_name, norm_body)] = (mod_name, rel)
    return violations


def check_no_shadow_tool_configs(repo_root: Path) -> list[str]:
    violations: list[str] = []
    for path in sorted(repo_root.rglob("*")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.is_file() and path.name in FORBIDDEN_SHADOW_CONFIGS:
            rel = path.relative_to(repo_root)
            violations.append(
                f"{rel}: shadow tool config forbidden (centralize all config in pyproject.toml)"
            )
    return violations


def check_no_utf8_bom(repo_root: Path) -> list[str]:
    bom = b"\xef\xbb\xbf"
    violations: list[str] = []
    for suffix in ("*.py", "*.md", "*.toml", "*.yml", "*.yaml"):
        for path in sorted(repo_root.rglob(suffix)):
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            raw_bytes = path.read_bytes()
            rel = path.relative_to(repo_root)
            if raw_bytes.startswith(bom):
                violations.append(f"{rel}: contains UTF-8 BOM")
                continue
            try:
                raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                violations.append(f"{rel}: unreadable as UTF-8 ({exc.reason})")
    return violations
