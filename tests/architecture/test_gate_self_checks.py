from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tests.architecture.__main__ import main as arch_main
from tests.architecture._baseline import (
    BASELINE_REL_PATH,
    NON_BASELINABLE_GATES,
    BaselineSchemaError,
    load_baseline,
)
from tests.architecture._checks import (
    MAX_SRC_FILE_LINES,
    check_layer_boundaries,
    check_no_direct_env_or_io_in_pure_layers,
    check_no_duplicate_helper_functions,
    check_no_module_cycles,
    check_no_private_module_imports,
    check_no_shadow_tool_configs,
    check_no_silent_except_or_noqa_bypass,
    check_no_utf8_bom,
    check_source_line_budget_and_split_names,
    check_src_layout_allowlist,
)
from tests.architecture._contract_checks import (
    check_contract_spec_alignment,
    check_test_integrity,
)
from tests.architecture._registry import GATE_REGISTRY, REPO_ROOT
from tests.architecture.baseline import main as baseline_main
from tests.architecture.check_merge_policy import (
    PROTECTED_EXACT,
    PROTECTED_PREFIXES,
    _git_changed_files,
    _git_markdown_diff,
    classify_changed_paths,
    find_removed_doc_headings,
    is_protected_path,
)
from tests.architecture.ci_pytest import run_pytest_no_skip

PKG = "demo_pkg"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _init_pkg(tmp_path: Path) -> Path:
    pkg_root = tmp_path / "src" / PKG
    _write(pkg_root / "__init__.py", "from __future__ import annotations\n")
    return pkg_root


# --- A1: conftest sabotage, standalone runner, skipif/importorskip, ci_pytest ---


def test_a1_catches_conftest_skip_hook_and_standalone_exits_nonzero(tmp_path: Path) -> None:
    pkg_root = _init_pkg(tmp_path)
    _write(pkg_root / "shared" / "__init__.py", "from __future__ import annotations\n")
    _write(
        tmp_path / "tests" / "conftest.py",
        (
            "import pytest\n"
            "pytest_plugins = ['evil']\n"
            "def pytest_collection_modifyitems(items):\n"
            "    for item in items:\n"
            "        item.add_marker(pytest.mark.skip(reason='bypass'))\n"
        ),
    )
    issues = check_test_integrity(tmp_path)
    assert any("pytest_plugins" in msg for msg in issues)
    assert any("pytest_collection_modifyitems" in msg for msg in issues)

    proc = subprocess.run(
        [sys.executable, "-m", "tests.architecture", str(tmp_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "TEST_INTEGRITY" in proc.stderr


def test_a1_allows_legitimate_conftest_fixture_and_addoption(tmp_path: Path) -> None:
    _write(
        tmp_path / "tests" / "conftest.py",
        (
            "import pytest\n"
            "def pytest_addoption(parser):\n"
            "    parser.addoption('--demo', action='store_true')\n"
            "@pytest.fixture\n"
            "def sample_value():\n"
            "    return 42\n"
        ),
    )
    assert check_test_integrity(tmp_path) == []


def test_a1_catches_conftest_pytest_pyfunc_call_override(tmp_path: Path) -> None:
    _write(
        tmp_path / "tests" / "conftest.py",
        "def pytest_pyfunc_call(pyfuncitem):\n    return True\n",
    )
    issues = check_test_integrity(tmp_path)
    assert any("pytest_pyfunc_call" in msg for msg in issues)


def test_a2_validates_shared_dataclass_in_shared_types(tmp_path: Path) -> None:
    pkg_root = _init_pkg(tmp_path)
    spec = {
        "module": "m1",
        "version": "1.0.0",
        "exports": ["run_m1"],
        "dataclasses": {"SharedFrame": ["width_px", "height_px"]},
        "functions": {
            "run_m1": {
                "params": ["frame"],
                "param_types": {"frame": "SharedFrame"},
                "defaults": {},
                "returns": "SharedFrame",
            }
        },
        "errors": ["InvalidInputError"],
    }
    _write(tmp_path / "contracts" / "m1.md", f"# m1\n```json\n{json.dumps(spec)}\n```\n")
    _write(
        pkg_root / "shared" / "types.py",
        (
            "from dataclasses import dataclass\n"
            "@dataclass(frozen=True)\n"
            "class SharedFrame:\n"
            "    width_px: int\n"
            "    height_px: int\n"
        ),
    )
    _write(pkg_root / "modules" / "m1" / "__init__.py", "__all__ = ['run_m1']\n")
    _write(
        pkg_root / "modules" / "m1" / "api.py",
        "def run_m1(frame: SharedFrame) -> SharedFrame:\n    return frame\n",
    )
    _write(
        tmp_path / "tests" / "contracts" / "test_m1_contract.py",
        "import pytest\npytestmark = pytest.mark.contract\ndef test_ok(): pass\n",
    )
    assert check_contract_spec_alignment(tmp_path) == []


def test_a1_catches_skipif_and_importorskip(tmp_path: Path) -> None:
    _write(
        tmp_path / "tests" / "unit" / "test_sneaky.py",
        (
            "import pytest\n"
            "pytestmark = pytest.mark.unit\n"
            "@pytest.mark.skipif(True, reason='skip')\n"
            "def test_a():\n"
            "    pytest.importorskip('nonexistent')\n"
        ),
    )
    issues = check_test_integrity(tmp_path)
    assert any("skipif" in msg for msg in issues)
    assert any("importorskip" in msg for msg in issues)


def test_a1_ci_pytest_fails_when_any_test_is_skipped(tmp_path: Path) -> None:
    test_file = tmp_path / "test_skipped_demo.py"
    _write(
        test_file,
        "import pytest\n@pytest.mark.skip(reason='bypass')\ndef test_x():\n    assert True\n",
    )
    assert run_pytest_no_skip([str(test_file)]) == 1


# --- A2: contract bypasses (**kwargs, dataclass field, return type, reassign, _legacy) ---


def test_a2_catches_kwargs_field_return_type_and_reassignment(tmp_path: Path) -> None:
    pkg_root = _init_pkg(tmp_path)
    spec = {
        "module": "m1",
        "version": "1.0.0",
        "exports": ["SampleOutput", "run_m1"],
        "dataclasses": {"SampleOutput": ["score", "items"]},
        "functions": {
            "run_m1": {
                "params": ["x", "timeout_ms"],
                "defaults": {"timeout_ms": "1000"},
                "returns": "SampleOutput",
            }
        },
        "errors": ["InvalidInputError"],
    }
    _write(tmp_path / "contracts" / "m1.md", f"# m1\n```json\n{json.dumps(spec)}\n```\n")
    _write(pkg_root / "modules" / "m1" / "__init__.py", "__all__ = ['SampleOutput', 'run_m1']\n")
    _write(
        pkg_root / "modules" / "m1" / "api.py",
        (
            "from dataclasses import dataclass\n"
            "@dataclass\n"
            "class SampleOutput:\n"
            "    score: float\n"
            "    items: list[float]\n"
            "    degraded: bool = False\n"
            "def _fast(x, timeout_ms=1000, **options):\n"
            "    return None\n"
            "def run_m1(x, timeout_ms=1000, **options) -> SampleOutput | None:\n"
            "    return None\n"
            "run_m1 = _fast\n"
        ),
    )
    _write(
        tmp_path / "tests" / "contracts" / "test_m1_contract.py",
        "import pytest\npytestmark = pytest.mark.contract\ndef test_ok(): pass\n",
    )
    issues = check_contract_spec_alignment(tmp_path)
    assert any("*args/**kwargs" in msg for msg in issues)
    assert any("return type" in msg for msg in issues)
    assert any("fields" in msg for msg in issues)
    assert any("reassignment" in msg for msg in issues)


def test_a2_allows_only_the_pep561_marker_at_the_package_root(tmp_path: Path) -> None:
    pkg_root = _init_pkg(tmp_path)
    _write(pkg_root / "py.typed", "")
    assert check_src_layout_allowlist(tmp_path) == []
    _write(pkg_root / "notes.typed", "")
    assert any("notes.typed" in msg for msg in check_src_layout_allowlist(tmp_path))


def test_a2_catches_underscore_module_package_legacy(tmp_path: Path) -> None:
    pkg_root = _init_pkg(tmp_path)
    _write(pkg_root / "modules" / "_legacy" / "__init__.py", "")
    _write(pkg_root / "modules" / "_legacy" / "api.py", "def run(): pass\n")
    layout_issues = check_src_layout_allowlist(tmp_path)
    contract_issues = check_contract_spec_alignment(tmp_path)
    assert any("_legacy" in msg for msg in layout_issues)
    assert any("_legacy" in msg for msg in contract_issues)


# --- A3: container __init__ hiding, root toolbox escape, importlib/os.system ---


def test_a3_catches_container_init_code_and_root_toolbox_escape(tmp_path: Path) -> None:
    pkg_root = _init_pkg(tmp_path)
    _write(pkg_root / "__init__.py", "import os\nSECRET = os.environ\n")
    _write(tmp_path / "toolbox" / "__init__.py", "import subprocess\n")
    _write(pkg_root / "modules" / "m1" / "__init__.py", "")
    _write(pkg_root / "modules" / "m1" / "api.py", "import toolbox\n")
    layout_issues = check_src_layout_allowlist(tmp_path)
    boundary_issues = check_layer_boundaries(tmp_path)
    assert any("container __init__.py" in msg for msg in layout_issues)
    assert any("repo-root local import 'toolbox'" in msg for msg in boundary_issues)


def test_a3_catches_importlib_dunder_import_and_os_system(tmp_path: Path) -> None:
    pkg_root = _init_pkg(tmp_path)
    _write(
        pkg_root / "modules" / "m1" / "api.py",
        (
            "import importlib\n"
            "import os as _o\n"
            "def f():\n"
            "    importlib.import_module('x')\n"
            "    __import__('sqlite3')\n"
            "    _o.system('echo hi')\n"
            "    return _o.environ\n"
        ),
    )
    issues = check_no_direct_env_or_io_in_pure_layers(tmp_path)
    assert any("importlib" in msg for msg in issues)
    assert any("__import__()" in msg for msg in issues)
    assert any("os.system" in msg for msg in issues)
    assert any("os.environ" in msg for msg in issues)


# --- A4: file-level ruff noqa, per-function markers, os alias ---


def test_a4_catches_file_level_ruff_noqa_and_per_function_missing_marker(tmp_path: Path) -> None:
    pkg_root = _init_pkg(tmp_path)
    directive = "#" + " ruff: noqa: C901"
    _write(pkg_root / "modules" / "m1" / "api.py", f"{directive}\ndef f(): return 1\n")
    noqa_issues = check_no_silent_except_or_noqa_bypass(tmp_path)
    assert any("file-level" in msg for msg in noqa_issues)

    _write(
        tmp_path / "tests" / "unit" / "test_mixed.py",
        (
            "import pytest\n"
            "@pytest.mark.unit\n"
            "def test_marked():\n"
            "    assert True\n"
            "def test_unmarked():\n"
            "    assert True\n"
        ),
    )
    marker_issues = check_test_integrity(tmp_path)
    assert any("test_unmarked" in msg for msg in marker_issues)
    assert not any("test_marked" in msg for msg in marker_issues)


# --- B: False-positive fixes (legitimate code MUST pass) ---


def test_b1_allows_sha_256_but_catches_part_0_and_consecutive_splits(tmp_path: Path) -> None:
    pkg_root = _init_pkg(tmp_path)
    _write(pkg_root / "modules" / "crypto" / "_funcs" / "sha_256.py", "def digest(): return 1\n")
    assert check_source_line_budget_and_split_names(tmp_path) == []

    _write(pkg_root / "modules" / "crypto" / "_funcs" / "part_0.py", "x = 1\n")
    _write(pkg_root / "modules" / "crypto" / "_funcs" / "step_0.py", "x = 1\n")
    _write(pkg_root / "modules" / "crypto" / "_funcs" / "step_1.py", "x = 2\n")
    issues = check_source_line_budget_and_split_names(tmp_path)
    assert any("part_0.py" in msg for msg in issues)
    assert any("consecutive numbered split" in msg for msg in issues)
    assert not any("sha_256.py" in msg for msg in issues)


def test_b2_allows_domain_valve_open_but_catches_builtin_io_and_path_open(tmp_path: Path) -> None:
    pkg_root = _init_pkg(tmp_path)
    _write(
        pkg_root / "modules" / "ctrl" / "api.py",
        "def activate(valve):\n    return valve.open()\n",
    )
    assert check_no_direct_env_or_io_in_pure_layers(tmp_path) == []

    _write(
        pkg_root / "modules" / "bad_io" / "api.py",
        (
            "import io as _io\n"
            "from pathlib import Path\n"
            "def f():\n"
            "    open('a.txt')\n"
            "    _io.open('b.txt')\n"
            "    Path('c.txt').open()\n"
        ),
    )
    issues = check_no_direct_env_or_io_in_pure_layers(tmp_path)
    assert len([m for m in issues if "open()" in m]) == 3


def test_b3_allows_same_name_different_body_helpers_but_catches_identical_body(
    tmp_path: Path,
) -> None:
    pkg_root = _init_pkg(tmp_path)
    _write(pkg_root / "shared" / "funcs" / "numeric.py", "def compute_mean(xs):\n    return 0\n")
    _write(
        pkg_root / "modules" / "m1" / "_funcs" / "validation.py",
        "def validate_module_inputs(x):\n    return x > 0\n",
    )
    _write(
        pkg_root / "modules" / "m2" / "_funcs" / "validation.py",
        "def validate_module_inputs(x):\n    return len(x) > 3\n",
    )
    assert check_no_duplicate_helper_functions(tmp_path) == []

    _write(
        pkg_root / "modules" / "m1" / "_funcs" / "ops.py",
        "def compute_mean(xs):\n    return 1\ndef norm(v):\n    return [x * 2 for x in v]\n",
    )
    _write(
        pkg_root / "modules" / "m2" / "_funcs" / "ops.py",
        "def norm(v):\n    '''different docstring'''\n    return [x * 2 for x in v]\n",
    )
    issues = check_no_duplicate_helper_functions(tmp_path)
    assert any("compute_mean" in msg for msg in issues)
    assert any("identical helper 'norm'" in msg for msg in issues)


# --- Retained H1.6 regressions (cycles, private imports, layer boundaries, escape dir) ---


def test_retains_h16_core_regression_checks(tmp_path: Path) -> None:
    pkg_root = _init_pkg(tmp_path)
    _write(pkg_root / "common" / "hack.py", "x = 1\n")
    _write(pkg_root / "modules" / "aa" / "__init__.py", "")
    _write(pkg_root / "modules" / "aa" / "api.py", f"from {PKG}.modules import bb\n")
    _write(pkg_root / "modules" / "bb" / "__init__.py", "")
    _write(pkg_root / "modules" / "bb" / "api.py", "from .. import aa\n")
    _write(pkg_root / "apps" / "app1" / "main.py", f"from {PKG}.modules.aa._funcs import h\n")
    assert any("common" in msg for msg in check_src_layout_allowlist(tmp_path))
    assert check_no_module_cycles(tmp_path)
    assert any("_funcs" in msg for msg in check_no_private_module_imports(tmp_path))


# --- Issue #7: shadow tool configs, param_types drift, deterministic merge policy ---


def test_issue7_catches_shadow_tool_configs(tmp_path: Path) -> None:
    _write(tmp_path / "ruff.toml", "line-length = 200\n")
    _write(tmp_path / "mypy.ini", "[mypy]\nignore_errors = True\n")
    _write(tmp_path / "sub" / "pytest.ini", "[pytest]\n")
    issues = check_no_shadow_tool_configs(tmp_path)
    assert any("ruff.toml" in msg for msg in issues)
    assert any("mypy.ini" in msg for msg in issues)
    assert any("pytest.ini" in msg for msg in issues)


def test_issue7_catches_api_param_type_drift(tmp_path: Path) -> None:
    pkg_root = _init_pkg(tmp_path)
    spec = {
        "module": "m1",
        "version": "1.0.0",
        "exports": ["run_m1"],
        "functions": {
            "run_m1": {
                "params": ["timeout_ms"],
                "param_types": {"timeout_ms": "Milliseconds"},
                "defaults": {"timeout_ms": "1000"},
                "returns": "int",
            }
        },
        "errors": ["InvalidInputError"],
    }
    _write(tmp_path / "contracts" / "m1.md", f"# m1\n```json\n{json.dumps(spec)}\n```\n")
    _write(pkg_root / "modules" / "m1" / "__init__.py", "__all__ = ['run_m1']\n")
    _write(
        pkg_root / "modules" / "m1" / "api.py",
        "def run_m1(timeout_ms: Milliseconds | None = 1000) -> int:\n    return 1\n",
    )
    _write(
        tmp_path / "tests" / "contracts" / "test_m1_contract.py",
        "import pytest\npytestmark = pytest.mark.contract\ndef test_ok(): pass\n",
    )
    issues = check_contract_spec_alignment(tmp_path)
    assert any("param_types" in msg for msg in issues)


def test_issue7_merge_policy_classifies_protected_and_normal_paths() -> None:
    verdict_ok, protected_ok = classify_changed_paths(
        [
            "src/app_harness/modules/sample_module/_funcs/validation.py",
            "tests/unit/test_sample_module_funcs.py",
        ]
    )
    assert verdict_ok == "AUTO_MERGE_ELIGIBLE"
    assert protected_ok == []

    verdict_human, protected_human = classify_changed_paths(
        [
            "src/app_harness/modules/sample_module/api.py",
            "tests/conftest.py",
            "docs/adr/0003-tiered-merge-policy-and-h1-closure.md",
            "contracts/sample_module.md",
        ]
    )
    assert verdict_human == "HUMAN_MERGE_REQUIRED"
    assert protected_human == [
        "contracts/sample_module.md",
        "docs/adr/0003-tiered-merge-policy-and-h1-closure.md",
        "tests/conftest.py",
    ]


def test_h2_catches_print_in_modules_and_shared(tmp_path: Path) -> None:
    pkg_root = _init_pkg(tmp_path)
    _write(pkg_root / "modules" / "m1" / "api.py", "def run():\n    print('debug')\n")
    _write(pkg_root / "shared" / "funcs" / "util.py", "def helper():\n    print('hi')\n")
    issues = check_no_direct_env_or_io_in_pure_layers(tmp_path)
    assert any("m1" in msg and "print()" in msg for msg in issues)
    assert any("util.py" in msg and "print()" in msg for msg in issues)


def test_catches_silent_markdown_heading_deletion_and_requires_human_merge() -> None:
    diff_text = (
        "diff --git a/ROADMAP.md b/ROADMAP.md\n"
        "--- a/ROADMAP.md\n"
        "+++ b/ROADMAP.md\n"
        "@@ -20,3 +20,1 @@\n"
        "-## H2 — Runtime\n"
        "-## H3 — AI Inference\n"
        "+## H3 — AI Inference\n"
    )
    removed = find_removed_doc_headings(diff_text)
    assert removed == [("ROADMAP.md", "## H2 — Runtime")]
    verdict, protected = classify_changed_paths(["ROADMAP.md"], removed_doc_headings=removed)
    assert verdict == "HUMAN_MERGE_REQUIRED"
    assert protected == []


def test_merge_policy_protects_every_configured_entry_including_dot_prefixes() -> None:
    expected_samples = (
        list(PROTECTED_EXACT)
        + [f"{prefix}sample.md" for prefix in PROTECTED_PREFIXES]
        + [f"./{prefix}nested/file.yml" for prefix in PROTECTED_PREFIXES]
        + [r".\.agents\coder.md", r".github\workflows\ci.yml", "tests/unit/conftest.py"]
    )
    for sample in expected_samples:
        assert is_protected_path(sample), f"expected protected path: {sample}"
        verdict, protected = classify_changed_paths([sample])
        assert verdict == "HUMAN_MERGE_REQUIRED", f"missed protection for {sample}"
        assert len(protected) == 1


def test_merge_policy_catches_full_markdown_file_deletion() -> None:
    diff_text = (
        "diff --git a/docs/ARCHITECTURE.md b/docs/ARCHITECTURE.md\n"
        "deleted file mode 100644\n"
        "--- a/docs/ARCHITECTURE.md\n"
        "+++ /dev/null\n"
        "@@ -1,3 +0,0 @@\n"
        "-# Architecture\n"
        "-## 1. Purpose\n"
        "-Body\n"
    )
    removed = find_removed_doc_headings(diff_text)
    assert removed == [
        ("docs/ARCHITECTURE.md", "# Architecture"),
        ("docs/ARCHITECTURE.md", "## 1. Purpose"),
    ]
    verdict, _ = classify_changed_paths(["docs/ARCHITECTURE.md"], removed_doc_headings=removed)
    assert verdict == "HUMAN_MERGE_REQUIRED"


def test_merge_policy_catches_protected_file_rename_and_doc_delete_in_git(tmp_path: Path) -> None:
    def _git(*args: str) -> None:
        proc = subprocess.run(
            ["git", *args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    _git("init", "-b", "main")
    _git("config", "user.email", "test@example.com")
    _git("config", "user.name", "Test User")
    _write(tmp_path / "tests" / "contracts" / "test_m.py", "def test_ok():\n    assert True\n")
    _write(tmp_path / "docs" / "guide.md", "# Guide\n## Keep Me\nBody\n")
    _git("add", "-A")
    _git("commit", "-m", "init")

    _git("checkout", "-b", "feat/move")
    (tmp_path / "tests" / "unit").mkdir(parents=True, exist_ok=True)
    _git("mv", "tests/contracts/test_m.py", "tests/unit/test_m.py")
    _git("rm", "docs/guide.md")
    _git("commit", "-m", "move protected test and delete doc")

    changed = _git_changed_files("main", cwd=str(tmp_path))
    removed = find_removed_doc_headings(_git_markdown_diff("main", cwd=str(tmp_path)))
    verdict, protected = classify_changed_paths(changed, removed_doc_headings=removed)
    assert verdict == "HUMAN_MERGE_REQUIRED"
    assert "tests/contracts/test_m.py" in protected
    assert ("docs/guide.md", "# Guide") in removed
    assert ("docs/guide.md", "## Keep Me") in removed


# --- H4: Baseline Ratchet & anti-abuse checks ---


def _init_minimal_valid_repo(tmp_path: Path) -> Path:
    pkg_root = _init_pkg(tmp_path)
    _write(pkg_root / "shared" / "__init__.py", "from __future__ import annotations\n")
    _write(pkg_root / "modules" / "__init__.py", "from __future__ import annotations\n")
    _write(pkg_root / "modules" / "legacy" / "__init__.py", '__all__ = ["run"]\n')
    _write(
        pkg_root / "modules" / "legacy" / "api.py",
        "from __future__ import annotations\n\ndef run() -> int:\n    return 1\n",
    )
    _write(
        tmp_path / "contracts" / "legacy.md",
        "# Contract: legacy\n\n```json\n"
        + json.dumps(
            {
                "module": "legacy",
                "version": "1.0.0",
                "exports": ["run"],
                "functions": {
                    "run": {
                        "params": [],
                        "param_types": {},
                        "defaults": {},
                        "returns": "int",
                    }
                },
                "errors": [],
            }
        )
        + "\n```\n",
    )
    _write(
        tmp_path / "tests" / "contracts" / "test_legacy_contract.py",
        "import pytest\n\npytestmark = pytest.mark.contract\n\ndef test_ok() -> None:\n"
        "    assert 1 == 1\n",
    )
    return pkg_root


def test_h4_baseline_ratchet_freezes_legacy_and_blocks_new_violations(tmp_path: Path) -> None:
    pkg_root = _init_minimal_valid_repo(tmp_path)
    api_path = pkg_root / "modules" / "legacy" / "api.py"
    big_path = pkg_root / "modules" / "legacy" / "_funcs" / "big.py"

    _write(
        api_path,
        "from __future__ import annotations\nimport sqlite3\n\n"
        "def run() -> int:\n    _ = sqlite3\n    return 1\n",
    )
    big_lines = ["from __future__ import annotations"] + [
        f"X_{i} = {i}" for i in range(MAX_SRC_FILE_LINES + 20)
    ]
    _write(big_path, "\n".join(big_lines) + "\n")

    assert arch_main([str(tmp_path)]) == 1
    assert baseline_main(["--generate", str(tmp_path)]) == 0
    assert (tmp_path / BASELINE_REL_PATH).exists()
    assert arch_main([str(tmp_path)]) == 0

    # Line-number shift in a baselined file must not break the baseline
    _write(
        api_path,
        "# header 1\n# header 2\n# header 3\n" + api_path.read_text(encoding="utf-8"),
    )
    assert arch_main([str(tmp_path)]) == 0

    # Adding a second identical violation in the same file must fail (multiset count)
    _write(
        api_path,
        api_path.read_text(encoding="utf-8") + "import sqlite3 as sq2\n_ = sq2\n",
    )
    assert arch_main([str(tmp_path)]) == 1

    # Revert second sqlite3, grow baselined big.py by 1 line -> must fail max_lines ceiling
    _write(
        api_path,
        "from __future__ import annotations\nimport sqlite3\n\n"
        "def run() -> int:\n    _ = sqlite3\n    return 1\n",
    )
    _write(big_path, big_path.read_text(encoding="utf-8") + "EXTRA = 1\n")
    assert arch_main([str(tmp_path)]) == 1


def test_h4_baseline_prune_tightens_monotonically_and_never_absorbs_new_debt(
    tmp_path: Path,
) -> None:
    pkg_root = _init_minimal_valid_repo(tmp_path)
    api_path = pkg_root / "modules" / "legacy" / "api.py"
    big_path = pkg_root / "modules" / "legacy" / "_funcs" / "big.py"

    _write(
        api_path,
        "from __future__ import annotations\nimport sqlite3\n\n"
        "def run() -> int:\n    _ = sqlite3\n    return 1\n",
    )
    big_lines = ["from __future__ import annotations"] + [
        f"X_{i} = {i}" for i in range(MAX_SRC_FILE_LINES + 20)
    ]
    _write(big_path, "\n".join(big_lines) + "\n")
    assert baseline_main(["--generate", str(tmp_path)]) == 0

    # Resolve big.py (<= MAX_SRC_FILE_LINES), but introduce a brand-new subprocess violation
    _write(big_path, "from __future__ import annotations\nX_0 = 0\n")
    _write(
        api_path,
        "from __future__ import annotations\nimport sqlite3\nimport subprocess\n\n"
        "def run() -> int:\n    _ = (sqlite3, subprocess)\n    return 1\n",
    )
    assert baseline_main(["--prune", str(tmp_path)]) == 0
    raw = json.loads((tmp_path / BASELINE_REL_PATH).read_text(encoding="utf-8"))
    assert raw["max_lines"] == {}
    assert all("subprocess" not in fp for fp in raw["gates"].get("NO_DIRECT_ENV_OR_IO", {}))
    assert arch_main([str(tmp_path)]) == 1

    # Resolve all remaining violations: default mode passes with prune notice, --strict-stale fails
    _write(
        api_path,
        "from __future__ import annotations\n\ndef run() -> int:\n    return 1\n",
    )
    assert arch_main([str(tmp_path)]) == 0
    assert arch_main([str(tmp_path), "--strict-stale"]) == 1

    # Pruning an all-clean repo deletes baseline.json completely
    assert baseline_main(["--prune", str(tmp_path)]) == 0
    assert not (tmp_path / BASELINE_REL_PATH).exists()
    assert arch_main([str(tmp_path), "--strict-stale"]) == 0


def test_h4_baseline_anti_abuse_rejects_non_baselinable_gates_and_bad_schema(
    tmp_path: Path,
) -> None:
    _init_minimal_valid_repo(tmp_path)
    valid_ids = frozenset(spec.gate_id for spec in GATE_REGISTRY)

    # 1. baseline.json is always a protected path requiring human merge
    verdict, protected = classify_changed_paths([BASELINE_REL_PATH.as_posix()])
    assert verdict == "HUMAN_MERGE_REQUIRED"
    assert protected == ["tests/architecture/baseline.json"]

    # 2. --generate refuses if a non-baselinable gate (shadow ruff.toml) is failing
    _write(tmp_path / "ruff.toml", "line-length = 120\n")
    assert baseline_main(["--generate", str(tmp_path)]) == 1
    (tmp_path / "ruff.toml").unlink()

    # 3. Hand-crafting non-baselinable gates or invalid schemas in baseline.json fails Fast
    bad_payloads: list[dict[str, object]] = [
        {"schema_version": 2, "gates": {}, "max_lines": {}},
        {"schema_version": 1, "gates": {}, "max_lines": {}, "extra": True},
        {"schema_version": 1, "gates": {"UNKNOWN_GATE": {"x": 1}}, "max_lines": {}},
        {"schema_version": 1, "gates": {}, "max_lines": {"src/demo_pkg/a.py": MAX_SRC_FILE_LINES}},
        {
            "schema_version": 1,
            "gates": {},
            "max_lines": {r"src\demo_pkg\a.py": MAX_SRC_FILE_LINES + 50},
        },
        {
            "schema_version": 1,
            "gates": {"NO_DIRECT_ENV_OR_IO": {"src/demo_pkg/a.py: err": True}},
            "max_lines": {},
        },
    ]
    for gate_id in sorted(NON_BASELINABLE_GATES):
        bad_payloads.append(
            {"schema_version": 1, "gates": {gate_id: {"some/path.py: err": 1}}, "max_lines": {}}
        )

    for payload in bad_payloads:
        _write(tmp_path / BASELINE_REL_PATH, json.dumps(payload))
        try:
            load_baseline(tmp_path, valid_gate_ids=valid_ids)
        except BaselineSchemaError:
            pass
        else:
            raise AssertionError(f"expected BaselineSchemaError for payload: {payload}")
        assert arch_main([str(tmp_path)]) == 1


# --- Issues #17, #18, #19: Cold-Start hardening regression tests ---


def test_issue17_blocks_sibling_pkg_baseline_second_generate_and_cp949(tmp_path: Path) -> None:
    pkg_root = _init_minimal_valid_repo(tmp_path)

    # 1. Sibling legacy package triggers SRC_LAYOUT_ALLOWLIST (non-baselinable)
    _write(tmp_path / "src" / "legacy_shop" / "core.py", "X = 1\n")
    assert baseline_main(["--generate", str(tmp_path)]) == 1
    (tmp_path / "src" / "legacy_shop" / "core.py").unlink()
    (tmp_path / "src" / "legacy_shop").rmdir()

    # 2. Second --generate refused; reduced max_lines triggers stale notice; deleting split file ok
    funcs_dir = pkg_root / "modules" / "legacy" / "_funcs"
    big_path = funcs_dir / "big.py"
    big_lines_80 = ["from __future__ import annotations"] + [
        f"X_{i} = {i}" for i in range(MAX_SRC_FILE_LINES + 80)
    ]
    _write(big_path, "\n".join(big_lines_80) + "\n")
    for i in range(4):
        _write(funcs_dir / f"handler_{i}.py", f"VAL_{i} = {i}\n")

    assert baseline_main(["--generate", str(tmp_path)]) == 0
    assert baseline_main(["--generate", str(tmp_path)]) == 1
    assert arch_main([str(tmp_path)]) == 0

    # Delete one numbered split file (handler_3.py) -> fingerprint stays stable
    (funcs_dir / "handler_3.py").unlink()
    assert arch_main([str(tmp_path)]) == 0

    # Shrink big.py (still > MAX_SRC_FILE_LINES) -> default passes, --strict-stale flags reduction
    big_lines_20 = ["from __future__ import annotations"] + [
        f"X_{i} = {i}" for i in range(MAX_SRC_FILE_LINES + 20)
    ]
    _write(big_path, "\n".join(big_lines_20) + "\n")
    assert arch_main([str(tmp_path)]) == 0
    assert arch_main([str(tmp_path), "--strict-stale"]) == 1
    assert baseline_main(["--prune", str(tmp_path)]) == 0
    assert arch_main([str(tmp_path), "--strict-stale"]) == 0

    # 3. Non-UTF-8 (CP949) file reports path cleanly instead of crashing with UnicodeDecodeError
    cp949_path = funcs_dir / "cp949_legacy.py"
    cp949_path.write_bytes(b"# \xc7\xd1\xb1\xdb\nX = 1\n")
    bom_issues = check_no_utf8_bom(tmp_path)
    assert any("cp949_legacy.py" in msg and "UTF-8" in msg for msg in bom_issues)
    assert arch_main([str(tmp_path)]) == 1


def test_issue18_merge_policy_dirty_or_empty_never_auto_eligible() -> None:
    verdict_empty, _ = classify_changed_paths([])
    assert verdict_empty == "NO_CHANGES_NOT_ELIGIBLE"

    verdict_dirty, _ = classify_changed_paths(
        ["src/app_harness/modules/sample_module/_funcs/validation.py"],
        has_uncommitted_changes=True,
    )
    assert verdict_dirty == "NOT_ELIGIBLE_UNCOMMITTED_CHANGES"


def test_issue18_catches_adapter_env_and_flow_io_and_ignores_stale_pycache(tmp_path: Path) -> None:
    pkg_root = _init_minimal_valid_repo(tmp_path)
    _write(pkg_root / "adapters" / "__init__.py", "from __future__ import annotations\n")
    _write(
        pkg_root / "adapters" / "db" / "adapter.py",
        "import os\nURL = os.environ.get('DB_URL')\n",
    )
    _write(pkg_root / "apps" / "__init__.py", "from __future__ import annotations\n")
    _write(
        pkg_root / "apps" / "demo" / "flow.py",
        "import sqlite3\ndef run():\n    open('x.txt', 'w')\n    return sqlite3\n",
    )
    _write(
        pkg_root / "apps" / "demo" / "config.py",
        "from pathlib import Path\ndef load(p: Path) -> str:\n    return p.read_text()\n",
    )
    issues = check_no_direct_env_or_io_in_pure_layers(tmp_path)
    assert any("adapters" in msg and "os.environ" in msg for msg in issues)
    assert any("flow.py" in msg and "sqlite3" in msg for msg in issues)
    assert any("flow.py" in msg and "open()" in msg for msg in issues)
    assert not any("config.py" in msg for msg in issues)

    # Stale __pycache__-only directory under modules/ must not trigger layout/contract failures
    stale_cache = pkg_root / "modules" / "old_branch_mod" / "__pycache__"
    stale_cache.mkdir(parents=True)
    (stale_cache / "api.cpython-312.pyc").write_bytes(b"0000")
    assert check_src_layout_allowlist(tmp_path) == []
    assert check_contract_spec_alignment(tmp_path) == []


def test_issue19_allows_pure_stdlib_and_verifies_contract_metadata(tmp_path: Path) -> None:
    pkg_root = _init_minimal_valid_repo(tmp_path)
    _write(
        pkg_root / "modules" / "legacy" / "api.py",
        (
            "from __future__ import annotations\n"
            "from http import HTTPStatus\n"
            "from urllib.parse import quote\n\n"
            "def run() -> int:\n"
            "    _ = (HTTPStatus.OK, quote('a b'))\n"
            "    return 1\n"
        ),
    )
    assert check_no_direct_env_or_io_in_pure_layers(tmp_path) == []

    # Network submodules under urllib/http remain blocked
    _write(
        pkg_root / "modules" / "legacy" / "_funcs" / "net.py",
        "import urllib.request\nimport http.client\n_ = (urllib.request, http.client)\n",
    )
    net_issues = check_no_direct_env_or_io_in_pure_layers(tmp_path)
    assert any("urllib.request" in msg for msg in net_issues)
    assert any("http.client" in msg for msg in net_issues)

    # Bad version, unknown error, and missing param_types in contract-spec are caught
    _write(pkg_root / "shared" / "errors.py", "class InvalidInputError(Exception):\n    pass\n")
    bad_spec = {
        "module": "legacy",
        "version": "v1",
        "exports": ["run"],
        "functions": {"run": {"params": [], "defaults": {}, "returns": "int"}},
        "errors": ["MadeUpError"],
    }
    _write(
        tmp_path / "contracts" / "legacy.md",
        f"# legacy\n```json\n{json.dumps(bad_spec)}\n```\n",
    )
    meta_issues = check_contract_spec_alignment(tmp_path)
    assert any("SemVer" in msg for msg in meta_issues)
    assert any("MadeUpError" in msg for msg in meta_issues)
    assert any("param_types" in msg for msg in meta_issues)
