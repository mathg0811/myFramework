from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import PurePosixPath

PROTECTED_EXACT = frozenset({"AGENTS.md", "pyproject.toml"})
PROTECTED_PREFIXES = (
    ".agents/",
    ".github/",
    "contracts/",
    "docs/adr/",
    "tests/architecture/",
    "tests/contracts/",
)
_HEADING_RE = re.compile(r"^#{1,3}\s+.+")


def _normalize_repo_path(raw_path: str) -> str:
    normalized = raw_path.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized.removeprefix("./")
    return normalized.lstrip("/")


def is_protected_path(raw_path: str) -> bool:
    """Return True if a repo-relative path requires human review/merge per D-057."""
    normalized = _normalize_repo_path(raw_path)
    if normalized in PROTECTED_EXACT:
        return True
    if any(normalized.startswith(prefix) for prefix in PROTECTED_PREFIXES):
        return True
    return PurePosixPath(normalized).name == "conftest.py"


def _extract_diff_md_path(line: str) -> str | None:
    for prefix in ("+++ b/", "--- a/"):
        if line.startswith(prefix):
            candidate = line.removeprefix(prefix).strip()
            return candidate if candidate.endswith(".md") else None
    return None


def find_removed_doc_headings(diff_text: str) -> list[tuple[str, str]]:
    """Extract markdown headings (# / ## / ###) removed in a unified diff and not re-added."""
    old_file: str | None = None
    current_file: str | None = None
    removed_by_file: dict[str, list[str]] = {}
    added_by_file: dict[str, set[str]] = {}

    for line in diff_text.splitlines():
        if line.startswith("--- "):
            old_file = _extract_diff_md_path(line)
            continue
        if line.startswith("+++ "):
            current_file = (
                old_file if line.strip() == "+++ /dev/null" else _extract_diff_md_path(line)
            )
            continue
        if current_file is None or not line.startswith(("-", "+")):
            continue
        content = line[1:].strip()
        if not _HEADING_RE.match(content):
            continue
        if line.startswith("-"):
            removed_by_file.setdefault(current_file, []).append(content)
        else:
            added_by_file.setdefault(current_file, set()).add(content)

    return [
        (file_path, heading)
        for file_path in sorted(removed_by_file)
        for heading in removed_by_file[file_path]
        if heading not in added_by_file.get(file_path, set())
    ]


def classify_changed_paths(
    paths: list[str],
    *,
    removed_doc_headings: list[tuple[str, str]] | None = None,
    has_uncommitted_changes: bool = False,
) -> tuple[str, list[str]]:
    protected = sorted({_normalize_repo_path(p) for p in paths if is_protected_path(p)})
    if protected or removed_doc_headings:
        return "HUMAN_MERGE_REQUIRED", protected
    if has_uncommitted_changes:
        return "NOT_ELIGIBLE_UNCOMMITTED_CHANGES", []
    if not paths:
        return "NO_CHANGES_NOT_ELIGIBLE", []
    return "AUTO_MERGE_ELIGIBLE", []


def _git_has_uncommitted_changes(*, cwd: str | None = None) -> bool:
    proc = subprocess.run(
        ["git", "status", "--porcelain"],
        capture_output=True,
        text=True,
        cwd=cwd,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "git status --porcelain failed")
    return bool(proc.stdout.strip())


def _git_changed_files(base_ref: str, *, cwd: str | None = None) -> list[str]:
    proc = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", f"{base_ref}...HEAD"],
        capture_output=True,
        text=True,
        cwd=cwd,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"git diff against {base_ref} failed")
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _git_markdown_diff(base_ref: str, *, cwd: str | None = None) -> str:
    proc = subprocess.run(
        ["git", "diff", "--no-renames", "--unified=0", f"{base_ref}...HEAD", "--", "*.md"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=cwd,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"git diff -- '*.md' against {base_ref} failed")
    return proc.stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Classify whether changed files require human merge per D-057."
    )
    parser.add_argument("--base", default="origin/dev", help="Git base ref for diff comparison")
    parser.add_argument("--files", nargs="*", help="Explicit file list (skips git diff)")
    parser.add_argument(
        "--fail-on-protected",
        action="store_true",
        help="Exit 1 if human merge is required (for automated merge guards)",
    )
    args = parser.parse_args(argv)

    if args.files is not None:
        paths = list(args.files)
        removed_headings: list[tuple[str, str]] = []
        dirty = False
    else:
        paths = _git_changed_files(args.base)
        removed_headings = find_removed_doc_headings(_git_markdown_diff(args.base))
        dirty = _git_has_uncommitted_changes()

    verdict, protected = classify_changed_paths(
        paths,
        removed_doc_headings=removed_headings,
        has_uncommitted_changes=dirty,
    )
    print(f"[MERGE POLICY] {verdict} (checked {len(paths)} changed file(s))")
    for item in protected:
        print(f"  - protected: {item}")
    for file_path, heading in removed_headings:
        print(f"  - removed-doc-heading: {file_path} -> {heading}")
    if dirty:
        print("  - working-tree: uncommitted changes present; commit before checking eligibility")

    if args.fail_on_protected and verdict != "AUTO_MERGE_ELIGIBLE":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
