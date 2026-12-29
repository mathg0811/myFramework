from __future__ import annotations

import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


def run_pytest_no_skip(pytest_args: list[str]) -> int:
    """Run pytest and fail if any test fails, 0 tests run, or >= 1 test is skipped."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        xml_path = Path(tmp_dir) / "report.xml"
        cmd = [sys.executable, "-m", "pytest", f"--junitxml={xml_path}", *pytest_args]
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            return proc.returncode
        if not xml_path.exists():
            print("[CI_PYTEST FAILED] JUnit XML report was not generated.", file=sys.stderr)
            return 1
        root = ET.parse(xml_path).getroot()
        suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
        total_tests = sum(int(s.attrib.get("tests", "0")) for s in suites)
        total_skipped = sum(int(s.attrib.get("skipped", "0")) for s in suites)
        if total_tests == 0:
            print("[CI_PYTEST FAILED] 0 tests were executed.", file=sys.stderr)
            return 1
        if total_skipped > 0:
            print(
                f"[CI_PYTEST FAILED] {total_skipped} test(s) were skipped "
                f"(skips are forbidden outside HIL).",
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(run_pytest_no_skip(sys.argv[1:]))
