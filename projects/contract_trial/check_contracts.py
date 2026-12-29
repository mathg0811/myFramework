"""Apply the framework's own gates to the trial.

Run from the repository root: `python -m projects.contract_trial.check_contracts`.
"""

import ast
import json
import re
import sys
from pathlib import Path

from tests.architecture._checks import (
    check_layer_boundaries,
    check_no_direct_env_or_io_in_pure_layers,
    check_no_module_cycles,
    check_no_private_module_imports,
    check_no_silent_except_or_noqa_bypass,
    check_source_line_budget_and_split_names,
)
from tests.architecture._contract_checks import check_contract_spec_alignment

ROOT = Path(__file__).resolve().parent
GATES = (
    check_contract_spec_alignment,
    check_layer_boundaries,
    check_no_direct_env_or_io_in_pure_layers,
    check_no_module_cycles,
    check_no_private_module_imports,
    check_no_silent_except_or_noqa_bypass,
    check_source_line_budget_and_split_names,
)


def port_methods(source: Path) -> dict[str, dict[str, str]]:
    """Port name to method signatures, exactly as written in the code."""
    found: dict[str, dict[str, str]] = {}
    for node in ast.parse(source.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ClassDef):
            found[node.name] = {
                m.name: f"({ast.unparse(m.args)}) -> {ast.unparse(m.returns or ast.Constant(None))}"
                for m in node.body
                if isinstance(m, ast.FunctionDef)
            }
    return found


def check_ports() -> list[str]:
    """The framework gate does not cover ports yet, so the trial compares them itself."""
    problems = []
    for contract in sorted((ROOT / "contracts").glob("[a-z]*.md")):
        block = re.search(r"```json\n(.*?)\n```", contract.read_text(encoding="utf-8"), re.S)
        source = ROOT / "src/visionarch_trial/modules" / contract.stem / "_ports.py"
        if block is None or json.loads(block.group(1)).get("ports") != port_methods(source):
            problems.append(f"{contract.name}: ports differ from the code")
    return problems


def main() -> int:
    """Print every violation; the exit code is 1 if there is one."""
    count = len(list((ROOT / "contracts").glob("[a-z]*.md")))
    problems = [problem for gate in GATES for problem in gate(ROOT)] + check_ports()
    print("\n".join(problems) or f"{count} contracts match the code; {len(GATES)} gates pass")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
