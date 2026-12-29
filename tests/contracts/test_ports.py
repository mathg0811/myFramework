"""Ports in the contracts equal the ports in the code; the architecture gate does not cover them."""

import ast
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# Filtered by hand: on Windows a pattern with lower-case letters also finds README.md.
CONTRACTS = sorted(
    path
    for path in (ROOT / "contracts").glob("*.md")
    if path.stem.islower() and path.stem[0] != "_"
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


@pytest.mark.contract
def test_every_module_of_the_target_design_has_a_contract() -> None:
    assert len(CONTRACTS) == 8


@pytest.mark.contract
@pytest.mark.parametrize("contract", CONTRACTS, ids=lambda path: path.stem)
def test_ports_match(contract: Path) -> None:
    block = re.search(r"```json\n(.*?)\n```", contract.read_text(encoding="utf-8"), re.S)
    assert block is not None
    source = ROOT / "src/visionarch/modules" / contract.stem / "_ports.py"
    assert json.loads(block.group(1))["ports"] == port_methods(source)
