from __future__ import annotations

import importlib

import pytest

import visionarch
from visionarch import cli

LAYER_PACKAGES = [
    "visionarch.core",
    "visionarch.runtime",
    "visionarch.tasks",
    "visionarch.io",
    "visionarch.guardrails",
    "visionarch.pipeline",
    "visionarch.telemetry",
    "visionarch.config",
]


def test_version_is_set() -> None:
    assert visionarch.__version__
    assert visionarch.__version__ != "0.0.0+unknown"


@pytest.mark.parametrize("name", LAYER_PACKAGES)
def test_layer_packages_import(name: str) -> None:
    module = importlib.import_module(name)
    assert module.__doc__, f"{name} must document its responsibility"


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert visionarch.__version__ in capsys.readouterr().out


def test_cli_without_arguments_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 0
    assert "usage: visionarch" in capsys.readouterr().out


def test_summary_formatting() -> None:
    from visionarch.pipeline.runner import RunSummary

    text = cli.format_summary(RunSummary())
    assert "verdicts      -" in text and "fallbacks     -" in text
