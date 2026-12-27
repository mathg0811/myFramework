from __future__ import annotations

import importlib

import pytest

from visionarch.apps import cli
from visionarch.apps.version import __version__

pytestmark = pytest.mark.unit

LAYER_PACKAGES = [
    "visionarch.shared.core",
    "visionarch.adapters.runtime",
    "visionarch.modules.tasks",
    "visionarch.adapters.io",
    "visionarch.modules.guardrails",
    "visionarch.modules.pipeline",
    "visionarch.adapters.telemetry",
    "visionarch.apps.config",
]


def test_version_is_set() -> None:
    assert __version__
    assert __version__ != "0.0.0+unknown"


@pytest.mark.parametrize("name", LAYER_PACKAGES)
def test_layer_packages_import(name: str) -> None:
    module = importlib.import_module(name)
    assert module.__doc__, f"{name} must document its responsibility"


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_cli_without_arguments_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 0
    assert "usage: visionarch" in capsys.readouterr().out


def test_summary_formatting() -> None:
    from visionarch.modules.pipeline.runner import RunSummary

    text = cli.format_summary(RunSummary())
    assert "verdicts      -" in text and "fallbacks     -" in text


def test_cli_output_survives_a_console_without_the_character() -> None:
    import io

    from visionarch.apps.cli import tolerant

    raw = io.BytesIO()
    stream = tolerant(io.TextIOWrapper(raw, encoding="cp949", newline="\n"))
    print("visionarch 0.2 — run", file=stream)
    stream.flush()
    assert raw.getvalue() == b"visionarch 0.2 ? run\n"
    tolerant(io.StringIO())  # streams without reconfigure are left alone
