"""Analysis: reasoning across frames after the guard (`docs/ARCHITECTURE.md` §5.13, ADR-0002).

An analyzer reads accepted results of one source in observation order and derives new results
from them: identities (``tracks``), phases and measurements (``events``). Analyzers form a chain;
each one sees the model's accepted outputs plus the outputs of the analyzers before it. They never
see rejected outputs, so reasoning is built only on what the guard let through.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from visionarch.shared.core.errors import ConfigError, ContractViolation
from visionarch.shared.core.observation import Observation
from visionarch.shared.core.registry import Registry
from visionarch.shared.core.results import Result


@dataclass(frozen=True, kw_only=True)
class AnalysisInput:
    """What an analyzer sees for one observation.

    Attributes:
        observation: The observation (time, source, sizes).
        predictions: Accepted model outputs plus the outputs of earlier analyzers in the chain.
        final: This is the last observation of the stream: close every open phase now.
    """

    observation: Observation
    predictions: Mapping[str, Result]
    final: bool = False


@runtime_checkable
class Analyzer(Protocol):
    """Derives results across frames, one source at a time, in observation order.

    Analyzers are deterministic for the same input sequence (replayable, testable) and keep their
    state explicitly. A result that describes the past — an event known only once it ends — is
    emitted with the observation at which it becomes known, carrying the times it describes (P3).
    """

    analyzer_id: str

    @property
    def inputs(self) -> Mapping[str, str]:
        """Named outputs this analyzer reads → their result kind."""
        ...

    @property
    def outputs(self) -> Mapping[str, str]:
        """Named outputs this analyzer produces → their result kind (returned on every update)."""
        ...

    def update(self, item: AnalysisInput) -> Mapping[str, Result]:
        """Process one observation; return exactly the declared outputs."""
        ...


ANALYZERS: Registry[type[Analyzer]] = Registry("analyzer")


def check_analyzer_chain(
    model_outputs: Mapping[str, str], analyzers: Sequence[Analyzer]
) -> dict[str, str]:
    """Check at assembly that every analyzer's inputs exist with the right kind (DP-2).

    Args:
        model_outputs: The model's declared outputs (name → kind).
        analyzers: The chain, in order.

    Returns:
        Every output available after the chain (name → kind).

    Raises:
        ConfigError: An input is missing or of another kind, or an output name is taken.
    """
    available = dict(model_outputs)
    for analyzer in analyzers:
        where = f"analyzer {analyzer.analyzer_id!r}"
        for name, kind in analyzer.inputs.items():
            if name not in available:
                raise ConfigError(
                    f"{where} reads output {name!r}, which nothing before it produces "
                    f"(available: {sorted(available)})"
                )
            if available[name] != kind:
                raise ConfigError(
                    f"{where} reads {name!r} as {kind!r}, but it is {available[name]!r}"
                )
        for name, kind in analyzer.outputs.items():
            if name in available:
                raise ConfigError(f"{where} produces {name!r}, which already exists")
            available[name] = kind
    return available


def check_analyzer_outputs(analyzer: Analyzer, produced: Mapping[str, Result]) -> None:
    """Raise :class:`ContractViolation` unless ``produced`` matches the declared outputs."""
    declared = analyzer.outputs
    if set(produced) != set(declared):
        raise ContractViolation(
            f"analyzer {analyzer.analyzer_id!r} returned {sorted(produced)}, "
            f"declared {sorted(declared)}"
        )
    for name, result in produced.items():
        if result.kind != declared[name]:
            raise ContractViolation(
                f"analyzer {analyzer.analyzer_id!r}: output {name!r} is {result.kind!r}, "
                f"declared {declared[name]!r}"
            )
