"""Build components from a validated config through the registries (D-017, DP-5).

Constructor arguments from the config are validated against each constructor's type hints before the
component is created, so a typo or a wrong type fails at assembly with the offending key (DP-2).
Components never see pydantic (DP-6). Services that the assembler owns — ``metrics`` and a loaded
``backend`` — are injected, not configured.
"""

from __future__ import annotations

import importlib
import inspect
import types
import typing
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

from pydantic import ConfigDict, TypeAdapter, ValidationError

from visionarch.apps.config.loader import format_validation_error
from visionarch.apps.config.schema import (
    ComponentConfig,
    ModelSection,
    PipelineConfig,
    RunnerSection,
)
from visionarch.shared.core.analysis import ANALYZERS, Analyzer
from visionarch.shared.core.backend import BACKENDS, BackendConfig, InferenceBackend
from visionarch.shared.core.errors import ConfigError
from visionarch.shared.core.guard import (
    ACTION_SHIELDS,
    FALLBACK_POLICIES,
    GUARDRAILS,
    ActionShield,
    FallbackPolicy,
    Guardrail,
)
from visionarch.shared.core.io import SINKS, SOURCES, ObservationSource, ResultSink
from visionarch.shared.core.metrics import NULL_METRICS, Metrics
from visionarch.shared.core.model import TASK_MODELS, TaskModel
from visionarch.shared.core.registry import Registry

BUILTIN_PLUGINS: tuple[str, ...] = (
    "visionarch.adapters.runtime.fake",
    "visionarch.modules.tasks.fake_detector",
    "visionarch.modules.tasks.detection.yolox",
    "visionarch.modules.tasks.pose.top_down",
    "visionarch.adapters.io.sources.synthetic",
    "visionarch.adapters.io.sources.video_file",
    "visionarch.adapters.io.sources.coco_images",
    "visionarch.adapters.io.sinks.jsonl",
    "visionarch.adapters.io.sinks.video",
    "visionarch.modules.guardrails.rules.basic",
    "visionarch.modules.guardrails.rules.pose",
    "visionarch.modules.guardrails.rules.pose_temporal",
    "visionarch.adapters.runtime.onnxruntime_backend",
    "visionarch.modules.guardrails.fallback",
    "visionarch.modules.analysis.tracking",
    "visionarch.modules.analysis.flight",
    "visionarch.modules.analysis.swing",
)
"""Modules whose import registers the built-in components. Optional dependencies may be missing."""

INJECTED = frozenset({"metrics", "backend"})

T = TypeVar("T")

_unavailable: dict[str, str] = {}


def import_plugins(modules: Iterable[str], *, optional: bool = False) -> None:
    """Import modules so their registrations run.

    Args:
        modules: Dotted module names.
        optional: Record import failures (e.g. a missing optional dependency) instead of raising;
            they are reported when a component from that module is requested.
    """
    for module in modules:
        try:
            importlib.import_module(module)
        except ImportError as exc:
            if not optional:
                raise ConfigError(f"cannot import plugin {module!r}: {exc}") from None
            _unavailable[module] = str(exc)


def _lookup(registry: Registry[T], name: str) -> T:
    try:
        return registry.get(name)
    except ConfigError as exc:
        if _unavailable:
            hints = "; ".join(f"{m} ({why})" for m, why in sorted(_unavailable.items()))
            raise ConfigError(f"{exc}. Plugins that failed to import: {hints}") from None
        raise


def _construct(cls: Any, kwargs: dict[str, Any], where: str, **injected: Any) -> Any:
    """Validate ``kwargs`` against ``cls``'s constructor and build it, adding accepted injections.

    Each provided key is validated against its type hint on its own; keys whose type cannot be
    expressed as a schema are passed through for the constructor to check. Unknown and missing keys
    are reported together with the accepted ones.
    """
    signature = inspect.signature(cls)
    try:
        hints = typing.get_type_hints(cls.__init__)
    except Exception:  # pragma: no cover - unresolvable annotations: fall back to no type checks
        hints = {}
    params = {
        name: p
        for name, p in signature.parameters.items()
        if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    }
    configurable = sorted(set(params) - INJECTED)
    injected_here = [name for name in kwargs if name in INJECTED]
    if injected_here:
        raise ConfigError(f"{where}: {injected_here} are provided by the framework, not by config")
    unknown = sorted(set(kwargs) - set(params))
    if unknown:
        raise ConfigError(f"{where}: unknown option(s) {unknown}; accepted: {configurable}")
    missing = sorted(
        name
        for name, p in params.items()
        if p.default is p.empty and name not in kwargs and name not in injected
    )
    if missing:
        raise ConfigError(f"{where}: missing required option(s) {missing}")
    arguments: dict[str, Any] = {}
    problems: list[str] = []
    metrics = injected.get("metrics", NULL_METRICS)
    for name, value in kwargs.items():
        built = _nested(hints.get(name), value, f"{where}.{name}", metrics)
        if built is not _NOT_NESTED:
            arguments[name] = built
            continue
        try:
            adapter: TypeAdapter[Any] = TypeAdapter(
                hints.get(name, Any), config=ConfigDict(arbitrary_types_allowed=True)
            )
        except Exception:  # type not expressible as a schema: the constructor validates it
            arguments[name] = value
            continue
        try:
            arguments[name] = adapter.validate_python(value)
        except ValidationError as exc:
            for item in exc.errors():
                location = ".".join(str(part) for part in (name, *item["loc"]))
                problems.append(f"  {location}: {item['msg']}")
    if problems:
        raise ConfigError("\n".join([f"{where}: invalid options", *problems]))
    for name, value in injected.items():
        if name in params:
            arguments[name] = value
        elif name == "backend":
            raise ConfigError(f"{where}: {cls.__name__} does not take a backend")
    return cls(**arguments)


_NOT_NESTED = object()


def _nested(hint: Any, value: Any, where: str, metrics: Metrics) -> Any:
    """Build nested components for parameters typed as ``TaskModel`` or ``list[Guardrail]``.

    Composite models (§5.11) declare their sub-models and guardrails this way; their config sections
    have the same shape as top-level ones. Returns ``_NOT_NESTED`` for ordinary parameters.
    """
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin in (typing.Union, types.UnionType):
        options = [a for a in args if a is not type(None)]
        return _nested(options[0], value, where, metrics) if len(options) == 1 else _NOT_NESTED
    if hint is TaskModel and isinstance(value, Mapping):
        try:
            section = ModelSection.model_validate(dict(value))
        except ValidationError as exc:
            raise ConfigError(format_validation_error(exc, where)) from None
        return build_model(section, where, metrics)
    if origin in (list, Sequence) and args and args[0] is Guardrail and isinstance(value, list):
        guards = []
        for i, item in enumerate(value):
            try:
                guard = ComponentConfig.model_validate(item)
            except ValidationError as exc:
                raise ConfigError(format_validation_error(exc, f"{where}[{i}]")) from None
            guards.append(_component(GUARDRAILS, guard, f"{where}[{i}]", metrics=metrics))
        return guards
    return _NOT_NESTED


def _component(
    registry: Registry[Any], section: ComponentConfig, where: str, **injected: Any
) -> Any:
    cls = _lookup(registry, section.type)
    return _construct(cls, section.kwargs, f"{where} ({section.type})", **injected)


def build_backend(section: ModelSection, where: str, metrics: Metrics) -> InferenceBackend | None:
    """Build and load the model's backend, if the section declares one."""
    spec = section.backend
    if spec is None:
        return None
    cls = _lookup(BACKENDS, spec.type)
    backend: InferenceBackend = _construct(
        cls, {}, f"{where}.backend ({spec.type})", metrics=metrics
    )
    backend.load(
        BackendConfig(
            model_uri=spec.model_uri,
            device=spec.device,
            precision=spec.precision,
            device_index=spec.device_index,
            options=spec.options,
        )
    )
    return backend


def build_model(section: ModelSection, where: str, metrics: Metrics) -> TaskModel:
    """Build a task model, injecting its loaded backend."""
    backend = build_backend(section, where, metrics)
    injected: dict[str, Any] = {"metrics": metrics}
    if backend is not None:
        injected["backend"] = backend
    model: TaskModel = _component(TASK_MODELS, section, where, **injected)
    return model


@dataclass(kw_only=True)
class Components:
    """Everything a pipeline needs, built and validated, not yet running."""

    source: ObservationSource
    model: TaskModel
    fallback_model: TaskModel | None
    guardrails: list[Guardrail] = field(default_factory=list)
    shields: dict[str, ActionShield] = field(default_factory=dict)
    fallback: FallbackPolicy
    sinks: list[ResultSink] = field(default_factory=list)
    analyzers: list[Analyzer] = field(default_factory=list)
    runner: RunnerSection = field(default_factory=RunnerSection)


def build_guardrails(config: PipelineConfig, *, metrics: Metrics = NULL_METRICS) -> list[Guardrail]:
    """Only the guardrails of ``config`` (no models are loaded), e.g. for guardrail benchmarks.

    Raises:
        ConfigError: Unknown rules or invalid arguments.
    """
    import_plugins(BUILTIN_PLUGINS, optional=True)
    import_plugins(config.plugins)
    return [
        _component(GUARDRAILS, g, f"guardrails[{i}]", metrics=metrics)
        for i, g in enumerate(config.guardrails)
    ]


def build_components(config: PipelineConfig, *, metrics: Metrics = NULL_METRICS) -> Components:
    """Instantiate every component of ``config`` (plugins first).

    Raises:
        ConfigError: Unknown component names, invalid arguments, or plugins that cannot be imported.
    """
    import_plugins(BUILTIN_PLUGINS, optional=True)
    import_plugins(config.plugins)
    return Components(
        source=_component(SOURCES, config.source, "source", metrics=metrics),
        model=build_model(config.model, "model", metrics),
        fallback_model=(
            build_model(config.fallback_model, "fallback_model", metrics)
            if config.fallback_model is not None
            else None
        ),
        guardrails=[
            _component(GUARDRAILS, g, f"guardrails[{i}]", metrics=metrics)
            for i, g in enumerate(config.guardrails)
        ],
        shields={
            output: _component(ACTION_SHIELDS, s, f"shields.{output}", metrics=metrics)
            for output, s in config.shields.items()
        },
        fallback=_component(FALLBACK_POLICIES, config.fallback, "fallback", metrics=metrics),
        sinks=[
            _component(SINKS, s, f"sinks[{i}]", metrics=metrics) for i, s in enumerate(config.sinks)
        ],
        analyzers=[
            _component(ANALYZERS, a, f"analyzers[{i}]", metrics=metrics)
            for i, a in enumerate(config.analyzers)
        ],
        runner=config.runner,
    )
