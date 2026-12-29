"""Benchmark reports: versioned JSON (DP-9) and Markdown for one run or a comparison of several."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from visionarch.shared.core.errors import ConfigError

REPORT_KIND = "visionarch.benchmark"
REPORT_SCHEMA_VERSION = 1

# Rows of the comparison table: the headline numbers a reader compares first.
_HEADLINE = (
    ("pipeline.latency_s", "end-to-end latency"),
    ("stage.predict.latency_s", "predict stage"),
    ("stage.source.latency_s", "source stage"),
    ("stage.guard.latency_s", "guard stage"),
)


def write_report(report: Mapping[str, Any], directory: str | Path) -> tuple[Path, Path]:
    """Write ``<label>-<timestamp>.json`` and ``.md`` into ``directory``; return both paths."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{report['label']}-{report['created_utc'].replace(':', '').replace('-', '')}"
    json_path = folder / f"{stem}.json"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path = folder / f"{stem}.md"
    md_path.write_text(render_markdown([report]), encoding="utf-8")
    return json_path, md_path


def load_report(path: str | Path) -> dict[str, Any]:
    """Read a report and check that this version of the framework understands it.

    Raises:
        ConfigError: If the file is not a benchmark report of a supported schema version.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"cannot read benchmark report {path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("kind") != REPORT_KIND:
        raise ConfigError(f"{path} is not a visionarch benchmark report")
    if data.get("schema_version") != REPORT_SCHEMA_VERSION:
        raise ConfigError(
            f"{path} has report schema {data.get('schema_version')}, "
            f"this version reads {REPORT_SCHEMA_VERSION}"
        )
    return data


def render_markdown(reports: Sequence[Mapping[str, Any]]) -> str:
    """One report in full, or a side-by-side comparison of several."""
    if not reports:
        raise ConfigError("no reports to render")
    if len(reports) == 1:
        return _single(reports[0])
    return _comparison(reports)


def _single(report: Mapping[str, Any]) -> str:
    env = report["environment"]
    opts = report["options"]
    lines = [
        f"# Benchmark: {report['label']}",
        "",
        f"- Config: `{report['config']['path']}` (sha256 `{report['config']['sha256'][:12]}`)",
        f"- Models: {', '.join(f'`{m}`' for m in report['model_ids']) or '-'}",
        f"- Created: {report['created_utc']}",
        f"- Method: {opts['repeat']} repetition(s), first {opts['warmup']} samples excluded each",
        f"- Mode: {_mode(report)}",
        "",
        "## Environment",
        "",
        "| | |",
        "|---|---|",
        *(f"| {name} | {value} |" for name, value in _environment_rows(env)),
        "",
        "## Throughput",
        "",
        f"{_fps(report)} records/s (min {report['throughput_fps']['min']:.2f}, "
        f"max {report['throughput_fps']['max']:.2f} over repetitions)",
        "",
        "## Latency (ms)",
        "",
        "| metric | n | mean | p50 | p95 | p99 | max |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, stats in report["latency_s"].items():
        lines.append(
            f"| `{key}` | {int(stats['n'])} | "
            + " | ".join(f"{stats[s] * 1e3:.2f}" for s in ("mean", "p50", "p95", "p99", "max"))
            + " |"
        )
    lines += ["", "## Counters (all repetitions)", ""]
    totals = _total_counts(report)
    lines += [f"- `{key}`: {value}" for key, value in totals.items()] or ["- none"]
    lines += ["", "## Memory", "", *_memory_lines(report["memory"]), ""]
    return "\n".join(lines)


def _comparison(reports: Sequence[Mapping[str, Any]]) -> str:
    header = "| | " + " | ".join(str(r["label"]) for r in reports) + " |"
    lines = [
        "# Benchmark comparison",
        "",
        header,
        "|---|" + "---:|" * len(reports),
        "| mode | " + " | ".join(_mode(r, short=True) for r in reports) + " |",
        "| throughput (records/s) | " + " | ".join(_fps(r) for r in reports) + " |",
        "| frames skipped (late) | "
        + " | ".join(str(_counted(r, "source.skipped")) for r in reports)
        + " |",
        "| dropped in queues | "
        + " | ".join(str(sum(rep["dropped"] for rep in r["repetitions"])) for r in reports)
        + " |",
    ]
    for key, title in _HEADLINE:
        for stat in ("p50", "p95"):
            cells = [
                f"{r['latency_s'][key][stat] * 1e3:.2f}" if key in r["latency_s"] else "-"
                for r in reports
            ]
            lines.append(f"| {title} {stat} (ms) | " + " | ".join(cells) + " |")
    lines.append(
        "| peak RSS (MiB) | "
        + " | ".join(_mib(r["memory"]["peak_rss_bytes"]) for r in reports)
        + " |"
    )
    lines.append(
        "| GPU memory peak (MiB) | "
        + " | ".join(
            f"{r['memory']['gpu']['memory_used_peak_mib']:.0f}" if r["memory"]["gpu"] else "-"
            for r in reports
        )
        + " |"
    )
    lines += [
        "",
        "| run | config | models | device(s) | power | commit |",
        "|---|---|---|---|---|---|",
    ]
    for r in reports:
        env = r["environment"]
        gpus = env.get("gpus") or []
        git = env.get("git") or {}
        commit = git.get("commit", "")[:10] + (" (dirty)" if git.get("dirty") else "")
        lines.append(
            f"| {r['label']} | `{r['config']['path']}` | {', '.join(r['model_ids'])} | "
            f"{env['cpu']}{'; ' + gpus[0]['name'] if gpus else ''} | {env['power_source']} | "
            f"{commit or '-'} |"
        )
    environments = {_fingerprint(r["environment"]) for r in reports}
    if len(environments) > 1:
        lines += ["", "> Note: the runs come from different machines or software versions."]
    return "\n".join(lines) + "\n"


def _environment_rows(env: Mapping[str, Any]) -> list[tuple[str, str]]:
    rows = [
        ("OS", env["os"]),
        ("CPU", f"{env['cpu']} ({env['cpu_count']} logical)"),
        ("Python", env["python"]),
        ("Packages", ", ".join(f"{k} {v}" for k, v in sorted(env["packages"].items()))),
    ]
    ort = env.get("onnxruntime")
    if ort:
        rows.append(("ONNX Runtime providers", ", ".join(ort["providers"])))
    for i, gpu in enumerate(env.get("gpus") or []):
        rows.append(
            (
                f"GPU {i}",
                f"{gpu['name']}, driver {gpu['driver_version']}, {gpu['memory.total']}, "
                f"power limit {gpu['power.limit']}, {gpu['pstate']}, "
                f"SM {gpu['clocks.sm']} / {gpu['clocks.max.sm']}, {gpu['temperature.gpu']} C",
            )
        )
    rows.append(("Power source", env["power_source"]))
    git = env.get("git")
    if git:
        rows.append(
            ("Commit", f"`{git['commit'][:12]}`" + (" (dirty tree)" if git["dirty"] else ""))
        )
    return rows


def _memory_lines(memory: Mapping[str, Any]) -> list[str]:
    lines = [f"- Peak process memory (RSS): {_mib(memory['peak_rss_bytes'])} MiB"]
    gpu = memory.get("gpu")
    if gpu:
        lines += [
            f"- GPU memory used (device-wide): {gpu['memory_used_first_mib']:.0f} MiB at start, "
            f"{gpu['memory_used_peak_mib']:.0f} MiB peak",
            f"- GPU power: {gpu['power_mean_w']:.1f} W mean, {gpu['power_max_w']:.1f} W max; "
            f"utilization {gpu['utilization_mean_pct']:.0f} %; "
            f"SM clock {gpu['clock_sm_mean_mhz']:.0f} MHz mean",
        ]
    else:
        lines.append("- GPU: not sampled")
    return lines


def _mode(report: Mapping[str, Any], *, short: bool = False) -> str:
    config = report["config"]
    queue = f"queue {config['queue_size']} {config['queue_policy']}"
    if config["realtime"]:
        return (
            f"real time, {queue}"
            if short
            else (
                f"real-time playback ({queue}): frames the pipeline is too slow for are skipped; "
                "end-to-end latency is what a live system would show; the source stage includes "
                "waiting for the next frame"
            )
        )
    return (
        f"saturated, {queue}"
        if short
        else (
            f"saturated ({queue}): the source delivers as fast as accepted; end-to-end latency "
            "includes queueing"
        )
    )


def _total_counts(report: Mapping[str, Any]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for rep in report["repetitions"]:
        for key, value in rep["counts"].items():
            totals[key] = totals.get(key, 0) + int(value)
    return dict(sorted(totals.items()))


def _counted(report: Mapping[str, Any], name: str) -> int:
    return sum(v for k, v in _total_counts(report).items() if k == name or k.startswith(name + "{"))


def _fps(report: Mapping[str, Any]) -> str:
    return f"{report['throughput_fps']['mean']:.2f}"


def _mib(value: int | None) -> str:
    return "-" if value is None else f"{value / 2**20:.0f}"


def _fingerprint(env: Mapping[str, Any]) -> str:
    gpus = env.get("gpus") or []
    return json.dumps(
        [env["os"], env["cpu"], env["packages"], [g.get("driver_version") for g in gpus]],
        sort_keys=True,
    )
