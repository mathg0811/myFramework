"""Command-line entry point (the top of the dependency graph).

    visionarch run <config.yaml> [--max-observations N] [--json]
    visionarch models list | fetch NAME... [--force] | path NAME
    visionarch bench run <config.yaml> [--warmup N] [--repeat N] [--observations N] [--out DIR]
    visionarch bench compare REPORT.json... [--out FILE]
    visionarch bench failures <config.yaml> [--trials N] [--frames N] [--seed S] [--out DIR]
    visionarch eval compare REFERENCE.jsonl CANDIDATE.jsonl [--json] [--out FILE]
    visionarch eval coco <config.yaml> ANNOTATIONS.json [--output NAME] [--limit N] [--json]
    visionarch --version

Exit codes: 0 success, 2 configuration error (nothing ran), 1 any other framework error.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TextIO

from visionarch.adapters.io.sinks.jsonl import read_records
from visionarch.adapters.runtime.model_store import (
    ModelStore,
    Progress,
    available_manifests,
    load_manifest,
)
from visionarch.apps.bench import (
    BenchOptions,
    load_report,
    render_markdown,
    run_benchmark,
    write_report,
)
from visionarch.apps.bench.accuracy import evaluate_pipeline
from visionarch.apps.bench.failures import FailureOptions, failure_report, render_failure_report
from visionarch.apps.build import build_runner
from visionarch.apps.config.loader import load_config
from visionarch.apps.version import __version__
from visionarch.modules.evaluation.coco import render_coco_evaluation
from visionarch.modules.evaluation.compare import compare_runs, render_comparison
from visionarch.modules.pipeline.runner import RunSummary
from visionarch.shared.core.errors import ConfigError, VisionArchError

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CONFIG = 2


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="visionarch",
        description="Model-agnostic, low-latency edge vision inference framework.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command")
    run = commands.add_parser("run", help="run the pipeline described by a YAML config")
    run.add_argument("config", help="path to a pipeline config (YAML)")
    run.add_argument(
        "--max-observations",
        type=int,
        default=None,
        metavar="N",
        help="stop after N observations (overrides runner.max_observations)",
    )
    run.add_argument("--json", action="store_true", help="print the run summary as JSON")
    models = commands.add_parser("models", help="list, fetch, or locate models in the local store")
    actions = models.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="known models and whether they are fetched")
    fetch = actions.add_parser("fetch", help="download and verify models")
    fetch.add_argument("names", nargs="+", metavar="NAME")
    fetch.add_argument("--force", action="store_true", help="download again even if present")
    locate = actions.add_parser("path", help="print the verified path of a fetched model")
    locate.add_argument("name", metavar="NAME")
    bench = commands.add_parser("bench", help="measure latency, throughput, and memory")
    bench_actions = bench.add_subparsers(dest="action", required=True)
    measure = bench_actions.add_parser("run", help="benchmark a pipeline config")
    measure.add_argument("config", help="path to a pipeline config (YAML)")
    measure.add_argument("--warmup", type=int, default=10, metavar="N", help="excluded samples")
    measure.add_argument("--repeat", type=int, default=3, metavar="N", help="repetitions")
    measure.add_argument(
        "--observations", type=int, default=None, metavar="N", help="observations per repetition"
    )
    measure.add_argument("--label", default="", help="run name (default: config file name)")
    measure.add_argument(
        "--out", default="outputs/bench", metavar="DIR", help="report directory (JSON + Markdown)"
    )
    measure.add_argument(
        "--no-gpu-monitor", action="store_true", help="do not sample the GPU with nvidia-smi"
    )
    compare = bench_actions.add_parser("compare", help="compare benchmark reports (Markdown)")
    compare.add_argument("reports", nargs="+", metavar="REPORT", help="JSON reports")
    compare.add_argument("--out", default=None, metavar="FILE", help="write Markdown to FILE")
    inject = bench_actions.add_parser(
        "failures", help="detection and false-alarm rates of a config's guardrails"
    )
    inject.add_argument("config", help="pipeline config whose guardrails are measured")
    inject.add_argument("--trials", type=int, default=200)
    inject.add_argument("--frames", type=int, default=12)
    inject.add_argument("--noise", type=float, default=0.005, help="keypoint noise x height")
    inject.add_argument("--seed", type=int, default=0)
    inject.add_argument("--out", default="outputs/bench", metavar="DIR")
    evaluate = commands.add_parser("eval", help="evaluate and compare results")
    eval_actions = evaluate.add_subparsers(dest="action", required=True)
    agree = eval_actions.add_parser(
        "compare", help="agreement of a candidate run with a reference run (JSON lines)"
    )
    agree.add_argument("reference", help="results of the reference run (JSON lines)")
    agree.add_argument("candidate", help="results of the candidate run (JSON lines)")
    agree.add_argument("--json", action="store_true", help="print the comparison as JSON")
    agree.add_argument("--out", default=None, metavar="FILE", help="also write it to FILE")
    score = eval_actions.add_parser(
        "coco", help="keypoint accuracy of a pipeline on a COCO keypoints dataset"
    )
    score.add_argument("config", help="pipeline config (its source is replaced)")
    score.add_argument("annotations", help="COCO keypoints JSON (local path or data://)")
    score.add_argument("--output", default="pose", help="keypoint output of the pipeline")
    score.add_argument("--image-root", default=None, help="directory of the image file names")
    score.add_argument("--limit", type=int, default=None, help="evaluate the first N images")
    score.add_argument("--json", action="store_true", help="print the report as JSON")
    score.add_argument("--out", default=None, metavar="FILE", help="also write it to FILE")
    return parser


def format_summary(summary: RunSummary) -> str:
    """Human-readable run summary."""
    lines = [
        f"observations  {summary.observations}   records {summary.records}   "
        f"dropped {summary.dropped}   source errors {summary.source_errors}",
        "verdicts      "
        + (", ".join(f"{k} {v}" for k, v in sorted(summary.verdicts.items())) or "-"),
        "fallbacks     "
        + (", ".join(f"{k} {v}" for k, v in sorted(summary.fallbacks.items())) or "-"),
        f"wall time     {summary.wall_time_s:.3f} s",
        "latency (ms)  stage        p50       p95       max",
    ]
    for stage, stats in summary.stage_latency_s.items():
        lines.append(
            f"              {stage:<8} {stats['p50'] * 1e3:9.3f} {stats['p95'] * 1e3:9.3f} "
            f"{stats['max'] * 1e3:9.3f}"
        )
    return "\n".join(lines)


def _run(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    try:
        config = load_config(args.config)
        limit = args.max_observations or config.runner.max_observations
        summary = build_runner(config).run(limit)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=err)
        return EXIT_CONFIG
    except VisionArchError as exc:
        print(f"{type(exc).__name__}: {exc}", file=err)
        return EXIT_ERROR
    if args.json:
        print(json.dumps(asdict(summary), indent=2, sort_keys=True), file=out)
    else:
        print(f"visionarch {__version__} — {args.config}", file=out)
        print(format_summary(summary), file=out)
    return EXIT_OK


def _models(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    store = ModelStore()
    try:
        if args.action == "list":
            print(f"store: {store.root}", file=out)
            for name, manifest in sorted(available_manifests().items()):
                fetched = all(store.path(manifest, f).is_file() for f in manifest.files)
                state = "fetched" if fetched else "missing"
                print(f"  {name:<16} {manifest.task:<10} {state:<8} {manifest.license}", file=out)
        elif args.action == "fetch":
            for name in args.names:
                manifest = load_manifest(name)
                for notice in store.fetch(manifest, force=args.force, progress=_progress(err)):
                    print(f"note: {notice}", file=err)
                print(f"{name}: {store.resolve(manifest)}", file=out)
        else:
            print(store.resolve(load_manifest(args.name)), file=out)
    except ConfigError as exc:
        print(f"error: {exc}", file=err)
        return EXIT_CONFIG
    return EXIT_OK


def _bench(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    try:
        if args.action == "run":
            options = BenchOptions(
                warmup=args.warmup,
                repeat=args.repeat,
                observations=args.observations,
                gpu_monitor=not args.no_gpu_monitor,
                label=args.label,
            )
            report = run_benchmark(args.config, options)
            json_path, md_path = write_report(report, args.out)
            print(render_markdown([report]), file=out)
            print(f"report: {json_path}\n        {md_path}", file=err)
        elif args.action == "failures":
            suite = FailureOptions(
                trials=args.trials, frames=args.frames, noise=args.noise, seed=args.seed
            )
            report = failure_report(args.config, suite)
            out_dir = Path(args.out)
            out_dir.mkdir(parents=True, exist_ok=True)
            stem = f"failures-{Path(args.config).stem}"
            (out_dir / f"{stem}.json").write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            text = render_failure_report(report)
            (out_dir / f"{stem}.md").write_text(text, encoding="utf-8")
            print(text, file=out)
        else:
            text = render_markdown([load_report(path) for path in args.reports])
            if args.out:
                Path(args.out).write_text(text, encoding="utf-8")
                print(f"comparison: {args.out}", file=err)
            else:
                print(text, file=out)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=err)
        return EXIT_CONFIG
    except VisionArchError as exc:
        print(f"{type(exc).__name__}: {exc}", file=err)
        return EXIT_ERROR
    return EXIT_OK


def _eval(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    try:
        if args.action == "coco":
            report = evaluate_pipeline(
                args.config,
                args.annotations,
                output=args.output,
                limit=args.limit,
                image_root=args.image_root,
            )
            markdown = render_coco_evaluation(
                report, annotations=args.annotations, config=args.config
            )
        else:
            report = compare_runs(read_records(args.reference), read_records(args.candidate))
            markdown = render_comparison(report, reference=args.reference, candidate=args.candidate)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=err)
        return EXIT_CONFIG
    except VisionArchError as exc:
        print(f"{type(exc).__name__}: {exc}", file=err)
        return EXIT_ERROR
    text = json.dumps(report, indent=2, sort_keys=True) if args.json else markdown
    print(text, file=out)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return EXIT_OK


def _progress(err: TextIO) -> Progress:
    last: dict[str, int] = {}

    def report(label: str, done: int, total: int | None) -> None:
        step = done >> 23  # report every 8 MiB
        if last.get(label) != step or (total is not None and done == total):
            last[label] = step
            size = f"/{total / 1e6:.1f}" if total else ""
            print(f"  {label}: {done / 1e6:.1f}{size} MB", file=err)

    return report


def tolerant(stream: TextIO) -> TextIO:
    """Let ``stream`` replace characters its encoding lacks instead of raising.

    A console or pipe on a Korean-locale Windows encodes as cp949, which has no "—"; output must
    never crash a finished run (D-001).
    """
    reconfigure = getattr(stream, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(errors="replace")
    return stream


def main(
    argv: Sequence[str] | None = None, *, out: TextIO | None = None, err: TextIO | None = None
) -> int:
    """Run the CLI and return a process exit code."""
    out = out or tolerant(sys.stdout)
    err = err or tolerant(sys.stderr)
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return _run(args, out, err)
    if args.command == "models":
        return _models(args, out, err)
    if args.command == "bench":
        return _bench(args, out, err)
    if args.command == "eval":
        return _eval(args, out, err)
    parser.print_help(out)
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
