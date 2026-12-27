"""Benchmark harness: repeatable latency, throughput, and memory measurements of a pipeline config.

``bench`` sits between the CLI and the pipeline (ARCHITECTURE §2): it builds runners from configs,
measures them, and writes versioned reports (DP-9) that stay comparable across runs and machines.
"""

from visionarch.apps.bench.harness import BenchOptions, run_benchmark
from visionarch.apps.bench.report import (
    REPORT_KIND,
    REPORT_SCHEMA_VERSION,
    load_report,
    render_markdown,
    write_report,
)

__all__ = [
    "REPORT_KIND",
    "REPORT_SCHEMA_VERSION",
    "BenchOptions",
    "load_report",
    "render_markdown",
    "run_benchmark",
    "write_report",
]
