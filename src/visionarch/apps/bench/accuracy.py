"""Run a pipeline config over a COCO keypoints dataset and score it (M3 baseline, M4 evaluation)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from visionarch.apps.build import build_runner
from visionarch.apps.config.loader import load_config, with_source
from visionarch.modules.evaluation.coco import evaluate_records, load_coco_truth
from visionarch.shared.core.io import ResultRecord


class _Records:
    """Sink keeping every record (evaluation sets are small)."""

    def __init__(self) -> None:
        self.records: list[ResultRecord] = []

    def write(self, record: ResultRecord) -> None:
        self.records.append(record)

    def flush(self) -> None:
        """Nothing buffered."""

    def close(self) -> None:
        """Nothing to release."""


def evaluate_pipeline(
    config_path: str | Path,
    annotations: str | Path,
    *,
    output: str = "pose",
    limit: int | None = None,
    image_root: str | None = None,
) -> dict[str, Any]:
    """Accuracy of the pipeline's ``output`` keypoints on the images of ``annotations``.

    The config's source is replaced by a ``coco_images`` source; everything else (model, guardrails,
    sinks) runs as configured, so the score is that of the deployed pipeline, guardrails included.

    Raises:
        ConfigError: If the config, the annotations, or the output kind is unusable.
    """
    source: dict[str, Any] = {"type": "coco_images", "annotations": str(annotations)}
    if limit is not None:
        source["limit"] = limit
    if image_root is not None:
        source["image_root"] = image_root
    config = with_source(load_config(config_path), source)
    collector = _Records()
    build_runner(config, extra_sinks=[collector]).run()
    truth = load_coco_truth(annotations)
    if limit is not None:
        truth = dict(sorted(truth.items())[:limit])
    report = evaluate_records(collector.records, truth, output=output)
    report["config"] = Path(config_path).as_posix()
    report["annotations"] = Path(annotations).as_posix()
    return report
