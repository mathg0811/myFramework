"""``visionarch-data``: command line of the data engine.

    visionarch-data ingest --manifest FILE --project NAME --tier A|B --source S --license L
                           --consent yes|no|not_required --prefix P [--license-notes T] FILES...
    visionarch-data verify --manifest FILE
    visionarch-data curate --manifest FILE --annotations SET.json... --name N --version V
                           --out DATASET.yaml --merged MERGED.json [--previous DATASET.yaml]
                           [--eval-clips ID,...] [--eval-fraction F] [--val-fraction F] [--seed S]
                           [--unfreeze]
    visionarch-data export --dataset DATASET.yaml --manifest FILE --merged MERGED.json --out DIR
    visionarch-data pseudo-label --config TEACHER.yaml --manifest FILE --name N --out SET.json
                                 --signals SIGNALS.json [--clips ID,...] [--output pose]
                                 [--visible-threshold T] [--stride S]
    visionarch-data review-select --signals SIGNALS.json --name N --out QUEUE.json [--budget B]
                                  [--per-clip P] [--min-gap G]
    visionarch-data label --clip FILE [--labels OUT.json] [--venue VENUE.yaml] [--port P]
                          [--no-browser]
    visionarch-data calibrate --labels CLIP.labels.json --venue VENUE.yaml [--out CAMERA.json]
                              [--click-px C]

Media paths must be under ``$VISIONARCH_DATA`` (DATA_POLICY §2). Exit codes: 0 success, 1 problems
found by ``verify``, 2 configuration or input error.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import webbrowser
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from visionarch.adapters.io.data_paths import DATA_ENV
from visionarch.shared.core.errors import ConfigError, ContractViolation
from visionarch_data.calibrate import calibrate_from_labels
from visionarch_data.contracts.events import EventLabels
from visionarch_data.curate import SplitPolicy, curate
from visionarch_data.export import export_coco
from visionarch_data.ingest import Provenance, ingest, verify
from visionarch_data.labeller import LabelSession, serve
from visionarch_data.manifest_io import (
    load_annotations,
    load_dataset,
    load_manifest,
    load_signals,
    load_venue,
    load_venue_point_names,
    save_annotations,
    save_dataset,
    save_manifest,
    save_queue,
    save_signals,
)
from visionarch_data.media import probe_media
from visionarch_data.pseudo_label import pseudo_label
from visionarch_data.review_select import SelectionPolicy, review_select

EXIT_OK, EXIT_PROBLEMS, EXIT_CONFIG = 0, 1, 2


def build_parser() -> argparse.ArgumentParser:
    """Argument parser."""
    parser = argparse.ArgumentParser(prog="visionarch-data", description="visionarch data engine")
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("ingest", help="register media files in a clip manifest")
    add.add_argument("--manifest", required=True, help="manifest YAML (created if missing)")
    add.add_argument("--project", required=True, help="project name, e.g. volleyball_pose")
    add.add_argument("--tier", required=True, choices=["A", "B"])
    add.add_argument("--source", required=True, help="URL, dataset name, or self-recorded")
    add.add_argument("--license", required=True, help="SPDX identifier or license name")
    add.add_argument("--license-notes", default="", help="attribution, academic-only terms, ...")
    add.add_argument("--consent", required=True, choices=["yes", "no", "not_required"])
    add.add_argument("--prefix", required=True, help="id prefix, e.g. volley-a")
    add.add_argument("files", nargs="+", type=Path, help="media files under $VISIONARCH_DATA")
    check = commands.add_parser(
        "verify", help="check that registered files exist and are unchanged"
    )
    check.add_argument("--manifest", required=True)
    build = commands.add_parser("curate", help="merge annotations into a dataset version")
    build.add_argument("--manifest", required=True)
    build.add_argument(
        "--annotations", required=True, nargs="+", help="annotation sets, highest priority first"
    )
    build.add_argument("--name", required=True, help="dataset name, e.g. volleyball-pose")
    build.add_argument("--version", required=True, type=int)
    build.add_argument("--out", required=True, help="dataset version YAML (commit it)")
    build.add_argument("--merged", required=True, help="merged annotations JSON (data root)")
    build.add_argument("--previous", default=None, help="previous version: freezes the eval split")
    build.add_argument("--eval-clips", default="", help="comma-separated eval clip ids")
    build.add_argument("--eval-fraction", type=float, default=0.2)
    build.add_argument("--val-fraction", type=float, default=0.1)
    build.add_argument("--seed", type=int, default=0)
    build.add_argument("--unfreeze", action="store_true", help="accept a new eval baseline")
    coco = commands.add_parser("export", help="write COCO keypoints files and frame images")
    coco.add_argument("--dataset", required=True)
    coco.add_argument("--manifest", required=True)
    coco.add_argument("--merged", required=True)
    coco.add_argument("--out", required=True, type=Path, help="output directory (data root)")
    teach = commands.add_parser("pseudo-label", help="label clips with a teacher pipeline")
    teach.add_argument("--config", required=True, help="teacher pipeline config")
    teach.add_argument("--manifest", required=True)
    teach.add_argument("--clips", default="", help="comma-separated clip ids (default: all)")
    teach.add_argument("--name", required=True, help="annotation set name")
    teach.add_argument("--out", required=True, help="annotation set JSON (data root)")
    teach.add_argument("--signals", required=True, help="frame signals JSON (data root)")
    teach.add_argument("--output", default="pose", help="keypoint output of the pipeline")
    teach.add_argument("--visible-threshold", type=float, default=0.3)
    teach.add_argument("--stride", type=int, default=1, help="label every N-th frame")
    pick = commands.add_parser("review-select", help="choose frames for human correction")
    pick.add_argument("--signals", required=True)
    pick.add_argument("--name", required=True)
    pick.add_argument("--out", required=True, help="review queue JSON")
    pick.add_argument("--budget", type=int, default=200)
    pick.add_argument("--per-clip", type=int, default=50)
    pick.add_argument("--min-gap", type=int, default=5)
    label = commands.add_parser("label", help="mark events and court points in a local web page")
    label.add_argument("--clip", required=True, type=Path, help="video file under $VISIONARCH_DATA")
    label.add_argument("--labels", type=Path, default=None, help="default: <clip>.labels.json")
    label.add_argument("--venue", default=None, help="venue profile YAML (court point names)")
    label.add_argument("--port", type=int, default=8765)
    label.add_argument("--no-browser", action="store_true", help="do not open a browser")

    cal = commands.add_parser(
        "calibrate", help="camera from labelled court points (writes flight_phases camera_file)"
    )
    cal.add_argument("--labels", required=True, type=Path, help="<clip>.labels.json")
    cal.add_argument("--venue", required=True, type=Path, help="venue profile YAML")
    cal.add_argument("--out", type=Path, default=None, help="default: <clip>.camera.json")
    cal.add_argument("--click-px", type=float, default=2.0, help="expected click error")
    return parser


def main(
    argv: Sequence[str] | None = None, *, out: TextIO | None = None, err: TextIO | None = None
) -> int:
    """Run the CLI and return an exit code."""
    out, err = out or sys.stdout, err or sys.stderr
    args = build_parser().parse_args(argv)
    try:
        root = _data_root()
        if args.command == "ingest":
            manifest = load_manifest(args.manifest, project=args.project)
            provenance = Provenance(
                tier=args.tier,
                source=args.source,
                license=args.license,
                license_notes=args.license_notes,
                consent=args.consent,
                id_prefix=args.prefix,
            )
            result = ingest(args.files, manifest, provenance, data_root=root)
            save_manifest(args.manifest, result.manifest)
            for entry in result.added:
                print(f"added      {entry.id}  {entry.path}", file=out)
            for entry in result.unchanged:
                print(f"registered {entry.id}  {entry.path}", file=out)
            return EXIT_OK
        if args.command == "curate":
            return _curate(args, out)
        if args.command == "label":
            return _label(args, root, out)
        if args.command == "calibrate":
            return _calibrate(args, out)
        if args.command == "pseudo-label":
            manifest = load_manifest(args.manifest)
            wanted = [c for c in args.clips.split(",") if c]
            clips = [manifest.by_id(c) for c in wanted] if wanted else list(manifest.clips)
            run = pseudo_label(
                args.config,
                clips,
                name=args.name,
                output=args.output,
                visible_threshold=args.visible_threshold,
                stride=args.stride,
            )
            save_annotations(args.out, run.annotations)
            save_signals(args.signals, run.signals)
            print(
                f"{len(run.annotations.frames)} frames labelled in {len(clips)} clip(s)", file=out
            )
            return EXIT_OK
        if args.command == "review-select":
            policy = SelectionPolicy(
                budget=args.budget, per_clip=args.per_clip, min_gap=args.min_gap
            )
            queue = review_select(load_signals(args.signals), policy, name=args.name)
            save_queue(args.out, queue)
            for item in queue.items[:10]:
                reasons = "; ".join(item.reasons)
                print(f"{item.priority:5.2f}  {item.clip_id}#{item.frame}  {reasons}", file=out)
            print(f"{len(queue.items)} frame(s) queued", file=out)
            return EXIT_OK
        if args.command == "export":
            written = export_coco(
                load_dataset(args.dataset),
                load_annotations(args.merged),
                load_manifest(args.manifest),
                data_root=root,
                out_dir=args.out,
            )
            for split, path in written.items():
                print(f"{split:<6} {path}", file=out)
            return EXIT_OK
        problems = verify(load_manifest(args.manifest), data_root=root)
    except (ConfigError, ContractViolation) as exc:
        print(f"error: {exc}", file=err)
        return EXIT_CONFIG
    for problem in problems:
        print(problem, file=out)
    print(f"{len(problems)} problem(s)", file=out)
    return EXIT_PROBLEMS if problems else EXIT_OK


def _curate(args: argparse.Namespace, out: TextIO) -> int:
    sets = [load_annotations(path) for path in args.annotations]
    result = curate(
        load_manifest(args.manifest),
        sets,
        name=args.name,
        version=args.version,
        policy=SplitPolicy(
            eval_clips=tuple(c for c in args.eval_clips.split(",") if c),
            eval_fraction=args.eval_fraction,
            val_fraction=args.val_fraction,
            seed=args.seed,
        ),
        previous=load_dataset(args.previous) if args.previous else None,
        unfreeze=args.unfreeze,
    )
    save_dataset(args.out, result.version)
    save_annotations(args.merged, result.merged)
    for split, count in result.version.frames.items():
        clips = len(result.version.clips(split))
        print(f"{split:<6} {clips:>4} clips {count:>6} frames", file=out)
    return EXIT_OK


def _label(args: argparse.Namespace, root: Path, out: TextIO) -> int:
    clip = args.clip.resolve()
    try:
        clip_name = clip.relative_to(root.resolve()).as_posix()
    except ValueError:
        raise ConfigError(f"{clip} is not under the data root {root} (DATA_POLICY §2)") from None
    venue, names = load_venue_point_names(args.venue) if args.venue else ("", ())
    media = probe_media(clip)
    session = LabelSession(
        clip_path=clip,
        clip_name=clip_name,
        labels_path=args.labels or clip.with_name(clip.name + ".labels.json"),
        fps=media.fps,
        frames=media.frames,
        width=media.width,
        height=media.height,
        venue=venue,
        court_points=names,
    )
    session.load()  # fail now, not in the page, if existing labels belong to another clip
    server = serve(session, port=args.port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"labelling {clip_name} at {url} -> {session.labels_path} (Ctrl+C to stop)", file=out)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return EXIT_OK


def _calibrate(args: argparse.Namespace, out: TextIO) -> int:
    labels = EventLabels.from_dict(json.loads(args.labels.read_text(encoding="utf-8")))
    venue, references = load_venue(args.venue)
    result = calibrate_from_labels(labels, references, click_px=args.click_px)
    target = args.out or args.labels.with_name(
        args.labels.name.removesuffix(".labels.json") + ".camera.json"
    )
    report = result.to_dict(clip=labels.clip, venue=venue)
    target.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for ref in report["references"]:
        mark = "  OUTLIER" if ref["outlier"] else ""
        print(
            f"{ref['name']:<20} {ref['residual_px']:6.2f} px  "
            f"({ref['normalized']:.1f} x expected){mark}",
            file=out,
        )
    camera = result.calibration.camera
    print(
        f"rms {report['rms_px']:.2f} px, focal {camera.focal_px:.0f} px, camera at "
        f"{', '.join(f'{v:.2f}' for v in camera.position)} m -> {target}",
        file=out,
    )
    return EXIT_OK


def _data_root() -> Path:
    root = os.environ.get(DATA_ENV)
    if not root:
        raise ConfigError(f"set {DATA_ENV} to the data root (docs/DATA_POLICY.md §2)")
    return Path(root)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
