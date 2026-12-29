"""Replay ``flight_phases`` over recorded poses and tracks and list the detected flights (#89).

Usage:
    uv run python projects/volleyball_pose/scripts/replay_flights.py RUN.jsonl [--fps 60]
        [--stature 1.79] [--setting key=value ...]

RUN.jsonl is the JSON-lines output of a pipeline run with ``pose`` and ``tracks`` outputs (e.g.
``configs/track_pose_cuda.yaml``). No ground truth is used: the table shows the two independent
height estimates (flight time and the gravity-scaled CoM rise) and the gravity scale against the
stature prior, so their agreement can be read per flight.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from visionarch.adapters.telemetry.memory import InMemoryMetrics
from visionarch.apps.testing import image_observation
from visionarch.modules.analysis.flight import FlightPhases
from visionarch.shared.core import AnalysisInput, Event, EventsResult, result_from_dict

PLAUSIBLE_SCALE = 0.3  # gravity scale within ±30 % of the stature scale
PLAUSIBLE_RESIDUAL_PX = 5.0  # CoM follows the parabola


def plausible(event: Event) -> bool:
    """Both independent checks pass: scale agreement and a clean ballistic fit."""
    v = event.values
    return (
        abs(v["scale_gravity_over_stature"] - 1) <= PLAUSIBLE_SCALE
        and v["fit_residual_px"] <= PLAUSIBLE_RESIDUAL_PX
    )


def _value(text: str) -> float | bool:
    return text.lower() == "true" if text.lower() in ("true", "false") else float(text)


def main() -> None:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", help="JSON-lines output with 'pose' and 'tracks' outputs")
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--stature", type=float, default=1.79)
    parser.add_argument("--setting", nargs="*", default=[], help="FlightPhases key=value")
    args = parser.parse_args()
    settings = {k: _value(v) for k, v in (s.split("=", 1) for s in args.setting)}
    metrics = InMemoryMetrics()
    analyzer = FlightPhases(stature_m=args.stature, metrics=metrics, **settings)  # type: ignore[arg-type]
    events: list[Event] = []
    lines = Path(args.run).read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        record = json.loads(line)
        predictions = {k: result_from_dict(record["predictions"][k]) for k in ("pose", "tracks")}
        observation = image_observation(int(record["obs_id"]), fps=args.fps, height=2, width=2)
        item = AnalysisInput(
            observation=observation, predictions=predictions, final=index == len(lines) - 1
        )
        out = analyzer.update(item)["flights"]
        assert isinstance(out, EventsResult)
        events.extend(out.events)
    rejected = Counter(
        s.tags.get("reason", "?") for s in metrics.samples if s.name == "analysis.flights.rejected"
    )
    print(f"flights: {len(events)}; rejected: {dict(rejected)}\n")
    print(
        "| track | take-off (s, frame) | T (s) | h = gT²/8 (m) | CoM rise (m, gravity) "
        "| foot rise (m, gravity) | gravity / stature scale | fit residual (px) | plausible |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
    for e in events:
        v = e.values
        start = e.t_start.t_ns / 1e9
        print(
            f"| {e.track_id} | {start:.2f} ({round(start * args.fps)}) | {v['flight_time_s']:.3f} "
            f"| {v['height_flight_time_m']:.3f} | {v['com_rise_gravity_m']:.3f} "
            f"| {v['foot_rise_gravity_m']:.3f} | {v['scale_gravity_over_stature']:.2f} "
            f"| {v['fit_residual_px']:.1f} | {'yes' if plausible(e) else '**no**'} |"
        )
    good = [e for e in events if plausible(e)]
    if good:
        h_t = np.array([e.values["height_flight_time_m"] for e in good])
        h_c = np.array([e.values["com_rise_gravity_m"] for e in good])
        ratio = np.array([e.values["scale_gravity_over_stature"] for e in good])
        print(
            f"\nplausible: {len(good)} of {len(events)}; among them median gravity/stature scale "
            f"{np.median(ratio):.2f}, median |h_T - h_CoM| {np.median(np.abs(h_t - h_c)):.3f} m, "
            f"max {np.max(np.abs(h_t - h_c)):.3f} m"
        )


if __name__ == "__main__":
    main()
