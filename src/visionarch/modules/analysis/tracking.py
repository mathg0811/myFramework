"""Multi-object tracking by box overlap with a constant-velocity prediction (SORT-like, ADR-0002).

Each track predicts where its box will be at the new observation time, then predicted and observed
boxes are matched greedily by intersection over union. The prediction is what makes fast motion
(an approach run, a jump) still overlap; the time step comes from timestamps, never from frame
counts (P3), so dropped frames do not break tracks.

Only confident boxes start a track (``new_track_score``); a low-score box may continue an existing
track but never starts one. On real footage most spurious tracks come from detections that flicker
around the score threshold (partly occluded players at the net, people off court) — the
ByteTrack idea, without its second matching pass.

Known limit (FM-PE-10): two players crossing with similar boxes can swap identities. Appearance
features (ReID) or a global assignment are later upgrades behind the same ``Analyzer`` contract.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from visionarch.shared.core.analysis import ANALYZERS, AnalysisInput
from visionarch.shared.core.errors import ConfigError, ContractViolation
from visionarch.shared.core.metrics import NULL_METRICS, Metrics
from visionarch.shared.core.results import DetectionsResult, KeypointsResult, Result, TracksResult
from visionarch.shared.core.types import Timestamp
from visionarch.shared.ops.boxes import iou_matrix

_BOXED_KINDS = frozenset({"detections", "keypoints"})


@dataclass(kw_only=True)
class _Track:
    track_id: int
    box: NDArray[np.float64]
    velocity: NDArray[np.float64]  # box coordinates per second
    t: Timestamp
    hits: int = 1

    def predicted(self, t: Timestamp) -> NDArray[np.float64]:
        result: NDArray[np.float64] = self.box + self.velocity * t.seconds_since(self.t)
        return result


class IoUTracker:
    """Gives every box of one output a stable track id.

    Args:
        input: Named output to track (a ``keypoints`` or ``detections`` result).
        input_kind: Result kind of ``input``.
        output: Name of the produced ``tracks`` output.
        iou_threshold: Minimum overlap between a predicted and an observed box to match them.
        min_hits: Matches before a track is ``confirmed``.
        max_age_s: A track unseen for longer is dropped.
        velocity_smoothing: Weight of the newest velocity estimate, in ``(0, 1]``.
        class_id: Track only detections of this class (``detections`` input only); others get
            id ``-1``.
        new_track_score: Minimum box score to start a track; weaker boxes only continue tracks
            (and get id ``-1`` otherwise). ``0`` starts a track for every box.
        analyzer_id: Name in verdicts and errors.
        metrics: Injected metrics sink.
    """

    def __init__(
        self,
        *,
        input: str = "pose",
        input_kind: str = "keypoints",
        output: str = "tracks",
        iou_threshold: float = 0.2,
        min_hits: int = 3,
        max_age_s: float = 0.5,
        velocity_smoothing: float = 0.5,
        class_id: int | None = None,
        new_track_score: float = 0.0,
        analyzer_id: str = "iou_tracker",
        metrics: Metrics = NULL_METRICS,
    ) -> None:
        if input_kind not in _BOXED_KINDS:
            raise ConfigError(f"iou_tracker: input_kind must be one of {sorted(_BOXED_KINDS)}")
        if not 0.0 < iou_threshold < 1.0:
            raise ConfigError("iou_tracker: iou_threshold must lie in (0, 1)")
        if min_hits < 1 or max_age_s <= 0 or not 0.0 < velocity_smoothing <= 1.0:
            raise ConfigError("iou_tracker: need min_hits >= 1, max_age_s > 0, smoothing in (0, 1]")
        if not 0.0 <= new_track_score <= 1.0:
            raise ConfigError("iou_tracker: new_track_score must lie in [0, 1]")
        if class_id is not None and input_kind != "detections":
            raise ConfigError("iou_tracker: class_id applies to a detections input only")
        self.analyzer_id = analyzer_id
        self._input = input
        self._output = output
        self._inputs = MappingProxyType({input: input_kind})
        self._outputs = MappingProxyType({output: "tracks"})
        self._iou_threshold = iou_threshold
        self._min_hits = min_hits
        self._max_age_s = max_age_s
        self._alpha = velocity_smoothing
        self._class_id = class_id
        self._new_track_score = new_track_score
        self._metrics = metrics
        self._tracks: list[_Track] = []
        self._next_id = 0

    @property
    def inputs(self) -> Mapping[str, str]:
        """The tracked output and its kind."""
        return self._inputs

    @property
    def outputs(self) -> Mapping[str, str]:
        """One ``tracks`` output."""
        return self._outputs

    def update(self, item: AnalysisInput) -> Mapping[str, Result]:
        """Match this observation's boxes to the tracks; start tracks for unmatched boxes."""
        result = item.predictions[self._input]
        if not isinstance(result, DetectionsResult | KeypointsResult):
            raise ContractViolation(f"iou_tracker: {self._input!r} has no boxes ({result.kind})")
        boxes = np.asarray(result.boxes, np.float64).reshape(-1, 4)
        eligible = np.ones(len(boxes), np.bool_)
        if self._class_id is not None and isinstance(result, DetectionsResult):
            eligible = result.class_ids == self._class_id
        scores = result.scores if isinstance(result, DetectionsResult) else result.box_scores
        t = item.observation.t
        self._expire(t)
        ids = np.full(len(boxes), -1, np.int64)
        hits = np.zeros(len(boxes), np.int64)
        candidates = np.flatnonzero(eligible)
        matched_tracks: set[int] = set()
        if self._tracks and candidates.size:
            predicted = np.stack([track.predicted(t) for track in self._tracks])
            overlap = iou_matrix(predicted, boxes[candidates])
            # Greedy: best overlap first. Optimal assignment matters only for near-ties, which
            # are the identity-swap cases a box-only tracker cannot resolve anyway (FM-PE-10).
            for flat in np.argsort(overlap, axis=None)[::-1]:
                ti, ci = np.unravel_index(flat, overlap.shape)
                if overlap[ti, ci] < self._iou_threshold:
                    break
                row, col = int(ti), int(candidates[ci])
                if row in matched_tracks or ids[col] >= 0:
                    continue
                track = self._tracks[row]
                self._match(track, boxes[col], t)
                matched_tracks.add(row)
                ids[col], hits[col] = track.track_id, track.hits
        for index in candidates.tolist():
            if ids[index] < 0 and scores[index] >= self._new_track_score:
                track = _Track(track_id=self._next_id, box=boxes[index], velocity=np.zeros(4), t=t)
                self._next_id += 1
                self._tracks.append(track)
                ids[index], hits[index] = track.track_id, track.hits
                self._metrics.count("analysis.tracks.started", analyzer=self.analyzer_id)
        return {
            self._output: TracksResult(
                source_output=self._input,
                track_ids=ids,
                hits=hits,
                confirmed=(ids >= 0) & (hits >= self._min_hits),
            )
        }

    def _match(self, track: _Track, box: NDArray[np.float64], t: Timestamp) -> None:
        dt = t.seconds_since(track.t)
        if dt > 0:
            measured = (box - track.box) / dt
            track.velocity = self._alpha * measured + (1 - self._alpha) * track.velocity
        track.box, track.t = box, t
        track.hits += 1

    def _expire(self, t: Timestamp) -> None:
        alive = [track for track in self._tracks if t.seconds_since(track.t) <= self._max_age_s]
        lost = len(self._tracks) - len(alive)
        if lost:
            self._metrics.count("analysis.tracks.lost", lost, analyzer=self.analyzer_id)
        self._tracks = alive


ANALYZERS.add("iou_tracker", IoUTracker)
