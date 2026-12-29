"""Build a dataset version from a clip manifest and annotation sets (ADR-0001 ``curate``).

- **Merge**: for every frame, the first annotation set (in priority order) that annotates it wins;
  human sets come before teacher sets by default.
- **Splits** are per clip and deterministic: a clip's position comes from a hash of the seed and its
  id, so adding clips never moves existing ones, and frames of one clip never span two splits.
- **Frozen eval**: once a version exists, its eval clips and their annotations may change only with
  ``unfreeze`` — otherwise results of different versions would not be comparable (M3).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

from visionarch.shared.core.errors import ConfigError
from visionarch_data.contracts import (
    SPLITS,
    AnnotationSet,
    ClipManifest,
    DatasetVersion,
    FrameAnnotation,
    Split,
)
from visionarch_data.contracts.annotations import frames_sha256


@dataclass(frozen=True, kw_only=True)
class SplitPolicy:
    """How clips are assigned to splits.

    Attributes:
        eval_clips: Explicit eval clips (first version only; later versions inherit them).
        eval_fraction: Share of clips drawn into eval when ``eval_clips`` is empty.
        val_fraction: Share of the remaining clips drawn into val.
        seed: Seed of the per-clip hash.
    """

    eval_clips: tuple[str, ...] = ()
    eval_fraction: float = 0.2
    val_fraction: float = 0.1
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.eval_fraction < 1 or not 0 <= self.val_fraction < 1:
            raise ConfigError("split fractions must be in [0, 1)")
        if self.eval_fraction + self.val_fraction >= 1:
            raise ConfigError("eval and val fractions leave no training clips")


@dataclass(frozen=True)
class CurateResult:
    """The dataset version and the merged annotations it describes."""

    version: DatasetVersion
    merged: AnnotationSet


def curate(
    manifest: ClipManifest,
    sets: Sequence[AnnotationSet],
    *,
    name: str,
    version: int,
    policy: SplitPolicy = SplitPolicy(),
    previous: DatasetVersion | None = None,
    unfreeze: bool = False,
) -> CurateResult:
    """Merge, split, and hash; see the module docstring for the rules.

    Raises:
        ConfigError: If inputs disagree (unknown clips, mixed skeletons), no clip lands in eval, or
            the frozen eval split would change without ``unfreeze``.
    """
    if not sets:
        raise ConfigError("curate needs at least one annotation set")
    frames = merge(sets)
    if not frames:
        raise ConfigError("the annotation sets contain no frames")
    skeletons = {f.skeleton for f in frames}
    if len(skeletons) != 1:
        raise ConfigError(f"annotation sets mix skeletons {sorted(skeletons)}")
    known = {c.id: c for c in manifest.clips}
    clip_ids = sorted({f.clip_id for f in frames})
    unknown = [c for c in clip_ids if c not in known]
    if unknown:
        raise ConfigError(f"annotations refer to clips missing from the manifest: {unknown}")
    if previous is not None and version <= previous.version:
        raise ConfigError(f"version {version} must be greater than {previous.version}")
    splits = assign_splits(clip_ids, policy, previous, unfreeze=unfreeze)
    by_split: dict[Split, list[FrameAnnotation]] = {s: [] for s in SPLITS}
    for frame in frames:
        by_split[splits[frame.clip_id]].append(frame)
    dataset = DatasetVersion(
        name=name,
        version=version,
        project=manifest.project,
        skeleton=skeletons.pop(),
        splits=splits,
        clips_sha256={c: known[c].sha256 for c in clip_ids},
        sources={s.name: s.content_sha256() for s in sets},
        frames={s: len(by_split[s]) for s in SPLITS},
        split_sha256={s: frames_sha256(by_split[s]) for s in SPLITS},
    )
    if previous is not None and not unfreeze:
        _check_frozen(previous, dataset)
    merged = AnnotationSet(name=f"{name}-v{version}", source="merged", frames=tuple(frames))
    return CurateResult(dataset, merged)


def merge(sets: Sequence[AnnotationSet]) -> list[FrameAnnotation]:
    """Union of the sets' frames; for a frame annotated twice the earlier set wins."""
    chosen: dict[tuple[str, int], FrameAnnotation] = {}
    for annotation_set in sets:
        for frame in annotation_set.frames:
            chosen.setdefault(frame.key, frame)
    return [chosen[key] for key in sorted(chosen)]


def assign_splits(
    clip_ids: Sequence[str],
    policy: SplitPolicy,
    previous: DatasetVersion | None,
    *,
    unfreeze: bool = False,
) -> dict[str, Split]:
    """Deterministic per-clip splits; clips of ``previous`` keep theirs.

    Raises:
        ConfigError: If explicit eval clips are unknown or conflict with a previous version, or
            if no clip ends up in eval.
    """
    splits: dict[str, Split] = {}
    if previous is not None:
        if policy.eval_clips and set(policy.eval_clips) != set(previous.clips("eval")):
            raise ConfigError("the eval clips are frozen by the previous version")
        dropped = sorted(set(previous.clips("eval")) - set(clip_ids))
        if dropped and not unfreeze:
            raise ConfigError(
                f"the eval clips changed: {dropped} have no annotations in this version; pass "
                "unfreeze to start a new evaluation baseline"
            )
        splits.update({c: s for c, s in previous.splits.items() if c in clip_ids})
    elif policy.eval_clips:
        missing = sorted(set(policy.eval_clips) - set(clip_ids))
        if missing:
            raise ConfigError(f"eval clips without annotations: {missing}")
        splits.update(dict.fromkeys(policy.eval_clips, "eval"))
    for clip in clip_ids:
        if clip in splits:
            continue
        u = _unit(policy.seed, clip)
        eval_share = policy.eval_fraction if previous is None and not policy.eval_clips else 0.0
        if u < eval_share:
            splits[clip] = "eval"
        elif u < eval_share + policy.val_fraction:
            splits[clip] = "val"
        else:
            splits[clip] = "train"
    if "eval" not in splits.values():
        raise ConfigError(
            "no clip landed in eval; name eval clips explicitly (--eval-clips) or add clips"
        )
    return splits


def _unit(seed: int, clip_id: str) -> float:
    digest = hashlib.sha256(f"{seed}:{clip_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _check_frozen(previous: DatasetVersion, current: DatasetVersion) -> None:
    eval_clips = previous.clips("eval")
    if current.clips("eval") != eval_clips:
        raise ConfigError(
            "the eval clips changed; pass unfreeze to start a new evaluation baseline"
        )
    changed_media = [
        c for c in eval_clips if current.clips_sha256.get(c) != previous.clips_sha256.get(c)
    ]
    if changed_media:
        raise ConfigError(f"eval clip media changed: {changed_media}")
    if current.split_sha256.get("eval") != previous.split_sha256.get("eval"):
        raise ConfigError(
            "the eval annotations changed since the previous version; pass unfreeze to accept "
            "a new evaluation baseline (results stop being comparable with earlier versions)"
        )
