"""``data://`` paths: media addressed relative to the data root, never stored in the repository.

The data root is ``$VISIONARCH_DATA`` (DATA_POLICY §2). Configs that name ``data://<project>/...``
work unchanged on every machine and survive a clean checkout (e.g. on the GPU runner).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from visionarch.shared.core.errors import ConfigError

DATA_ENV = "VISIONARCH_DATA"
DATA_SCHEME = "data://"


def resolve_data_path(path: str, environ: Mapping[str, str] = os.environ) -> Path:
    """Map ``data://<relative path>`` into ``$VISIONARCH_DATA``; return other paths unchanged.

    Raises:
        ConfigError: If ``VISIONARCH_DATA`` is unset or the path leaves the data root.
    """
    if not path.startswith(DATA_SCHEME):
        return Path(path)
    relative = PurePosixPath(path[len(DATA_SCHEME) :])
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ConfigError(
            f"{path!r}: a data:// path must be relative and stay inside the data root"
        )
    root = environ.get(DATA_ENV)
    if not root:
        raise ConfigError(f"{path!r} needs the data root: set {DATA_ENV} (docs/DATA_POLICY.md §2)")
    return Path(root).joinpath(*relative.parts)
