"""CSV caches for NEPSE frames (daily history, index levels, catalogues)."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

from tradingagents.dataflows.files import locked, replace_file

logger = logging.getLogger(__name__)


def read_frame(path: Path) -> pd.DataFrame | None:
    """The cached frame, or ``None`` when the file is missing or unreadable."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        logger.warning("Ignoring unreadable cache %s: %s", path.name, exc)
        return None
    if frame.empty:
        return None
    return frame


def write_frame(path: Path, frame: pd.DataFrame) -> None:
    """Replace the cache atomically, so a reader never sees half a file."""
    path = Path(path)
    replace_file(path, lambda temp: frame.to_csv(temp, index=False))


def age_seconds(path: Path) -> float | None:
    path = Path(path)
    if not path.exists():
        return None
    return max(0.0, time.time() - path.stat().st_mtime)


def merged(*frames: pd.DataFrame | None, keys: list[str]) -> pd.DataFrame | None:
    """Concatenate caches, newest row per key wins."""
    present = [frame for frame in frames if frame is not None and not frame.empty]
    if not present:
        return None
    combined = pd.concat(present, ignore_index=True)
    return combined.drop_duplicates(subset=keys, keep="last").sort_values(keys[0]).reset_index(drop=True)


__all__ = ["read_frame", "write_frame", "age_seconds", "merged", "locked"]
