from __future__ import annotations

from pathlib import Path


def ensure_dirs(paths: list[Path]) -> None:
    """Create a list of directories if they do not exist."""
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)

