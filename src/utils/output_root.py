"""Versioned output directory layout.

When ``project.versioned_outputs`` is true (default in ``thesis_full.yaml``),
results land in ``outputs/runs/<UTC-timestamp>_<git-sha7>/`` and a symlink
``outputs/latest`` points at the most recent run. This is the standard ML
research idiom and is the only sane way to keep historical experiments
without manually moving directories around.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path

from src.utils.provenance import git_short_sha

LOGGER = logging.getLogger(__name__)


def _git_short_sha(project_root: Path) -> str:
    return git_short_sha(project_root)


def resolve_output_root(project_root: Path, config: dict) -> Path:
    """Return the directory the pipeline should write into.

    Behaviour:
      * config.project.output_dir is the *base* directory.
      * If config.project.versioned_outputs is true, return base/runs/<ts>_<sha7>/.
      * Otherwise return the base directory itself.
    """
    base = project_root / config["project"]["output_dir"]
    versioned = bool(config.get("project", {}).get("versioned_outputs", False))
    if not versioned:
        return base
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    sha = _git_short_sha(project_root)
    out = base / "runs" / f"{ts}_{sha}"
    out.mkdir(parents=True, exist_ok=True)
    # Maintain "latest" symlink for convenience.
    latest = base / "latest"
    try:
        if latest.is_symlink() or latest.exists():
            latest.unlink()
        os.symlink(out, latest)
    except OSError as exc:
        # Symlinks can fail on some filesystems/OSes (e.g. Windows without
        # privilege). Warn — but also drop a plain-text pointer so there is
        # still a stable way to find the newest run.
        LOGGER.warning("Could not create 'latest' symlink (%s); writing latest_run.txt instead.", exc)
        try:
            (base / "latest_run.txt").write_text(str(out), encoding="utf-8")
        except OSError:
            pass
    return out
