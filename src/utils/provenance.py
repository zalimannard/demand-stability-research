"""Capture full run provenance: git SHA, Python, OS, package versions, timing.

Saved to ``outputs/provenance.json`` next to ``run_config.json``. Together
they make every run reproducible from a single tarball.
"""
from __future__ import annotations

import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TimingTracker:
    starts: dict[str, float] = field(default_factory=dict)
    durations: dict[str, float] = field(default_factory=dict)

    def start(self, label: str) -> None:
        self.starts[label] = time.perf_counter()

    def stop(self, label: str) -> float:
        if label not in self.starts:
            return 0.0
        delta = time.perf_counter() - self.starts.pop(label)
        self.durations[label] = self.durations.get(label, 0.0) + delta
        return delta

    def as_dict(self) -> dict:
        return dict(self.durations)


def _git_sha(project_root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=project_root, capture_output=True, text=True, timeout=2
        )
        return out.stdout.strip() or "n/a"
    except Exception:
        return "n/a"


def git_short_sha(project_root: Path, length: int = 7) -> str:
    """Short git SHA for run labelling; ``"nogit"`` outside a repository.

    Shared by :mod:`src.utils.output_root` so the versioned-output directory and
    ``provenance.json`` agree on a single git-introspection implementation.
    """
    sha = _git_sha(project_root)
    return sha[:length] if sha and sha != "n/a" else "nogit"


def _git_dirty(project_root: Path) -> bool:
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"], cwd=project_root, capture_output=True, text=True, timeout=2
        )
        return bool(out.stdout.strip())
    except Exception:
        return False


def _packages() -> dict[str, str]:
    # Map distribution name → importable module name where they differ.
    import_names = {"scikit-learn": "sklearn", "pyyaml": "yaml"}
    pkgs = ["numpy", "pandas", "scikit-learn", "statsmodels", "lightgbm",
            "scipy", "pyarrow", "matplotlib", "seaborn", "joblib", "flask"]
    out: dict[str, str] = {}
    for name in pkgs:
        module_name = import_names.get(name, name.replace("-", "_"))
        try:
            mod = __import__(module_name)
            version = getattr(mod, "__version__", None)
            out[name] = str(version) if version is not None else "n/a"
        except Exception:
            out[name] = "n/a"
    return out


def collect_provenance(project_root: Path, run_label: str = "main", extra: dict | None = None) -> dict:
    return {
        "run_label": run_label,
        "git_sha": _git_sha(project_root),
        "git_dirty": _git_dirty(project_root),
        "python": sys.version,
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "packages": _packages(),
        "extra": extra or {},
    }
