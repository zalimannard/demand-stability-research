"""One-shot pre-submission packaging for the thesis.

Runs the configured pipeline, validates its outputs, regenerates the PPTX
presentation and zips the resulting run directory into ``reports/``. Honours
the config's ``project.output_dir`` and the versioned-output layout, so it works
for the thesis configs (``outputs/<name>/runs/<ts>_<sha>/``) as well as the
flat synthetic config.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/thesis_smoke.yaml")
    p.add_argument("--skip-pipeline", action="store_true",
                   help="Bundle the latest existing run instead of running the pipeline.")
    return p.parse_args()


def _resolve_run_dir(base: Path) -> Path:
    """Resolve a base output dir to the newest concrete run directory."""
    if (base / "report.md").exists():
        return base
    latest = base / "latest"
    if latest.exists():
        return latest.resolve()
    runs = base / "runs"
    if runs.is_dir():
        candidates = sorted(p for p in runs.iterdir() if p.is_dir())
        if candidates:
            return candidates[-1]
    return base


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    args = parse_args()
    venv_py = project_root / ".venv" / "bin" / "python"
    py = str(venv_py if venv_py.exists() else sys.executable)

    config = yaml.safe_load((project_root / args.config).read_text(encoding="utf-8"))
    output_dir = config.get("project", {}).get("output_dir", "outputs")

    if not args.skip_pipeline:
        subprocess.check_call([py, "scripts/run_pipeline.py", "--config", args.config], cwd=project_root)
    # Validate the actual (possibly versioned) run directory for this config.
    subprocess.check_call([py, "scripts/validate_outputs.py", "--run-dir", output_dir], cwd=project_root)
    try:
        subprocess.check_call([py, "scripts/make_presentation.py"], cwd=project_root)
    except Exception as exc:
        print(f"[release] make_presentation skipped: {exc}", file=sys.stderr)

    candidate = _resolve_run_dir(project_root / output_dir)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    archive = project_root / "reports" / f"thesis-bundle-{ts}"
    archive.parent.mkdir(parents=True, exist_ok=True)
    shutil.make_archive(str(archive), "zip", root_dir=candidate)
    print(f"[release] Bundled {candidate} -> {archive}.zip")


if __name__ == "__main__":
    main()
