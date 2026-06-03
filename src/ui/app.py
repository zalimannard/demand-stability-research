from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from flask import Flask, redirect, render_template, request, url_for

matplotlib.use("Agg")


@dataclass
class ActiveRun:
    process: subprocess.Popen[str]
    config_path: str
    started_at: datetime


ACTIVE_RUN: ActiveRun | None = None


def create_app(project_root: Path | None = None) -> Flask:
    root = project_root or Path(__file__).resolve().parents[2]
    template_folder = root / "src" / "ui" / "templates"
    app = Flask(__name__, template_folder=str(template_folder))
    app.config["PROJECT_ROOT"] = root

    @app.route("/", methods=["GET"])
    def dashboard():
        project_root = Path(app.config["PROJECT_ROOT"])
        run_dirs = discover_run_dirs(project_root)
        selected_run = request.args.get("run") or (run_dirs[0]["value"] if run_dirs else "")
        bundle = load_run_bundle(project_root, selected_run) if selected_run else None

        selected_model = request.args.get("model")
        selected_series = request.args.get("series_id")
        if bundle is not None and not bundle.model_summary.empty:
            if not selected_model or selected_model not in bundle.model_summary["model_name"].tolist():
                selected_model = bundle.model_summary.iloc[0]["model_name"]
        if bundle is not None and not bundle.predictions.empty:
            available_series = (
                bundle.predictions[bundle.predictions["model_name"] == selected_model]["series_id"]
                .drop_duplicates()
                .tolist()
            )
            if not selected_series or selected_series not in available_series:
                selected_series = available_series[0] if available_series else None

        status = get_run_status(project_root)
        figure_data = (
            build_series_plot(bundle.predictions, selected_model, selected_series)
            if bundle is not None and selected_model and selected_series
            else None
        )
        error_data = (
            build_error_plot(bundle.predictions, selected_model)
            if bundle is not None and selected_model
            else None
        )
        configs = discover_configs(project_root)
        return render_template(
            "dashboard.html",
            run_dirs=run_dirs,
            selected_run=selected_run,
            bundle=bundle,
            selected_model=selected_model,
            selected_series=selected_series,
            run_status=status,
            series_plot=figure_data,
            error_plot=error_data,
            config_options=configs,
        )

    @app.route("/start-run", methods=["POST"])
    def start_run():
        project_root = Path(app.config["PROJECT_ROOT"])
        config_path = request.form["config_path"]
        launch_pipeline(project_root, config_path)
        return redirect(url_for("dashboard", run=request.form.get("target_run", "")))

    return app


def main() -> None:
    app = create_app()
    app.run(host="127.0.0.1", port=8000, debug=False)


@dataclass
class RunBundle:
    run_dir: Path
    report_text: str
    run_config: dict
    dataset_summary: dict
    model_summary: pd.DataFrame
    stability_summary: pd.DataFrame
    segment_summary: pd.DataFrame
    segment_stability: pd.DataFrame
    predictions: pd.DataFrame
    feature_importance: pd.DataFrame


def _resolve_versioned_run(base: Path) -> Path | None:
    """Resolve a versioned base dir (e.g. ``outputs/thesis_full``) to its run.

    Mirrors ``scripts/validate_outputs.py::resolve_run_dir``: prefer the
    ``latest`` symlink, else the newest ``runs/<ts>_<sha>`` sub-directory.
    Returns ``None`` if ``base`` is not a versioned layout.
    """
    latest = base / "latest"
    if latest.exists():
        return latest.resolve()
    runs = base / "runs"
    if runs.is_dir():
        candidates = sorted(p for p in runs.iterdir() if p.is_dir())
        if candidates:
            return candidates[-1]
    return None


def discover_run_dirs(project_root: Path) -> list[dict[str, str]]:
    outputs_root = project_root / "outputs"
    run_dirs: list[dict[str, str]] = []
    if (outputs_root / "run_config.json").exists():
        run_dirs.append({"label": "outputs", "value": "outputs"})
    for candidate in sorted(outputs_root.iterdir()) if outputs_root.exists() else []:
        if not candidate.is_dir():
            continue
        if (candidate / "run_config.json").exists():
            run_dirs.append({"label": candidate.name, "value": str(candidate.relative_to(project_root))})
            continue
        # Versioned layout used by the thesis configs:
        # outputs/<name>/{latest -> runs/<ts>_<sha>, runs/<ts>_<sha>/}.
        resolved = _resolve_versioned_run(candidate)
        if resolved is not None and (resolved / "run_config.json").exists():
            try:
                value = str(resolved.relative_to(project_root))
            except ValueError:
                value = str(resolved)
            run_dirs.append({"label": candidate.name, "value": value})
    return run_dirs


def discover_configs(project_root: Path) -> list[str]:
    config_root = project_root / "configs"
    return [str(path.relative_to(project_root)) for path in sorted(config_root.glob("*.yaml"))]


def load_run_bundle(project_root: Path, relative_run_dir: str) -> RunBundle:
    run_dir = project_root / relative_run_dir
    report_text = (run_dir / "report.md").read_text(encoding="utf-8") if (run_dir / "report.md").exists() else ""
    run_config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    dataset_summary_path = run_dir / "dataset_summary.json"
    dataset_summary = (
        json.loads(dataset_summary_path.read_text(encoding="utf-8"))
        if dataset_summary_path.exists()
        else {}
    )
    model_summary = read_optional_csv(run_dir / "tables" / "model_comparison.csv")
    stability_summary = read_optional_csv(run_dir / "tables" / "stability_summary.csv")
    segment_summary = read_optional_csv(run_dir / "tables" / "segment_comparison.csv")
    segment_stability = read_optional_csv(run_dir / "tables" / "segment_stability.csv")
    predictions = read_optional_csv(run_dir / "predictions" / "backtest_predictions.csv", parse_dates=["date"])
    feature_importance = read_optional_csv(run_dir / "tables" / "feature_importance.csv")
    return RunBundle(
        run_dir=run_dir,
        report_text=report_text,
        run_config=run_config,
        dataset_summary=dataset_summary,
        model_summary=model_summary,
        stability_summary=stability_summary,
        segment_summary=segment_summary,
        segment_stability=segment_stability,
        predictions=predictions,
        feature_importance=feature_importance,
    )


def read_optional_csv(path: Path, parse_dates: list[str] | None = None) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=parse_dates)


def launch_pipeline(project_root: Path, config_path: str) -> None:
    global ACTIVE_RUN
    if ACTIVE_RUN is not None and ACTIVE_RUN.process.poll() is None:
        return
    command = [sys.executable, "scripts/run_pipeline.py", "--config", config_path]
    process = subprocess.Popen(command, cwd=project_root, text=True)
    ACTIVE_RUN = ActiveRun(process=process, config_path=config_path, started_at=datetime.now())


def get_run_status(project_root: Path) -> dict[str, str]:
    global ACTIVE_RUN
    if ACTIVE_RUN is None:
        return {"state": "idle", "message": "No active pipeline run."}
    exit_code = ACTIVE_RUN.process.poll()
    if exit_code is None:
        return {
            "state": "running",
            "message": f"Running {ACTIVE_RUN.config_path} since {ACTIVE_RUN.started_at:%H:%M:%S}",
        }
    status = "completed" if exit_code == 0 else "failed"
    message = f"{ACTIVE_RUN.config_path} finished with code {exit_code}"
    ACTIVE_RUN = None
    return {"state": status, "message": message}


def build_series_plot(predictions: pd.DataFrame, model_name: str, series_id: str) -> str | None:
    plot_frame = predictions[
        (predictions["model_name"] == model_name) & (predictions["series_id"] == series_id)
    ].sort_values("date")
    if plot_frame.empty:
        return None
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(plot_frame["date"], plot_frame["actual"], label="actual", linewidth=2)
    ax.plot(plot_frame["date"], plot_frame["prediction"], label="prediction", linestyle="--", linewidth=2)
    ax.set_title(f"{model_name}: {series_id}")
    ax.legend()
    fig.tight_layout()
    return figure_to_base64(fig)


def build_error_plot(predictions: pd.DataFrame, model_name: str) -> str | None:
    plot_frame = predictions[predictions["model_name"] == model_name].copy()
    if plot_frame.empty:
        return None
    plot_frame["absolute_error"] = (plot_frame["actual"] - plot_frame["prediction"]).abs()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(plot_frame["absolute_error"], bins=20, color="#345995", alpha=0.85)
    ax.set_title(f"Absolute error distribution: {model_name}")
    ax.set_xlabel("Absolute error")
    ax.set_ylabel("Count")
    fig.tight_layout()
    return figure_to_base64(fig)


def figure_to_base64(fig: plt.Figure) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=140)
    plt.close(fig)
    buffer.seek(0)
    encoded = base64.b64encode(buffer.read()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
