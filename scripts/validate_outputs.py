from __future__ import annotations

import argparse
import json
from pathlib import Path


REQUIRED_OUTPUTS = [
    "outputs/report.md",
    "outputs/run_config.json",
    "outputs/dataset_summary.json",
    "outputs/logs/pipeline.log",
    "outputs/predictions/backtest_predictions.csv",
    # Core comparison tables
    "outputs/tables/model_comparison.csv",
    "outputs/tables/stability_summary.csv",
    "outputs/tables/scenario_stability.csv",
    "outputs/tables/segment_comparison.csv",
    "outputs/tables/segment_stability.csv",
    "outputs/tables/scenario_segment_stability.csv",
    "outputs/tables/fold_metrics.csv",
    "outputs/tables/wrmsse.csv",
    # Significance suite
    "outputs/tables/diebold_mariano.csv",
    "outputs/tables/wilcoxon.csv",
    "outputs/tables/friedman_ranks.csv",
    "outputs/tables/friedman_summary.json",
    "outputs/tables/bootstrap_rmse.csv",
    "outputs/tables/bootstrap_mae.csv",
    # Diagnostics & volatility
    "outputs/tables/residual_stats.csv",
    "outputs/tables/volatility_error_corr.csv",
    "outputs/tables/time_regime_metrics.csv",
    # Figures
    "outputs/figures/fold_rmse.png",
    "outputs/figures/error_distribution.png",
    "outputs/figures/segment_rmse.png",
    "outputs/figures/actual_vs_prediction.png",
    "outputs/figures/stability_heatmap.png",
    "outputs/figures/rank_stability.png",
    "outputs/figures/cv_comparison.png",
    "outputs/figures/bootstrap_rmse.png",
    "outputs/figures/bootstrap_mae.png",
    "outputs/figures/mcb_diagram.png",
    "outputs/figures/residual_diagnostics.png",
    "outputs/figures/volatility_scatter.png",
    "outputs/figures/recovery_curves.png",
    # New analyses
    "outputs/tables/cost_summary.csv",
    "outputs/tables/recovery_half_life.csv",
    "outputs/tables/m5_benchmarks.csv",
    "outputs/tables/mint_reconciliation.csv",
    "outputs/tables/power_analysis.json",
    # Operationalised stability (methodology §1 criterion + composite index)
    "outputs/tables/practical_stability.csv",
    "outputs/tables/stability_index.csv",
    "outputs/provenance.json",
    "outputs/timing.json",
    "outputs/data_quality.json",
]


def resolve_run_dir(run_dir: Path) -> Path:
    """Resolve a base output dir to the actual run directory.

    Supports the versioned layout used by the thesis configs: if ``run_dir``
    does not itself contain ``report.md`` it is treated as a *base* dir and we
    follow the ``latest`` symlink, or fall back to the newest ``runs/<ts>_<sha>``
    sub-directory. This lets ``validate_outputs.py --run-dir outputs/thesis_full``
    validate a versioned run without the caller hand-typing the timestamp.
    """
    if (run_dir / "report.md").exists():
        return run_dir
    latest = run_dir / "latest"
    if latest.exists():
        return latest.resolve()
    runs = run_dir / "runs"
    if runs.is_dir():
        candidates = sorted([p for p in runs.iterdir() if p.is_dir()])
        if candidates:
            return candidates[-1]
    return run_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate required pipeline output artifacts")
    parser.add_argument("--project-root", default=".", help="Project root path")
    parser.add_argument("--run-dir", default="outputs", help="Relative run directory to validate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    run_dir = resolve_run_dir(project_root / args.run_dir)
    missing: list[str] = []
    empty: list[str] = []

    for relative_path in REQUIRED_OUTPUTS:
        relative_inside_run = relative_path.removeprefix("outputs/")
        path = run_dir / relative_inside_run
        if not path.exists():
            missing.append(str(path.relative_to(project_root)))
            continue
        if path.is_file() and path.stat().st_size == 0:
            empty.append(str(path.relative_to(project_root)))

    dataset_summary = run_dir / "dataset_summary.json"
    if dataset_summary.exists():
        json.loads(dataset_summary.read_text(encoding="utf-8"))

    if missing or empty:
        details: list[str] = []
        if missing:
            details.append(f"Missing: {missing}")
        if empty:
            details.append(f"Empty: {empty}")
        raise SystemExit("Output validation failed. " + " ".join(details))

    print(f"Output validation passed ({len(REQUIRED_OUTPUTS)} artifacts checked).")


if __name__ == "__main__":
    main()
