from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loader import load_dataset
from src.evaluation.backtesting import Backtester
from src.evaluation.business import (
    InventoryCostParams,
    cost_summary,
    promo_uplift,
    price_elasticity,
    residual_anomalies,
    cold_start_priors,
)
from src.evaluation.diagnostics import (
    compute_residual_stats,
    plot_calibration,
    plot_residual_diagnostics,
)
from src.evaluation.drift import drift_report
from src.evaluation.external_baselines import M5_BENCHMARKS_LEVEL12, annotate_against_m5
from src.evaluation.hierarchy import hierarchical_reconciliation_report
from src.evaluation.importance import permutation_importance_with_ci, power_analysis_friedman
from src.evaluation.latex_export import export_thesis_tables
from src.evaluation.metrics import weighted_rmsse
from src.evaluation.multi_horizon import run_horizon_sweep
from src.evaluation.plotting_style import use_thesis_style
from src.evaluation.probabilistic import (
    crps_quantile,
    evaluate_conformal_intervals,
    pit_values,
    plot_pit_histogram,
    split_conformal_intervals,
)
from src.evaluation.regimes import break_summary, regime_error_breakdown, regime_summary
from src.evaluation.stability_index import composite_stability_index, evaluate_practical_stability
from src.evaluation.reporting import (
    build_model_summary,
    build_segment_summary,
    plot_actual_vs_prediction,
    plot_cv_comparison,
    plot_error_distribution,
    plot_feature_importance,
    plot_fold_metrics,
    plot_rank_stability,
    plot_segment_rmse,
    plot_stability_heatmap,
    save_tables,
    write_report,
)
from src.evaluation.significance import (
    bootstrap_metric_ci,
    diebold_mariano_pairwise,
    friedman_nemenyi,
    plot_bootstrap_ci,
    plot_mcb_diagram,
    wilcoxon_pairwise,
)
from src.evaluation.volatility import (
    assign_time_volatility_regime,
    metrics_by_time_regime,
    plot_series_volatility_scatter,
    series_volatility_correlation,
    stl_component_rmse,
)
from src.features.builder import FeatureBuilder
from src.models.factory import build_models
from src.models.ml import QuantileGradientBoostingForecastModel
from src.models.routing import classify_intermittent
from src.stability.analyzer import (
    StabilityAnalyzer,
    build_segment_stability_table,
    compute_rank_stability,
)
from src.stability.recovery import evaluate_recovery, plot_recovery_curves
from src.stability.sensitivity import volatility_quantile_sweep
from src.tuning.cv_search import run_tuning
from src.utils.config import load_config
from src.utils.io import write_json, write_predictions, write_table
from src.utils.logging_utils import configure_logging
from src.utils.output_root import resolve_output_root
from src.utils.paths import ensure_dirs
from src.utils.provenance import TimingTracker, collect_provenance

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Demand forecasting stability research pipeline")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--language", default=None, choices=["en", "ru"],
                        help="Override report.language from the config (en/ru).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    app_config = load_config(project_root / args.config)
    config = app_config.raw

    output_root = resolve_output_root(project_root, config)
    figures_dir = output_root / "figures"
    tables_dir = output_root / "tables"
    predictions_dir = output_root / "predictions"
    logs_dir = output_root / "logs"
    checkpoints_dir = output_root / "checkpoints"
    latex_dir = output_root / "latex"
    processed_dir = project_root / config["project"]["data_dir"] / "processed"
    ensure_dirs([figures_dir, tables_dir, predictions_dir, logs_dir, checkpoints_dir, latex_dir, processed_dir])
    configure_logging(config["project"]["log_level"], logs_dir / "pipeline.log")
    use_thesis_style(headless=True)

    timing = TimingTracker()
    timing.start("total")
    LOGGER.info("Starting pipeline with config %s", app_config.path)
    LOGGER.info("Output root: %s", output_root)
    write_json(config, output_root / "run_config.json")

    timing.start("load_dataset")
    dataset = load_dataset(config, project_root)
    dataset.frame.to_csv(processed_dir / f"prepared_{dataset.source_name}.csv", index=False)
    write_json(
        {
            "source_name": dataset.source_name,
            "n_rows": int(len(dataset.frame)),
            "n_series": int(dataset.frame["series_id"].nunique()),
            "date_min": str(dataset.frame["date"].min().date()),
            "date_max": str(dataset.frame["date"].max().date()),
        },
        output_root / "dataset_summary.json",
    )
    timing.stop("load_dataset")

    # --- Data quality report (Syntetos taxonomy + zero-share + lengths) -----
    dq = _data_quality_report(dataset.frame)
    write_json(dq, output_root / "data_quality.json")

    # --- Optional pre-step: hyperparameter tuning ---------------------------
    timing.start("tuning")
    tuning_results = run_tuning(config, dataset.frame)
    if tuning_results:
        write_json(
            {name: {"best_params": r.best_params, "best_score": r.best_score}
             for name, r in tuning_results.items()},
            output_root / "best_hparams.json",
        )
    timing.stop("tuning")

    feature_builder = FeatureBuilder(config)
    backtester = Backtester(config, feature_builder)

    timing.start("backtest_base")
    base_result = backtester.run(
        frame=dataset.frame,
        models=build_models(config),
        random_seed=config["project"]["seed"],
    )
    timing.stop("backtest_base")

    segmented_predictions = _attach_segments(dataset.frame, base_result.predictions, config, backtester)
    model_summary = build_model_summary(base_result.metrics)
    segment_summary = build_segment_summary(segmented_predictions)

    # --- WRMSSE -------------------------------------------------------------
    # Scale the WRMSSE denominator on TRAIN-ONLY history (strictly before the
    # first forecast date) so the 1-step naive scale never peeks at the
    # evaluation horizon.
    first_test_date = base_result.predictions["date"].min()
    wrmsse_insample = dataset.frame[dataset.frame["date"] < first_test_date]
    if wrmsse_insample.empty:
        wrmsse_insample = dataset.frame
    wrmsse_rows = [
        {"model_name": model_name, "wrmsse": weighted_rmsse(group, wrmsse_insample)}
        for model_name, group in base_result.predictions.groupby("model_name")
    ]
    wrmsse_frame = pd.DataFrame(wrmsse_rows).sort_values("wrmsse")
    write_table(wrmsse_frame, tables_dir / "wrmsse.csv")
    m5_compare = annotate_against_m5(wrmsse_frame.head(3))
    write_table(M5_BENCHMARKS_LEVEL12, tables_dir / "m5_benchmarks.csv")

    # --- Stability + checkpoints -------------------------------------------
    stability_analyzer = StabilityAnalyzer(config, backtester)
    stability_analyzer.checkpoint_dir = str(checkpoints_dir)
    fold_stability = stability_analyzer.summarize_fold_stability(base_result.metrics)
    timing.start("stability_scenarios")
    scenario_stability, scenario_segment_summary = stability_analyzer.run(
        dataset.frame, lambda: build_models(config)
    )
    timing.stop("stability_scenarios")
    rank_stability = compute_rank_stability(scenario_stability)
    stability_summary = fold_stability.merge(rank_stability, on="model_name", how="left")
    segment_stability = build_segment_stability_table(segment_summary, scenario_segment_summary)

    save_tables(model_summary, segment_summary, stability_summary, segment_stability, tables_dir)
    write_table(base_result.metrics, tables_dir / "fold_metrics.csv")
    write_table(scenario_stability, tables_dir / "scenario_stability.csv")
    write_table(scenario_segment_summary, tables_dir / "scenario_segment_stability.csv")
    write_table(rank_stability, tables_dir / "rank_stability.csv")
    write_predictions(
        segmented_predictions,
        predictions_dir / "backtest_predictions.csv",
        predictions_dir / "backtest_predictions.parquet",
    )
    if not base_result.feature_importance.empty:
        write_table(base_result.feature_importance, tables_dir / "feature_importance.csv")

    # --- Significance -------------------------------------------------------
    dm_horizon = int(config.get("metrics", {}).get("dm_horizon", 1))
    dm_table = diebold_mariano_pairwise(base_result.predictions, horizon=dm_horizon)
    wilcoxon_table = wilcoxon_pairwise(base_result.predictions)
    nemenyi = friedman_nemenyi(base_result.predictions, metric="rmse")
    bootstrap_rmse = bootstrap_metric_ci(base_result.predictions, metric="rmse",
                                         random_seed=config["project"]["seed"])
    bootstrap_mae = bootstrap_metric_ci(base_result.predictions, metric="mae",
                                        random_seed=config["project"]["seed"])
    write_table(dm_table, tables_dir / "diebold_mariano.csv")
    write_table(wilcoxon_table, tables_dir / "wilcoxon.csv")
    if isinstance(nemenyi.get("mean_ranks"), pd.DataFrame):
        write_table(nemenyi["mean_ranks"], tables_dir / "friedman_ranks.csv")
        write_json({"friedman_p": nemenyi["friedman_p"], "critical_distance": nemenyi["critical_distance"]},
                   tables_dir / "friedman_summary.json")
        plot_mcb_diagram(nemenyi["mean_ranks"], nemenyi["critical_distance"],
                         figures_dir / "mcb_diagram.png")
    write_table(bootstrap_rmse, tables_dir / "bootstrap_rmse.csv")
    write_table(bootstrap_mae, tables_dir / "bootstrap_mae.csv")
    plot_bootstrap_ci(bootstrap_rmse, figures_dir / "bootstrap_rmse.png", metric_label="RMSE")
    plot_bootstrap_ci(bootstrap_mae, figures_dir / "bootstrap_mae.png", metric_label="MAE")

    n_models = base_result.predictions["model_name"].nunique()
    n_series = base_result.predictions["series_id"].nunique()
    pa = power_analysis_friedman(n_series, n_models)
    write_json(pa, tables_dir / "power_analysis.json")

    # --- Operationalised stability: §1 criterion + composite index ----------
    practical_stability = evaluate_practical_stability(nemenyi, stability_summary, segment_stability)
    if not practical_stability.empty:
        write_table(practical_stability, tables_dir / "practical_stability.csv")
    stability_index_table = composite_stability_index(stability_summary)
    if not stability_index_table.empty:
        write_table(stability_index_table, tables_dir / "stability_index.csv")

    # --- Diagnostics & volatility ------------------------------------------
    residual_stats = compute_residual_stats(base_result.predictions)
    write_table(residual_stats, tables_dir / "residual_stats.csv")
    plot_residual_diagnostics(base_result.predictions, figures_dir / "residual_diagnostics.png")
    vol_corr = series_volatility_correlation(base_result.predictions, dataset.frame)
    write_table(vol_corr, tables_dir / "volatility_error_corr.csv")
    plot_series_volatility_scatter(base_result.predictions, dataset.frame,
                                   figures_dir / "volatility_scatter.png")
    regime_frame = assign_time_volatility_regime(
        dataset.frame, window=28, quantile=config["stability"]["volatility_quantile"]
    )
    regime_metrics = metrics_by_time_regime(base_result.predictions, regime_frame)
    write_table(regime_metrics, tables_dir / "time_regime_metrics.csv")
    stl_table = stl_component_rmse(base_result.predictions, dataset.frame, period=7)
    if not stl_table.empty:
        write_table(stl_table, tables_dir / "stl_component_rmse.csv")

    # --- Volatility-quantile sensitivity sweep ------------------------------
    quantile_sweep = volatility_quantile_sweep(
        dataset.frame, base_result.predictions, quantiles=[0.5, 0.6, 0.7, 0.8],
    )
    if not quantile_sweep.empty:
        write_table(quantile_sweep, tables_dir / "volatility_quantile_sweep.csv")

    # --- Drift report (train→test) -----------------------------------------
    drift_table = _drift_report(dataset.frame, base_result.predictions, config, feature_builder)
    if drift_table is not None and not drift_table.empty:
        write_table(drift_table, tables_dir / "drift_report.csv")

    # --- Markov-switching regimes & structural breaks -----------------------
    regimes_extra = regime_summary(dataset.frame, base_result.predictions, k_regimes=2, max_series=20)
    regime_breakdown = pd.DataFrame()
    if not regimes_extra.empty:
        write_table(regimes_extra, tables_dir / "markov_regimes.csv")
        regime_breakdown = regime_error_breakdown(regimes_extra)
        if not regime_breakdown.empty:
            write_table(regime_breakdown, tables_dir / "regime_error_breakdown.csv")
    breaks_table = break_summary(dataset.frame, max_series=50)
    if not breaks_table.empty:
        write_table(breaks_table, tables_dir / "structural_breaks.csv")

    # --- Hierarchical reconciliation ---------------------------------------
    timing.start("hierarchy_mint")
    hier_table = hierarchical_reconciliation_report(dataset.frame, base_result.predictions, weighting="ols")
    if not hier_table.empty:
        write_table(hier_table, tables_dir / "mint_reconciliation.csv")
    timing.stop("hierarchy_mint")

    # --- Recovery curves after a shock during the forecast window ----------
    timing.start("recovery")
    from src.stability.shocks import ShockSpec
    recovery_specs = [ShockSpec(**s) for s in (config["stability"].get("shocks", []) or [])]
    recovery_table, recovery_curves, recovery_baseline = evaluate_recovery(
        config, dataset.frame, backtester, feature_builder, build_models, recovery_specs,
    )
    if not recovery_table.empty:
        write_table(recovery_table, tables_dir / "recovery_half_life.csv")
        plot_recovery_curves(recovery_curves, recovery_baseline, figures_dir / "recovery_curves.png")
    timing.stop("recovery")

    # --- Quantile / conformal / CRPS ---------------------------------------
    timing.start("quantile")
    quantile_artifacts = run_quantile_diagnostics(
        config, dataset.frame, backtester, feature_builder,
        figures_dir, tables_dir,
    )
    conformal_metrics = run_split_conformal(config, dataset.frame, backtester, feature_builder, tables_dir)
    crps_value = quantile_artifacts.get("crps") if quantile_artifacts else float("nan")
    timing.stop("quantile")

    # --- Multi-horizon sweep -----------------------------------------------
    timing.start("multi_horizon")
    horizon_extras = config.get("evaluation", {}).get("horizons")
    horizon_ranks = pd.DataFrame()
    if horizon_extras:
        try:
            _, horizon_ranks = run_horizon_sweep(config, dataset.frame,
                                                 horizons=list(horizon_extras),
                                                 model_factory=build_models)
            if not horizon_ranks.empty:
                write_table(horizon_ranks, tables_dir / "horizon_ranks.csv")
        except Exception as exc:
            LOGGER.warning("Multi-horizon sweep failed: %s", exc)
    timing.stop("multi_horizon")

    # --- Cost / business analyses ------------------------------------------
    cost_cfg = config.get("business", {}).get("cost", {})
    cost_params = InventoryCostParams(
        overstock=float(cost_cfg.get("overstock", 1.0)),
        understock=float(cost_cfg.get("understock", 4.0)),
    )
    cost_table = cost_summary(base_result.predictions, params=cost_params)
    write_table(cost_table, tables_dir / "cost_summary.csv")
    promo_table = promo_uplift(dataset.frame)
    if not promo_table.empty:
        write_table(promo_table.head(50), tables_dir / "promo_uplift.csv")
    elasticity_table = price_elasticity(dataset.frame)
    if not elasticity_table.empty:
        write_table(elasticity_table.head(50), tables_dir / "price_elasticity.csv")
    anomaly_table = residual_anomalies(base_result.predictions, contamination=0.05)
    if not anomaly_table.empty:
        write_table(anomaly_table.head(200), tables_dir / "residual_anomalies.csv")
    cold_start_table = cold_start_priors(dataset.frame)
    if not cold_start_table.empty:
        write_table(cold_start_table, tables_dir / "cold_start_priors.csv")

    # --- Permutation importance for top model ------------------------------
    timing.start("permutation")
    perm_table = _permutation_importance_for_best(
        config, dataset.frame, feature_builder, model_summary,
    )
    if perm_table is not None and not perm_table.empty:
        write_table(perm_table, tables_dir / "permutation_importance.csv")
    timing.stop("permutation")

    # --- Standard plots ----------------------------------------------------
    plot_fold_metrics(base_result.metrics, figures_dir / "fold_rmse.png")
    plot_error_distribution(segmented_predictions, figures_dir / "error_distribution.png")
    plot_segment_rmse(segment_summary, figures_dir / "segment_rmse.png")
    plot_actual_vs_prediction(
        segmented_predictions,
        figures_dir / "actual_vs_prediction.png",
        config["report"]["top_series_to_plot"],
    )
    plot_feature_importance(base_result.feature_importance, figures_dir / "feature_importance.png")
    plot_stability_heatmap(scenario_stability, figures_dir / "stability_heatmap.png")
    plot_rank_stability(scenario_stability, figures_dir / "rank_stability.png")
    plot_cv_comparison(scenario_stability, figures_dir / "cv_comparison.png")

    # --- LaTeX export -------------------------------------------------------
    export_thesis_tables(
        {
            "model_comparison": model_summary,
            "wrmsse": wrmsse_frame,
            "stability_summary": stability_summary,
            "diebold_mariano": dm_table.head(40) if not dm_table.empty else dm_table,
            "bootstrap_rmse": bootstrap_rmse,
            "cost_summary": cost_table,
            "mint_reconciliation": hier_table if isinstance(hier_table, pd.DataFrame) else pd.DataFrame(),
            "stability_index": stability_index_table,
            "practical_stability": practical_stability,
        },
        latex_dir,
    )

    # --- Provenance & timing -----------------------------------------------
    timing.stop("total")
    write_json(timing.as_dict(), output_root / "timing.json")
    write_json(
        collect_provenance(project_root, run_label=output_root.name,
                           extra={"config_path": str(app_config.path)}),
        output_root / "provenance.json",
    )

    # --- Final report -------------------------------------------------------
    language = args.language or config.get("report", {}).get("language", "en")
    dataset_summary = {
        "source_name": dataset.source_name,
        "n_rows": int(len(dataset.frame)),
        "n_series": int(dataset.frame["series_id"].nunique()),
        "date_min": str(dataset.frame["date"].min().date()),
        "date_max": str(dataset.frame["date"].max().date()),
    }
    report_extras = {
        "data_quality": dq,
        "power_analysis": pa,
        "m5_benchmarks": m5_compare,
        "horizon_ranks": horizon_ranks,
        "drift": drift_table,
        "regimes": regimes_extra,
        "regime_breakdown": regime_breakdown,
        "breaks": breaks_table,
        "hierarchy": hier_table,
        "recovery": recovery_table,
        "cost": cost_table,
        "conformal": conformal_metrics,
        "crps": crps_value,
        "permutation": perm_table,
        "quantile_sweep": quantile_sweep,
        "practical_stability": practical_stability,
        "stability_index": stability_index_table,
    }
    common_kwargs = dict(
        dataset_source=dataset.source_name,
        config=config,
        dataset_summary=dataset_summary,
        model_summary=model_summary,
        stability_summary=stability_summary,
        segment_stability=segment_stability,
        bootstrap_rmse=bootstrap_rmse,
        dm_table=dm_table,
        wilcoxon_table=wilcoxon_table,
        nemenyi=nemenyi,
        wrmsse=wrmsse_frame,
        residual_stats=residual_stats,
        regime_metrics=regime_metrics,
        vol_corr=vol_corr,
        scenario_stability=scenario_stability,
        quantile_artifacts=quantile_artifacts,
        extras=report_extras,
    )
    # Always emit report.md in the configured language; additionally emit an
    # English report.en.md whenever the primary language is not English, so a
    # reviewer who does not read Russian always has a parallel copy.
    write_report(output_path=output_root / "report.md", language=language, **common_kwargs)
    if language != "en":
        write_report(output_path=output_root / "report.en.md", language="en", **common_kwargs)
    LOGGER.info("Pipeline completed successfully in %.2fs", timing.as_dict().get("total", 0.0))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _attach_segments(
    frame: pd.DataFrame,
    predictions: pd.DataFrame,
    config: dict,
    backtester: Backtester,
) -> pd.DataFrame:
    analyzer = StabilityAnalyzer(config, backtester)
    segmented_source = analyzer.assign_segments(frame)
    segment_lookup = segmented_source[["series_id", "segment"]].drop_duplicates()
    return predictions.merge(segment_lookup, on="series_id", how="left")


def _data_quality_report(frame: pd.DataFrame) -> dict:
    counts = frame.groupby("series_id")["date"].count()
    zero_ratio = float((frame["demand"] == 0).mean())
    taxonomy = {"smooth": 0, "intermittent": 0, "erratic": 0, "lumpy": 0}
    for sid, group in frame.groupby("series_id"):
        label = classify_intermittent(group["demand"].to_numpy(dtype=float))
        taxonomy[label] = taxonomy.get(label, 0) + 1
    return {
        "n_series": int(frame["series_id"].nunique()),
        "zero_ratio": zero_ratio,
        "mean_length": float(counts.mean()) if not counts.empty else 0.0,
        "median_length": float(counts.median()) if not counts.empty else 0.0,
        "taxonomy": taxonomy,
    }


def _drift_report(frame, predictions, config, feature_builder):
    splits = Backtester(config, feature_builder).generate_splits(frame)
    if not splits:
        return None
    last = splits[-1]
    train = frame[frame["date"].isin(last["train_dates"])]
    test = frame[frame["date"].isin(last["test_dates"])]
    if train.empty or test.empty:
        return None
    numeric_cols = [
        c for c in train.columns
        if c not in ("series_id", "date", "demand")
        and pd.api.types.is_numeric_dtype(train[c])
    ]
    if not numeric_cols:
        return None
    return drift_report(train, test, columns=numeric_cols)


def _permutation_importance_for_best(config, frame, feature_builder, model_summary):
    """Permutation importance + bootstrap CI on the top non-statistical model."""
    if model_summary.empty:
        return None
    eligible = ("elastic_net", "random_forest", "gradient_boosting", "lightgbm", "ensemble")
    candidates = [name for name in model_summary["model_name"].tolist() if name in eligible]
    if not candidates:
        return None
    target_name = candidates[0]
    try:
        backtester = Backtester(config, feature_builder)
        splits = backtester.generate_splits(frame)
        if not splits:
            return None
        last = splits[-1]
        train_subset = frame[frame["date"].isin(last["train_dates"])].copy()
        artifacts = feature_builder.prepare_training_frame(train_subset)
        models = build_models(config)
        if target_name not in models:
            return None
        model = models[target_name]
        model.fit(
            train_frame=artifacts.train_frame,
            feature_columns=artifacts.feature_columns,
            categorical_columns=artifacts.categorical_columns,
            random_seed=config["project"]["seed"],
        )
        # Use a small sample for the permutation cost.
        sample = artifacts.train_frame.sample(min(2000, len(artifacts.train_frame)),
                                              random_state=config["project"]["seed"])
        return permutation_importance_with_ci(
            model, sample[artifacts.feature_columns + ["series_id", "date"]],
            sample["demand"].to_numpy(),
            artifacts.feature_columns,
            n_repeats=8,
            random_seed=config["project"]["seed"],
        )
    except Exception as exc:
        LOGGER.warning("Permutation importance failed: %s", exc)
        return None


def run_quantile_diagnostics(
    config: dict,
    frame: pd.DataFrame,
    backtester: Backtester,
    feature_builder: FeatureBuilder,
    figures_dir: Path,
    tables_dir: Path,
) -> dict:
    if "quantile_gbm" not in config["models"].get("enabled", []):
        return {}
    splits = backtester.generate_splits(frame)
    if not splits:
        return {}
    split = splits[-1]
    train_subset = frame[frame["date"].isin(split["train_dates"])].copy()
    artifacts = feature_builder.prepare_training_frame(train_subset)
    params = dict(config["models"].get("quantile_gbm", {}))
    if "quantiles" in params:
        params["quantiles"] = tuple(params["quantiles"])
    model = QuantileGradientBoostingForecastModel(**params)
    model.fit(
        train_frame=artifacts.train_frame,
        feature_columns=artifacts.feature_columns,
        categorical_columns=artifacts.categorical_columns,
        random_seed=config["project"]["seed"],
    )

    rows: list[dict[str, object]] = []
    history_per_series = {
        sid: g.sort_values("date")["demand"].astype(float).tolist()
        for sid, g in train_subset.groupby("series_id")
    }
    exog = frame[frame["date"].isin(split["test_dates"])].copy()
    exog_lookup = {
        (row.series_id, row.date): row._asdict()
        for row in exog.itertuples(index=False)
    }
    for series_id in history_per_series:
        for forecast_date in split["test_dates"]:
            exog_row = exog_lookup.get((series_id, forecast_date))
            if exog_row is None:
                continue
            feature_row = feature_builder.make_future_feature_row(
                history_per_series[series_id], exog_row, forecast_date,
            )
            feature_frame = pd.DataFrame([feature_row]).reindex(
                columns=artifacts.feature_columns, fill_value=0.0,
            )
            feature_frame["series_id"] = series_id
            feature_frame["date"] = forecast_date
            quantile_pred = model.predict_all_quantiles(feature_frame).iloc[0]
            actual = float(exog_row["demand"])
            row = {"series_id": series_id, "date": forecast_date,
                   "actual": actual, "model_name": "quantile_gbm"}
            for q in model.quantiles:
                row[f"q_{q}"] = float(quantile_pred[f"q_{q}"])
            rows.append(row)
            history_per_series[series_id].append(float(quantile_pred[f"q_{model._point_quantile}"]))
    quantile_predictions = pd.DataFrame(rows)
    if quantile_predictions.empty:
        return {}
    write_table(quantile_predictions, tables_dir / "quantile_predictions.csv")

    from src.evaluation.metrics import pinball_loss, coverage, interval_width
    pinball_rows = []
    for q in model.quantiles:
        pinball_rows.append({
            "quantile": q,
            "pinball_loss": pinball_loss(
                quantile_predictions["actual"].to_numpy(),
                quantile_predictions[f"q_{q}"].to_numpy(), q,
            ),
            "empirical_coverage": float(
                (quantile_predictions["actual"] <= quantile_predictions[f"q_{q}"]).mean()
            ),
        })
    pinball_frame = pd.DataFrame(pinball_rows)
    write_table(pinball_frame, tables_dir / "quantile_pinball.csv")

    quantiles_sorted = sorted(model.quantiles)
    interval_payload: dict[str, object] = {}
    if len(quantiles_sorted) >= 2:
        lower_col = f"q_{quantiles_sorted[0]}"
        upper_col = f"q_{quantiles_sorted[-1]}"
        cov = coverage(
            quantile_predictions["actual"].to_numpy(),
            quantile_predictions[lower_col].to_numpy(),
            quantile_predictions[upper_col].to_numpy(),
        )
        width = interval_width(
            quantile_predictions[lower_col].to_numpy(),
            quantile_predictions[upper_col].to_numpy(),
        )
        interval_payload = {
            "interval_lower": quantiles_sorted[0],
            "interval_upper": quantiles_sorted[-1],
            "empirical_coverage": cov,
            "mean_width": width,
            "n_observations": int(len(quantile_predictions)),
        }
        write_json(interval_payload, tables_dir / "quantile_interval.json")

    plot_calibration(
        quantile_predictions, figures_dir / "quantile_calibration.png",
        nominal_levels=tuple(model.quantiles),
    )

    # CRPS estimate from the available quantile grid.
    quantile_grid = {q: quantile_predictions[f"q_{q}"].to_numpy() for q in model.quantiles}
    crps_value = crps_quantile(quantile_predictions["actual"].to_numpy(), quantile_grid)
    write_json({"crps": crps_value}, tables_dir / "crps.json")

    # PIT histogram.
    pit = pit_values(quantile_predictions["actual"].to_numpy(), quantile_grid)
    plot_pit_histogram(pit, figures_dir / "pit_histogram.png")
    return {
        "pinball": pinball_frame,
        "quantiles": list(model.quantiles),
        "n_obs": int(len(quantile_predictions)),
        "crps": crps_value,
    }


def run_split_conformal(
    config: dict,
    frame: pd.DataFrame,
    backtester: Backtester,
    feature_builder: FeatureBuilder,
    tables_dir: Path,
    alpha: float = 0.1,
) -> dict:
    """Train a single point model on the calibration window, derive split-conformal
    intervals on the test window, and write coverage diagnostics.
    """
    enabled = config["models"].get("enabled", [])
    point_choice = next((m for m in ("lightgbm", "gradient_boosting", "random_forest", "elastic_net")
                         if m in enabled), None)
    if point_choice is None:
        return {}
    splits = backtester.generate_splits(frame)
    if not splits:
        return {}
    split = splits[-1]
    train_subset = frame[frame["date"].isin(split["train_dates"])].copy()
    if train_subset.empty:
        return {}
    # Split by DISTINCT DATES (not row count): the last 20% of training dates
    # form the conformal calibration set; the earlier dates train the model.
    distinct_dates = sorted(train_subset["date"].drop_duplicates())
    n_calib_dates = max(1, int(len(distinct_dates) * 0.2))
    if len(distinct_dates) - n_calib_dates < 1:
        return {}
    cal_dates = set(distinct_dates[-n_calib_dates:])
    train_only = train_subset[~train_subset["date"].isin(cal_dates)]
    if train_only.empty:
        return {}
    artifacts = feature_builder.prepare_training_frame(train_only)
    models = build_models(config)
    if point_choice not in models:
        return {}
    model = models[point_choice]
    try:
        model.fit(
            train_frame=artifacts.train_frame,
            feature_columns=artifacts.feature_columns,
            categorical_columns=artifacts.categorical_columns,
            random_seed=config["project"]["seed"],
        )
    except Exception:
        return {}
    # Residuals on the HELD-OUT calibration dates only (the model never trained
    # on them). Features are built over the full training window so lags are
    # valid, then we keep only the calibration-date rows for the residuals.
    full_artifacts = feature_builder.prepare_training_frame(train_subset)
    cal_rows = full_artifacts.train_frame[full_artifacts.train_frame["date"].isin(cal_dates)]
    if cal_rows.empty:
        return {}
    id_cols = [c for c in ("series_id", "date") if c in cal_rows.columns]
    calib_pred = model.predict(cal_rows[artifacts.feature_columns + id_cols])
    calib_actual = cal_rows["demand"].to_numpy(dtype=float)
    residuals = calib_actual - np.asarray(calib_pred, dtype=float)

    # Test-window predictions via recursive forecasting on the last fold.
    test_dates = split["test_dates"]
    test_predictions = backtester._forecast_split(
        full_frame=frame,
        train_frame=train_subset,
        test_dates=test_dates,
        model=model,
        feature_columns=artifacts.feature_columns,
        noise_level=0.0,
        split_id=0,
    )
    if test_predictions.empty:
        return {}
    lower, upper = split_conformal_intervals(
        residuals, test_predictions["prediction"].to_numpy(), alpha=alpha,
    )
    metrics = evaluate_conformal_intervals(
        test_predictions["actual"].to_numpy(), lower, upper, alpha=alpha,
    )
    metrics.update({"point_model": point_choice, "n_calibration": int(len(residuals))})
    write_json(metrics, tables_dir / "conformal_intervals.json")
    return metrics


if __name__ == "__main__":
    main()
