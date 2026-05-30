from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils.io import write_table

# Short prefix used to build scenario column labels.
_SCENARIO_ABBREV: dict[str, str] = {
    "seed": "seed",
    "history_fraction": "hist",
    "feature_drop": "drop",
    "feature_noise": "noise",
}


def _scenario_labels(df: pd.DataFrame) -> pd.Series:
    """Human-readable label combining scenario type and value."""
    prefix = df["scenario"].map(_SCENARIO_ABBREV).fillna(df["scenario"])
    return prefix + "=" + df["scenario_value"].astype(str)


def build_model_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    """Aggregate split-level metrics into a comparison table."""
    agg_spec: dict[str, tuple[str, str]] = {
        "mean_mae": ("mae", "mean"),
        "mean_rmse": ("rmse", "mean"),
        "mean_mape": ("mape", "mean"),
        "mean_smape": ("smape", "mean"),
        "std_rmse": ("rmse", "std"),
        "std_mae": ("mae", "std"),
    }
    if "mase" in metrics.columns:
        agg_spec["mean_mase"] = ("mase", "mean")
        agg_spec["std_mase"] = ("mase", "std")
    summary = (
        metrics.groupby("model_name")
        .agg(**agg_spec)
        .reset_index()
        .sort_values("mean_rmse")
    )
    fill_cols = [col for col in ["std_rmse", "std_mae", "std_mase"] if col in summary.columns]
    summary[fill_cols] = summary[fill_cols].fillna(0.0)
    summary["cv_rmse"] = summary["std_rmse"] / summary["mean_rmse"].replace(0, 1.0)
    return summary


def build_segment_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate metrics by demand volatility segments."""
    rows: list[dict[str, object]] = []
    for (model_name, segment), group in predictions.groupby(["model_name", "segment"]):
        abs_error = (group["actual"] - group["prediction"]).abs()
        rows.append(
            {
                "model_name": model_name,
                "segment": segment,
                "mae": abs_error.mean(),
                "rmse": ((group["actual"] - group["prediction"]) ** 2).mean() ** 0.5,
                "n_obs": len(group),
            }
        )
    return pd.DataFrame(rows).sort_values(["segment", "rmse"])


def save_tables(
    model_summary: pd.DataFrame,
    segment_summary: pd.DataFrame,
    stability_summary: pd.DataFrame,
    segment_stability: pd.DataFrame,
    output_tables_dir: Path,
) -> None:
    """Persist core tabular artifacts."""
    write_table(model_summary, output_tables_dir / "model_comparison.csv")
    write_table(segment_summary, output_tables_dir / "segment_comparison.csv")
    write_table(stability_summary, output_tables_dir / "stability_summary.csv")
    write_table(segment_stability, output_tables_dir / "segment_stability.csv")


def plot_fold_metrics(metrics: pd.DataFrame, output_path: Path) -> None:
    """Bar chart (mean ± SD across folds) and optional per-fold line for each model."""
    model_order = (
        metrics.groupby("model_name")["rmse"].mean().sort_values().index.tolist()
    )
    n_splits = metrics["split_id"].nunique()
    n_cols = 2 if n_splits > 1 else 1
    fig, axes = plt.subplots(1, n_cols, figsize=(7 * n_cols, 5))
    if n_cols == 1:
        axes = [axes]

    sns.barplot(
        data=metrics, x="model_name", y="rmse", order=model_order,
        errorbar="sd", ax=axes[0],
    )
    axes[0].set_title("Mean RMSE by Model" + (" (error bar = ±1 SD across folds)" if n_splits > 1 else ""))
    axes[0].set_xlabel("")
    axes[0].set_ylabel("RMSE")
    axes[0].tick_params(axis="x", rotation=20)

    if n_splits > 1:
        sns.lineplot(
            data=metrics, x="split_id", y="rmse", hue="model_name",
            hue_order=model_order, marker="o", ax=axes[1],
        )
        axes[1].set_title("RMSE per Fold")
        axes[1].set_xlabel("Fold")
        axes[1].set_ylabel("RMSE")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_error_distribution(predictions: pd.DataFrame, output_path: Path) -> None:
    """Box plot of absolute error distribution per model."""
    plot_frame = predictions.copy()
    plot_frame["absolute_error"] = (plot_frame["actual"] - plot_frame["prediction"]).abs()
    model_order = (
        plot_frame.groupby("model_name")["absolute_error"].median().sort_values().index.tolist()
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=plot_frame, x="model_name", y="absolute_error", order=model_order, ax=ax)
    ax.set_title("Absolute Error Distribution by Model")
    ax.set_xlabel("")
    ax.set_ylabel("Absolute error")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_segment_rmse(segment_summary: pd.DataFrame, output_path: Path) -> None:
    """Grouped bar chart of RMSE by demand segment and model."""
    model_order = (
        segment_summary.groupby("model_name")["rmse"].mean().sort_values().index.tolist()
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=segment_summary, x="segment", y="rmse", hue="model_name",
                hue_order=model_order, ax=ax)
    ax.set_title("RMSE by Demand Segment")
    ax.set_xlabel("Segment")
    ax.set_ylabel("RMSE")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_actual_vs_prediction(predictions: pd.DataFrame, output_path: Path, top_n_series: int) -> None:
    """Grid of actual vs predicted time series for several series × models."""
    sampled_series = sorted(predictions["series_id"].drop_duplicates().head(top_n_series).tolist())
    plot_frame = predictions[predictions["series_id"].isin(sampled_series)].copy()
    model_order = sorted(plot_frame["model_name"].unique().tolist())
    # Explicit sort so facet row/col order matches groupby iteration order.
    plot_frame = plot_frame.sort_values(["model_name", "series_id", "date"])
    g = sns.relplot(
        data=plot_frame,
        x="date",
        y="actual",
        col="series_id",
        row="model_name",
        row_order=model_order,
        col_order=sampled_series,
        kind="line",
        height=2.5,
        aspect=1.6,
        facet_kws={"sharey": False, "sharex": True},
    )
    for ax, (_, group) in zip(g.axes.flat, plot_frame.groupby(["model_name", "series_id"])):
        ax.plot(group["date"], group["prediction"], linestyle="--", color="tab:orange", label="prediction")
    g.axes.flat[0].legend(["actual", "prediction"], loc="upper left", fontsize=7)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()


def plot_feature_importance(feature_importance: pd.DataFrame, output_path: Path, top_n: int = 20) -> None:
    """Horizontal bar chart of top feature importances (averaged across models and folds)."""
    if feature_importance.empty:
        return
    top = (
        feature_importance.groupby("feature", as_index=False)["importance"]
        .mean()
        .sort_values("importance", ascending=False)
        .head(top_n)
    )
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(data=top, x="importance", y="feature", ax=ax)
    ax.set_title("Feature Importance (mean across models and folds)")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_stability_heatmap(scenario_stability: pd.DataFrame, output_path: Path) -> None:
    """Heatmap of RMSE per model × individual perturbation scenario.

    Colour encodes relative rank within each scenario (1.0 = best model in that
    scenario), while the annotation shows the absolute RMSE value.
    """
    if scenario_stability.empty:
        return
    df = scenario_stability.copy()
    df["scenario_label"] = _scenario_labels(df)
    df = df.sort_values(["scenario", "scenario_value"])
    label_order = df["scenario_label"].drop_duplicates().tolist()

    pivot = df.pivot_table(
        index="model_name", columns="scenario_label", values="mean_rmse", fill_value=np.nan,
    )[label_order]
    # Normalise column-wise: colour shows which model is best in each scenario.
    norm_pivot = pivot.div(pivot.min(axis=0))

    fig_w = max(9, len(label_order) * 1.6)
    fig_h = max(4, len(pivot) * 0.9)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(
        norm_pivot,
        annot=pivot.round(3),
        fmt=".3f",
        cmap="YlOrRd",
        ax=ax,
        linewidths=0.5,
        cbar_kws={"label": "Relative RMSE (1.0 = best in scenario)"},
    )
    ax.set_title(
        "RMSE by Model and Perturbation Scenario\n"
        "(colour = relative rank; annotation = absolute RMSE)"
    )
    ax.set_xlabel("Scenario")
    ax.set_ylabel("Model")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_rank_stability(scenario_stability: pd.DataFrame, output_path: Path) -> None:
    """Rank heatmap: model rows × scenario columns, cell value and colour = rank (1 = best)."""
    if scenario_stability.empty or "rank" not in scenario_stability.columns:
        return
    df = scenario_stability.copy()
    df["scenario_label"] = _scenario_labels(df)
    df = df.sort_values(["scenario", "scenario_value"])
    label_order = df["scenario_label"].drop_duplicates().tolist()

    pivot = df.pivot_table(
        index="model_name", columns="scenario_label", values="rank", fill_value=np.nan,
    )[label_order]
    # Sort rows so the most stable (lowest mean rank) model appears first.
    pivot = pivot.loc[pivot.mean(axis=1).sort_values().index]

    n_models = len(pivot)
    fig_w = max(9, len(label_order) * 1.6)
    fig_h = max(4, n_models * 0.9)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".0f",
        cmap="RdYlGn_r",  # green = low rank number = best
        vmin=1,
        vmax=n_models,
        ax=ax,
        linewidths=0.5,
        cbar_kws={"label": "Rank (1 = lowest RMSE)"},
    )
    ax.set_title(
        "Model Rank Stability Across Perturbation Scenarios\n"
        "(green = best rank, red = worst rank)"
    )
    ax.set_xlabel("Scenario")
    ax.set_ylabel("Model")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_cv_comparison(scenario_stability: pd.DataFrame, output_path: Path) -> None:
    """Bar chart of each model's CV of RMSE across all perturbation scenarios.

    This is the headline robustness metric: lower CV means the model maintains
    consistent accuracy regardless of perturbations.
    """
    if scenario_stability.empty:
        return
    summary = (
        scenario_stability.groupby("model_name")["mean_rmse"]
        .agg(cv=lambda x: float(x.std() / x.mean()) if x.mean() > 0 else 0.0)
        .reset_index()
        .sort_values("cv")
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=summary, x="model_name", y="cv", order=summary["model_name"].tolist(), ax=ax)
    ax.set_title("Robustness: CV of RMSE Across Perturbation Scenarios\n(lower = more stable)")
    ax.set_xlabel("Model")
    ax.set_ylabel("Coefficient of Variation of RMSE")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _model_with_lowest_cv_rmse(scenario_stability: pd.DataFrame) -> str:
    if scenario_stability.empty:
        return "n/a"
    cv = (
        scenario_stability.groupby("model_name")["mean_rmse"]
        .agg(lambda x: float(x.std() / x.mean()) if x.mean() else float("inf"))
        .sort_values()
    )
    return str(cv.index[0]) if len(cv) else "n/a"


_RU = {
    "title": "Анализ устойчивости моделей прогнозирования спроса — автоматический отчёт",
    "intro": "_Документ перегенерируется при каждом запуске pipeline. Таблицы и графики хранятся в `outputs/tables/` и `outputs/figures/`._",
    "headline": "1. Краткие выводы",
    "setup": "2. Эксперимент",
    "comparison": "3. Сравнение моделей (точечные оценки)",
    "wrmsse": "3.1. WRMSSE (официальная метрика M5)",
    "boot": "3.2. Bootstrap 95% доверительные интервалы по RMSE (ресэмпл серий)",
    "boot_ref": "_Forest plot: `figures/bootstrap_rmse.png`._",
    "m5": "3.3. Сравнение с опубликованными результатами M5",
    "sig": "4. Статистическая значимость",
    "dm": "4.1. Diebold–Mariano (squared loss, HLN-correction)",
    "wlx": "4.2. Wilcoxon signed-rank (per-series MAE)",
    "fr": "4.3. Friedman + Nemenyi критическая дистанция",
    "fr_ref": "_Diagram: `figures/mcb_diagram.png`._",
    "stab": "5. Устойчивость к возмущениям",
    "stab_index": "5.3. Сводный индекс устойчивости (точность × робастность)",
    "stab_practical": "5.4. Формальный критерий «практической устойчивости» (§1 методологии)",
    "seg": "6. Сегментный анализ (calm vs volatile)",
    "seg_time": "6.1. Регимы по времени (rolling-CV)",
    "seg_corr": "6.2. Корреляция Спирмена: CV серии ↔ её RMSE",
    "seg_quant": "6.3. Чувствительность к выбору квантиля сегментации",
    "prob": "7. Вероятностный прогноз",
    "diag": "8. Диагностика остатков",
    "horizon": "9. Кросс-горизонт",
    "drift": "10. Дрифт фич train→test",
    "regime_break": "11.1. Ошибка прогноза по режимам волатильности",
    "regimes": "11. Скрытые регимы рынка (HMM)",
    "breaks": "12. Структурные сломы",
    "hier": "13. Иерархическая реконсиляция (MinT)",
    "recover": "14. Восстановление после шоков",
    "cost": "15. Бизнес-стоимость прогноза",
    "lim": "16. Ограничения работы",
    "repro": "17. Воспроизводимость",
}

_EN = {
    "title": "Demand Forecasting Stability Research — Autogenerated Report",
    "intro": "_This document is regenerated by every pipeline run. Tables and figures live in `outputs/tables/` and `outputs/figures/`._",
    "headline": "1. Headline findings",
    "setup": "2. Experimental setup",
    "comparison": "3. Model comparison (point estimates)",
    "wrmsse": "3.1. WRMSSE (M5 official metric)",
    "boot": "3.2. Bootstrap 95% CI on RMSE (resampling series)",
    "boot_ref": "_See `figures/bootstrap_rmse.png` for the forest plot._",
    "m5": "3.3. Comparison against published M5 numbers",
    "sig": "4. Statistical significance",
    "dm": "4.1. Diebold–Mariano (squared-loss, HLN-corrected)",
    "wlx": "4.2. Wilcoxon signed-rank (per-series MAE)",
    "fr": "4.3. Friedman + Nemenyi critical distance",
    "fr_ref": "_See `figures/mcb_diagram.png` for the critical-difference visualisation._",
    "stab": "5. Stability across perturbations",
    "stab_index": "5.3. Composite stability index (accuracy × robustness)",
    "stab_practical": "5.4. Formal \"practically stable\" criterion (methodology §1)",
    "seg": "6. Segment analysis (calm vs volatile)",
    "seg_time": "6.1. Time-window volatility regimes",
    "seg_corr": "6.2. Spearman correlation: series CV ↔ per-series RMSE",
    "seg_quant": "6.3. Sensitivity to volatility-quantile cutoff",
    "prob": "7. Probabilistic forecasting",
    "diag": "8. Residual diagnostics",
    "horizon": "9. Cross-horizon analysis",
    "drift": "10. Train→test feature drift",
    "regime_break": "11.1. Forecast error by volatility regime",
    "regimes": "11. Hidden market regimes (HMM)",
    "breaks": "12. Structural breaks",
    "hier": "13. Hierarchical reconciliation (MinT)",
    "recover": "14. Recovery after shocks",
    "cost": "15. Business cost of forecasts",
    "lim": "16. Limitations",
    "repro": "17. Reproducibility",
}


def write_report(
    *,
    dataset_source: str,
    config: dict,
    dataset_summary: dict,
    model_summary: pd.DataFrame,
    stability_summary: pd.DataFrame,
    segment_stability: pd.DataFrame,
    bootstrap_rmse: pd.DataFrame | None,
    dm_table: pd.DataFrame | None,
    wilcoxon_table: pd.DataFrame | None,
    nemenyi: dict | None,
    wrmsse: pd.DataFrame | None,
    residual_stats: pd.DataFrame | None,
    regime_metrics: pd.DataFrame | None,
    vol_corr: pd.DataFrame | None,
    scenario_stability: pd.DataFrame | None,
    quantile_artifacts: dict | None,
    output_path: Path,
    extras: dict | None = None,
    language: str = "en",
) -> None:
    """Write a thesis-grade autogenerated markdown report.

    ``extras`` may contain optional sections — keys that the function knows
    about: ``m5_benchmarks``, ``horizon_ranks``, ``drift``, ``regimes``,
    ``regime_breakdown``, ``breaks``, ``hierarchy``, ``recovery``, ``cost``,
    ``conformal``, ``crps``, ``power_analysis``, ``data_quality``,
    ``permutation``, ``quantile_sweep``, ``stability_index``,
    ``practical_stability``.
    """
    extras = extras or {}
    L = _RU if language == "ru" else _EN
    best_by_rmse = model_summary.iloc[0]["model_name"] if not model_summary.empty else "n/a"
    most_stable_by_rank = (
        stability_summary.sort_values("rank_std").iloc[0]["model_name"]
        if not stability_summary.empty and "rank_std" in stability_summary.columns
        else "n/a"
    )
    most_robust_by_cv = (
        _model_with_lowest_cv_rmse(scenario_stability) if scenario_stability is not None else "n/a"
    )

    bt = config.get("backtesting", {})
    stability_cfg = config.get("stability", {})
    is_ru = language == "ru"

    def t(en: str, ru: str) -> str:
        return ru if is_ru else en

    lines: list[str] = []
    lines += [
        f"# {L['title']}",
        "",
        L["intro"],
        "",
        f"## {L['headline']}",
        "",
    ]
    n_series = dataset_summary["n_series"]
    n_rows = dataset_summary["n_rows"]
    if not model_summary.empty and "mean_rmse" in model_summary.columns:
        best_rmse = float(model_summary.iloc[0]["mean_rmse"])
        best_mase = float(model_summary.iloc[0].get("mean_mase", float("nan")))
        worst_rmse = float(model_summary.iloc[-1]["mean_rmse"])
        improvement = (worst_rmse - best_rmse) / max(worst_rmse, 1e-9) * 100
    else:
        best_rmse = best_mase = worst_rmse = improvement = float("nan")

    summary_phrase = t(
        f"On `{dataset_source}` ({n_series} series, {n_rows} rows; {dataset_summary['date_min']} → {dataset_summary['date_max']}) "
        f"the best forecaster is **`{best_by_rmse}`** with mean RMSE = **{best_rmse:.3f}** "
        f"and MASE = {best_mase:.3f} (lower is better). It improves over the weakest enabled model by **{improvement:.1f}%** in RMSE. "
        f"The most rank-stable model under perturbations is **`{most_stable_by_rank}`**, "
        f"the most variability-robust (lowest CV of RMSE across scenarios) is **`{most_robust_by_cv}`**.",
        f"На наборе `{dataset_source}` ({n_series} серий, {n_rows} строк; {dataset_summary['date_min']} → {dataset_summary['date_max']}) "
        f"лучшая модель — **`{best_by_rmse}`** с RMSE = **{best_rmse:.3f}** и MASE = {best_mase:.3f}. "
        f"Она опережает худшую включённую модель на **{improvement:.1f}%** по RMSE. "
        f"По устойчивости рангов под возмущениями лидирует **`{most_stable_by_rank}`**, "
        f"по минимальной CV(RMSE) среди сценариев — **`{most_robust_by_cv}`**.",
    )
    lines += [summary_phrase, ""]

    stab_index = extras.get("stability_index")
    if isinstance(stab_index, pd.DataFrame) and not stab_index.empty:
        top = stab_index.iloc[0]
        lines += [
            t(
                f"**Integrated answer.** Combining accuracy and robustness into one composite "
                f"stability index (50/50), the best overall trade-off is **`{top['model_name']}`** "
                f"(index = {float(top['stability_index']):.3f}; higher is better) — see §5.3.",
                f"**Интегральный ответ.** При сведении точности и робастности в единый индекс "
                f"устойчивости (50/50) лучший компромисс даёт **`{top['model_name']}`** "
                f"(индекс = {float(top['stability_index']):.3f}; больше = лучше) — см. §5.3.",
            ),
            "",
        ]
    practical = extras.get("practical_stability")
    if isinstance(practical, pd.DataFrame) and not practical.empty and "practically_stable" in practical.columns:
        stable_models = practical.loc[practical["practically_stable"], "model_name"].tolist()
        stable_str = ", ".join(f"`{m}`" for m in stable_models) if stable_models else t("none", "нет")
        lines += [
            t(
                f"**Practically stable** models (all four methodology §1 conditions met): {stable_str} — see §5.4.",
                f"**Практически устойчивые** модели (выполнены все 4 условия §1 методологии): {stable_str} — см. §5.4.",
            ),
            "",
        ]

    if "data_quality" in extras and isinstance(extras["data_quality"], dict):
        dq = extras["data_quality"]
        lines += [
            "**" + t("Data quality:", "Качество данных:") + "** ",
            f"- {t('zero ratio', 'доля нулей')}: {dq.get('zero_ratio', 0):.1%}",
            f"- {t('mean series length', 'средняя длина серии')}: {dq.get('mean_length', 0):.0f}",
            f"- {t('intermittency taxonomy', 'таксономия SBC')}: {dq.get('taxonomy', {})}",
            "",
        ]

    if "power_analysis" in extras:
        pa = extras["power_analysis"]
        lines += [
            t(
                f"**Power note:** the dataset has {n_series} series; Friedman/Nemenyi critical "
                f"distance at α=0.05 is **{pa.get('critical_distance', float('nan')):.3f}** mean-rank units. "
                f"To detect a difference of 1 rank with the same number of models you would need "
                f"≈ **{pa.get('recommended_n_series', float('nan')):.0f}** series.",
                f"**Замечание о мощности:** в наборе {n_series} серий; критическая дистанция Nemenyi "
                f"при α=0.05 = **{pa.get('critical_distance', float('nan')):.3f}** ранг-единиц. "
                f"Для отделимости моделей на 1 ранг при том же числе моделей нужно "
                f"≈ **{pa.get('recommended_n_series', float('nan')):.0f}** серий.",
            ),
            "",
        ]

    lines += [
        f"## {L['setup']}",
        "",
        f"- {t('Backtesting strategy', 'Стратегия бэктеста')}: **{bt.get('strategy', 'rolling')}**, "
        f"n_splits = {bt.get('n_splits')}, horizon = {bt.get('horizon')}, "
        f"step = {bt.get('step')}, train_window = {bt.get('train_window')}.",
        f"- {t('Models enabled', 'Включённые модели')}: " + ", ".join(f"`{m}`" for m in config["models"].get("enabled", [])),
        f"- {t('Stability scenarios', 'Сценарии устойчивости')}: seeds {stability_cfg.get('seeds')}, "
        f"history_fractions {stability_cfg.get('history_fractions')}, "
        f"feature_drops {stability_cfg.get('feature_groups_to_drop')}, "
        f"noise_levels {stability_cfg.get('noise_levels')}, "
        f"shocks: {[s.get('kind') for s in stability_cfg.get('shocks', []) or []] or 'none'}.",
        "",
        f"## {L['comparison']}",
        "",
        t("**Table 3.1.** Per-model aggregated metrics.", "**Таблица 3.1.** Метрики моделей в агрегате."),
        "",
        dataframe_to_markdown(model_summary),
        "",
    ]
    if wrmsse is not None and not wrmsse.empty:
        lines += [
            f"### {L['wrmsse']}",
            "",
            t("**Table 3.2.** WRMSSE per model (lower = better).", "**Таблица 3.2.** WRMSSE моделей (меньше = лучше)."),
            "",
            dataframe_to_markdown(wrmsse),
            "",
        ]
    if bootstrap_rmse is not None and not bootstrap_rmse.empty:
        lines += [
            f"### {L['boot']}",
            "",
            t("**Table 3.3.** Mean RMSE with 95% bootstrap CI computed by series resampling.",
              "**Таблица 3.3.** Средний RMSE с 95% bootstrap CI ресэмплом серий."),
            "",
            dataframe_to_markdown(bootstrap_rmse),
            "",
            L["boot_ref"],
            "",
        ]
    if "m5_benchmarks" in extras:
        lines += [
            f"### {L['m5']}",
            "",
            t("**Table 3.4.** Best model placed alongside published M5 numbers (level-12, item-store).",
              "**Таблица 3.4.** Лучшая модель в сравнении с опубликованными числами M5."),
            "",
            dataframe_to_markdown(extras["m5_benchmarks"]),
            "",
        ]

    lines += [f"## {L['sig']}", ""]
    if dm_table is not None and not dm_table.empty:
        sig_dm = dm_table[dm_table["p_value"] < 0.05]
        insufficient = (dm_table["winner"] == "insufficient_sample").sum() if "winner" in dm_table.columns else 0
        lines += [
            f"### {L['dm']}",
            "",
            dataframe_to_markdown(dm_table.head(20)),
            "",
            t(f"- **{len(sig_dm)}** of {len(dm_table)} pairwise tests reject equal accuracy at α=0.05.",
              f"- **{len(sig_dm)}** из {len(dm_table)} парных тестов отвергли равную точность при α=0.05."),
        ]
        if insufficient:
            lines += [t(
                f"- {insufficient} pairs flagged as `insufficient_sample` (n_obs too small for a stable HLN-corrected DM).",
                f"- {insufficient} пар помечены как `insufficient_sample` (выборки слишком малы для устойчивого HLN-DM).",
            )]
        lines.append("")
    if wilcoxon_table is not None and not wilcoxon_table.empty:
        sig_w = wilcoxon_table[wilcoxon_table["p_value"] < 0.05]
        lines += [
            f"### {L['wlx']}",
            "",
            dataframe_to_markdown(wilcoxon_table.head(20)),
            "",
            t(f"- **{len(sig_w)}** of {len(wilcoxon_table)} pairs differ significantly at α=0.05.",
              f"- **{len(sig_w)}** из {len(wilcoxon_table)} пар различаются значимо при α=0.05."),
            "",
        ]
    if nemenyi and isinstance(nemenyi.get("mean_ranks"), pd.DataFrame) and not nemenyi["mean_ranks"].empty:
        lines += [
            f"### {L['fr']}",
            "",
            f"- Friedman p-value: **{nemenyi['friedman_p']:.4g}**",
            t(f"- Nemenyi critical distance (α=0.05): **{nemenyi['critical_distance']:.3f}**",
              f"- Критическая дистанция Nemenyi (α=0.05): **{nemenyi['critical_distance']:.3f}**"),
            "",
            t("**Table 4.1.** Mean ranks across series.", "**Таблица 4.1.** Средние ранги по сериям."),
            "",
            dataframe_to_markdown(nemenyi["mean_ranks"]),
            "",
            L["fr_ref"],
            "",
        ]

    lines += [
        f"## {L['stab']}",
        "",
        t("**Table 5.1.** Aggregated stability across perturbation scenarios. Lower CV(RMSE) and lower rank_std are better.",
          "**Таблица 5.1.** Агрегаты устойчивости по сценариям. Меньше CV(RMSE) и rank_std — лучше."),
        "",
        dataframe_to_markdown(stability_summary),
        "",
        t("Per-scenario detail: `tables/scenario_stability.csv`. Heatmap: `figures/stability_heatmap.png`. "
          "Rank evolution: `figures/rank_stability.png`. CV summary: `figures/cv_comparison.png`.",
          "Детально по сценариям: `tables/scenario_stability.csv`. Тепловая карта: `figures/stability_heatmap.png`. "
          "Эволюция рангов: `figures/rank_stability.png`. CV-сводка: `figures/cv_comparison.png`."),
        "",
    ]
    if scenario_stability is not None and not scenario_stability.empty:
        # Δ vs baseline ("seed_baseline" if exists, else best mean rmse).
        base_lookup = scenario_stability.groupby("model_name")["mean_rmse"].min().rename("baseline_rmse")
        delta = scenario_stability.merge(base_lookup, on="model_name")
        delta["rmse_delta_pct"] = (delta["mean_rmse"] - delta["baseline_rmse"]) / delta["baseline_rmse"].replace(0, 1.0) * 100
        worst = (
            delta.groupby(["model_name", "scenario"])["rmse_delta_pct"].max()
            .reset_index().sort_values("rmse_delta_pct", ascending=False).head(15)
        )
        lines += [
            t("**Table 5.2.** Worst Δ-RMSE (%) per scenario type vs the model's best (baseline) scenario.",
              "**Таблица 5.2.** Наихудшее Δ-RMSE (%) по типу сценария относительно лучшего у модели."),
            "",
            dataframe_to_markdown(worst),
            "",
        ]

    if isinstance(stab_index, pd.DataFrame) and not stab_index.empty:
        lines += [
            f"### {L['stab_index']}",
            "",
            t("**Table 5.3.** Composite stability index = 50% accuracy score + 50% robustness score "
              "(robustness penalises CV of RMSE across perturbations and rank spread). Higher = better.",
              "**Таблица 5.3.** Сводный индекс устойчивости = 50% оценка точности + 50% оценка робастности "
              "(робастность штрафует CV(RMSE) по возмущениям и разброс рангов). Больше = лучше."),
            "",
            dataframe_to_markdown(stab_index),
            "",
        ]
    if isinstance(practical, pd.DataFrame) and not practical.empty:
        lines += [
            f"### {L['stab_practical']}",
            "",
            t("**Table 5.4.** Per-model evaluation of the four §1 conditions "
              "(top-3 Nemenyi rank, CV(RMSE) ≤ median, worst-fold degradation < 15%, "
              "volatile-segment degradation ≤ 5%). `practically_stable` = all four hold.",
              "**Таблица 5.4.** Проверка четырёх условий §1 по моделям "
              "(топ-3 ранг Nemenyi, CV(RMSE) ≤ медианы, worst-fold деградация < 15%, "
              "деградация на volatile-сегменте ≤ 5%). `practically_stable` = все четыре выполнены."),
            "",
            dataframe_to_markdown(practical),
            "",
        ]

    lines += [
        f"## {L['seg']}",
        "",
        t("**Table 6.1.** Per-segment metrics with deltas vs the model's calm baseline.",
          "**Таблица 6.1.** Сегментные метрики с дельтами от calm-baseline модели."),
        "",
        dataframe_to_markdown(segment_stability),
        "",
    ]
    if regime_metrics is not None and not regime_metrics.empty:
        lines += [f"### {L['seg_time']}", "", dataframe_to_markdown(regime_metrics), ""]
    if vol_corr is not None and not vol_corr.empty:
        lines += [f"### {L['seg_corr']}", "", dataframe_to_markdown(vol_corr), ""]
    if "quantile_sweep" in extras and isinstance(extras["quantile_sweep"], pd.DataFrame) and not extras["quantile_sweep"].empty:
        lines += [
            f"### {L['seg_quant']}",
            "",
            t("RMSE per (model, segment) at several volatility-quantile cut-offs.",
              "RMSE по (модель, сегмент) при разных порогах квантиля волатильности."),
            "",
            dataframe_to_markdown(extras["quantile_sweep"]),
            "",
        ]

    has_pinball = (quantile_artifacts and isinstance(quantile_artifacts.get("pinball"), pd.DataFrame)
                   and not quantile_artifacts["pinball"].empty)
    conformal = extras.get("conformal")
    has_conformal = isinstance(conformal, dict) and conformal.get("empirical_coverage") is not None
    crps_val = extras.get("crps")
    has_crps = isinstance(crps_val, (int, float)) and np.isfinite(crps_val)
    if has_pinball or has_conformal or has_crps:
        lines += [f"## {L['prob']}", ""]
    if has_pinball:
        lines += [
            t("**Table 7.1.** Pinball loss & empirical coverage of the quantile GBM.",
              "**Таблица 7.1.** Pinball loss и эмпирическое покрытие квантильного GBM."),
            "",
            dataframe_to_markdown(quantile_artifacts["pinball"]),
            "",
            t(f"_n_obs = {quantile_artifacts.get('n_obs', 'n/a')}; calibration plot: `figures/quantile_calibration.png`._",
              f"_n_obs = {quantile_artifacts.get('n_obs', 'n/a')}; график калибровки: `figures/quantile_calibration.png`._"),
            "",
        ]
    if has_conformal:
        c = conformal
        lines += [
            t("**Conformal prediction (split):**", "**Conformal prediction (split):**"),
            f"- target_coverage = {c.get('target_coverage', float('nan')):.2f}, "
            f"empirical_coverage = {c.get('empirical_coverage', float('nan')):.3f}, "
            f"mean_width = {c.get('mean_width', float('nan')):.3f}",
            "",
        ]
    if has_crps:
        lines += [
            f"- CRPS = **{crps_val:.4f}** "
            + t("(quantile-grid estimate)", "(оценка по сетке квантилей)"),
            "",
        ]

    if residual_stats is not None and not residual_stats.empty:
        n_autocorr = int((residual_stats["ljung_box_pvalue"] < 0.05).sum())
        n_hetero = int((residual_stats["het_pvalue"] < 0.05).sum())
        lines += [
            f"## {L['diag']}",
            "",
            dataframe_to_markdown(residual_stats),
            "",
            t(f"- Ljung-Box rejects independence in **{n_autocorr}/{len(residual_stats)}** models.",
              f"- Ljung-Box отвергает независимость остатков у **{n_autocorr}/{len(residual_stats)}** моделей."),
            t(f"- Breusch-Pagan rejects homoscedasticity in **{n_hetero}/{len(residual_stats)}** models.",
              f"- Breusch-Pagan отвергает гомоскедастичность у **{n_hetero}/{len(residual_stats)}** моделей."),
            "",
            "_`figures/residual_diagnostics.png`_",
            "",
        ]

    if "horizon_ranks" in extras and isinstance(extras["horizon_ranks"], pd.DataFrame) and not extras["horizon_ranks"].empty:
        lines += [
            f"## {L['horizon']}",
            "",
            t("Mean rank by model at each horizon.", "Средний ранг модели на каждом горизонте."),
            "",
            dataframe_to_markdown(extras["horizon_ranks"]),
            "",
        ]

    if "drift" in extras and isinstance(extras["drift"], pd.DataFrame) and not extras["drift"].empty:
        worst = extras["drift"].head(15)
        lines += [
            f"## {L['drift']}",
            "",
            t("Top features by Population Stability Index (PSI). Severity ≥ 0.25 = significant drift.",
              "Топ фич по PSI. Severity ≥ 0.25 — значимый дрифт."),
            "",
            dataframe_to_markdown(worst),
            "",
        ]

    if "regimes" in extras and isinstance(extras["regimes"], pd.DataFrame) and not extras["regimes"].empty:
        lines += [
            f"## {L['regimes']}",
            "",
            t("Per-series Markov-switching fit (low- vs high-variance regime).",
              "Markov-switching по сериям (низко- и высоковариативный режимы)."),
            "",
            dataframe_to_markdown(extras["regimes"].head(20)),
            "",
        ]
        regime_break = extras.get("regime_breakdown")
        if isinstance(regime_break, pd.DataFrame) and not regime_break.empty:
            lines += [
                f"### {L['regime_break']}",
                "",
                t("Forecast RMSE bucketed by the volatility regime in effect at the forecast origin "
                  "(`volatility_penalty` = high-var RMSE − low-var RMSE; smaller = more regime-robust).",
                  "RMSE прогноза в разбивке по режиму волатильности на момент прогноза "
                  "(`volatility_penalty` = RMSE в высоковолатильном − в спокойном; меньше = устойчивее к режиму)."),
                "",
                dataframe_to_markdown(regime_break),
                "",
            ]

    if "breaks" in extras and isinstance(extras["breaks"], pd.DataFrame) and not extras["breaks"].empty:
        lines += [
            f"## {L['breaks']}",
            "",
            t("CUSUM and binary-segmentation break detection per series (top 20).",
              "CUSUM и binary-segmentation по сериям (топ-20)."),
            "",
            dataframe_to_markdown(extras["breaks"].head(20)),
            "",
        ]

    if "hierarchy" in extras and isinstance(extras["hierarchy"], pd.DataFrame) and not extras["hierarchy"].empty:
        lines += [
            f"## {L['hier']}",
            "",
            t("MinT reconciliation gain on bottom-level RMSE.",
              "Выигрыш MinT-реконсиляции на bottom-level RMSE."),
            "",
            dataframe_to_markdown(extras["hierarchy"]),
            "",
        ]

    if "recovery" in extras and isinstance(extras["recovery"], pd.DataFrame) and not extras["recovery"].empty:
        lines += [
            f"## {L['recover']}",
            "",
            t("Steps until each model's per-step error returns to — and stays within — 110% of its "
              "no-shock baseline after a shock strikes the forecast window (`recovered_step`; "
              "0 = never knocked out of tolerance, -1 = still recovering at horizon end).",
              "Сколько шагов нужно модели, чтобы пошаговая ошибка вернулась и осталась в пределах 110% "
              "baseline после шока в окне прогноза (`recovered_step`; 0 = не выходила за допуск, "
              "-1 = не восстановилась к концу горизонта)."),
            "",
            dataframe_to_markdown(extras["recovery"]),
            "",
            "_`figures/recovery_curves.png`_",
            "",
        ]

    if "cost" in extras and isinstance(extras["cost"], pd.DataFrame) and not extras["cost"].empty:
        lines += [
            f"## {L['cost']}",
            "",
            t("Cost-aware loss with default 1:4 overstock-vs-understock ratio.",
              "Cost-aware loss с дефолтным соотношением 1:4 overstock/understock."),
            "",
            dataframe_to_markdown(extras["cost"]),
            "",
        ]

    if "permutation" in extras and isinstance(extras["permutation"], pd.DataFrame) and not extras["permutation"].empty:
        lines += [
            t("**Permutation importance (top 15) with bootstrap CI.**",
              "**Permutation importance (топ-15) с bootstrap CI.**"),
            "",
            dataframe_to_markdown(extras["permutation"].head(15)),
            "",
        ]

    lines += [
        f"## {L['lim']}",
        "",
        t(
            "- Single primary horizon (28 days). Cross-horizon results, when present, are in the dedicated section.",
            "- Базовый горизонт — 28 дней. Кросс-горизонт раскрыт в отдельной секции, если включён.",
        ),
        t(
            "- Volatility segmentation depends on a chosen quantile cutoff; sensitivity sweep is reported separately.",
            "- Сегментация по CV зависит от выбора квантиля; sensitivity-сводка приводится отдельно.",
        ),
        t(
            "- Synthetic shocks reproduce the *shape* of regime breaks, not their economic origin.",
            "- Синтетические шоки воспроизводят форму регимных сломов, не их экономическую природу.",
        ),
        t(
            "- Statistical baselines use fixed orders; per-series auto-ARIMA would tighten numbers but is far slower.",
            "- Statistical baselines работают с фиксированными порядками; auto-ARIMA даст лучшее число ценой ×10 wall-time.",
        ),
        "",
        f"## {L['repro']}",
        "",
        f"- {t('Run config snapshot', 'Снимок конфига')}: `outputs/run_config.json`",
        f"- {t('Random seed', 'Сид')}: `{config['project'].get('seed')}`",
        f"- {t('Lock file', 'Lock-файл')}: `requirements-lock.txt`",
        f"- {t('Pipeline log', 'Лог')}: `outputs/logs/pipeline.log`",
        f"- {t('Provenance', 'Провенанс')}: `outputs/provenance.json` "
        + t("(git SHA, Python, OS).", "(git SHA, Python, OS)."),
        "",
        t(
            "_Regenerate with `make run-thesis` (or `python scripts/run_pipeline.py --config <path>`)._",
            "_Перегенерация: `make run-thesis` (или `python scripts/run_pipeline.py --config <path>`)._",
        ),
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def dataframe_to_markdown(frame: pd.DataFrame) -> str:
    """Convert a dataframe to a lightweight markdown table without optional dependencies."""
    if frame.empty:
        return "_No data_"
    display = frame.copy().round(4)
    headers = [str(column) for column in display.columns]
    separator = ["---"] * len(headers)
    rows = ["| " + " | ".join(headers) + " |", "| " + " | ".join(separator) + " |"]
    for _, row in display.iterrows():
        rows.append("| " + " | ".join(str(value) for value in row.tolist()) + " |")
    return "\n".join(rows)
