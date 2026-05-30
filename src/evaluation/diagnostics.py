"""Residual diagnostics for thesis-grade reporting.

Provides:

* :func:`compute_residual_stats` — Ljung-Box autocorrelation, Breusch-Pagan
  proxy for heteroscedasticity, normality (Shapiro / Jarque-Bera) and basic
  moments per model.
* :func:`plot_residual_diagnostics` — 4-in-1 figure (residuals vs time,
  ACF, Q-Q plot, residual vs prediction) per model.
* :func:`plot_calibration` — empirical vs nominal coverage of prediction
  intervals (for quantile models).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
import statsmodels.api as sm


def compute_residual_stats(predictions: pd.DataFrame, lags: int = 14) -> pd.DataFrame:
    """Per-model residual diagnostics.

    Residuals are pooled across all (series, date) cells; per-series tests
    would be brittle on short test windows. This is a coarse but standard
    summary for forecasting work.
    """
    rows: list[dict[str, object]] = []
    for model_name, group in predictions.groupby("model_name"):
        residuals = (group["actual"] - group["prediction"]).to_numpy(dtype=float)
        residuals = residuals[np.isfinite(residuals)]
        if residuals.size < 10:
            continue
        try:
            lb = acorr_ljungbox(residuals, lags=[min(lags, residuals.size // 4)], return_df=True)
            lb_p = float(lb["lb_pvalue"].iloc[0])
            lb_stat = float(lb["lb_stat"].iloc[0])
        except Exception:
            lb_p = float("nan")
            lb_stat = float("nan")
        # Breusch-Pagan LM test: H0 = homoscedasticity. Regress squared residuals
        # on |prediction| (a single regressor) using the canonical statsmodels
        # implementation, which returns LM statistic + LM p-value.
        preds = group["prediction"].to_numpy(dtype=float)
        try:
            exog = sm.add_constant(np.abs(preds))
            lm_stat, lm_p, f_stat, f_p = het_breuschpagan(residuals, exog)
            bp_p = float(lm_p)
            bp_r2 = float(lm_stat / max(residuals.size, 1))
        except Exception:
            bp_p = float("nan")
            bp_r2 = float("nan")
        try:
            jb_stat, jb_p = stats.jarque_bera(residuals)
        except Exception:
            jb_stat, jb_p = float("nan"), float("nan")
        rows.append(
            {
                "model_name": model_name,
                "n_obs": int(residuals.size),
                "mean_residual": float(np.mean(residuals)),
                "std_residual": float(np.std(residuals, ddof=1)),
                "skewness": float(stats.skew(residuals)),
                "kurtosis": float(stats.kurtosis(residuals)),
                "ljung_box_stat": lb_stat,
                "ljung_box_pvalue": lb_p,
                "het_pvalue": float(bp_p),
                "het_r2": bp_r2,
                "jarque_bera_stat": float(jb_stat),
                "jarque_bera_pvalue": float(jb_p),
            }
        )
    return pd.DataFrame(rows)


def plot_residual_diagnostics(predictions: pd.DataFrame, output_path: Path, max_models: int = 6) -> None:
    """4×N grid: residuals over time, ACF, Q-Q, residuals vs prediction."""
    models = sorted(predictions["model_name"].unique())[:max_models]
    if not models:
        return
    n_models = len(models)
    fig, axes = plt.subplots(n_models, 4, figsize=(18, 3.2 * n_models), squeeze=False)
    for idx, model_name in enumerate(models):
        group = predictions[predictions["model_name"] == model_name].sort_values(["series_id", "date"])
        residuals = (group["actual"] - group["prediction"]).to_numpy(dtype=float)
        preds = group["prediction"].to_numpy(dtype=float)

        ax_t, ax_acf, ax_qq, ax_pred = axes[idx]
        ax_t.plot(np.arange(residuals.size), residuals, linewidth=0.6, color="tab:blue")
        ax_t.axhline(0, color="black", linestyle="--", linewidth=0.8)
        ax_t.set_title(f"{model_name}: residuals")
        ax_t.set_xlabel("obs index")

        try:
            plot_acf(residuals, lags=min(30, residuals.size // 4), ax=ax_acf, zero=False)
            ax_acf.set_title(f"{model_name}: residual ACF")
        except Exception:
            ax_acf.set_visible(False)

        stats.probplot(residuals, dist="norm", plot=ax_qq)
        ax_qq.set_title(f"{model_name}: Q-Q plot")

        ax_pred.scatter(preds, residuals, s=4, alpha=0.4, color="tab:purple")
        ax_pred.axhline(0, color="black", linestyle="--", linewidth=0.8)
        ax_pred.set_xlabel("prediction")
        ax_pred.set_ylabel("residual")
        ax_pred.set_title(f"{model_name}: residual vs prediction")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def plot_calibration(
    quantile_predictions: pd.DataFrame,
    output_path: Path,
    nominal_levels: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9),
) -> None:
    """Empirical coverage of quantile predictions vs nominal levels.

    ``quantile_predictions`` must contain columns ``actual`` and one column per
    nominal quantile named ``q_<level>`` (e.g., ``q_0.1``).
    """
    if quantile_predictions.empty:
        return
    rows: list[dict[str, object]] = []
    for model_name, group in quantile_predictions.groupby("model_name"):
        for level in nominal_levels:
            col = f"q_{level}"
            if col not in group.columns:
                continue
            empirical = float((group["actual"] <= group[col]).mean())
            rows.append(
                {"model_name": model_name, "nominal": level, "empirical": empirical}
            )
    if not rows:
        return
    cal = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 6))
    for model_name, group in cal.groupby("model_name"):
        ax.plot(group["nominal"], group["empirical"], marker="o", label=model_name)
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", label="ideal")
    ax.set_xlabel("Nominal quantile")
    ax.set_ylabel("Empirical coverage")
    ax.set_title("Quantile calibration")
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
