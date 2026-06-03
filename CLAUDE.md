# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Master's thesis research project: demand forecasting stability analysis across volatile market conditions. The pipeline compares **14+** model classes (`seasonal_naive`, `naive_drift`, `elastic_net`, `random_forest`, `gradient_boosting`, `lightgbm`, `quantile_gbm`, `arima`, `ets`, `theta`, `croston`, `croston_sba`, `tsb`, `ensemble` (weighted or NNLS-stacking), plus routing meta-models `router_intermittent` (`IntermittentRouter`) and `router_segment` (`SegmentRouter`), now wired into `build_models`) on M5 Forecasting data or a synthetic fallback. Robustness is probed by:

- **Perturbation scenarios** — seeds, history reduction, feature drops, noise
- **Synthetic market shocks** — `level_shift`, `variance_shift`, `supply_shock`, `promo_spike`, `trend_break` with **recovery curves** + recovery-time metric
- **Significance battery** — Diebold-Mariano (HLN-correction), Wilcoxon, Friedman + Nemenyi (with critical-distance diagram and **power analysis**), bootstrap CIs
- **Probabilistic forecasting** — quantile GBM, **split conformal** prediction with coverage guarantee, **CRPS**, **PIT histogram**, calibration plot
- **Hierarchical reconciliation** — MinT (Wickramasuriya 2019) at OLS / WLS_struct / WLS_var
- **Regime analysis** — Markov-switching (Hamilton 1989), OLS-CUSUM and binary-segmentation breaks, rolling-CV time-window regimes
- **Drift detection** — PSI + Kolmogorov-Smirnov on train→test feature distributions
- **Volatility-quantile sensitivity sweep**
- **Cross-horizon stability** — same backtester at h ∈ {7, 14, 28} and rank evolution
- **Operationalised stability** — the formal 4-condition "practically stable" criterion from `methodology.md §1` (`practical_stability.csv`) + a composite **stability index** combining accuracy and robustness (`stability_index.csv`)
- **Business-aware analyses** — cost-aware loss, promo uplift, price elasticity, IsolationForest residual anomalies, cold-start priors
- **Permutation importance with 95% CI** + best-effort SHAP
- **Anti-leakage unit test** that fails if any feature references future data

Outputs are auto-versioned (`outputs/runs/<ts>_<sha7>/` + `outputs/latest` symlink) and accompanied by `provenance.json` (git SHA when run in a repo, Python, OS, package versions) and `timing.json`. The auto-report is **bilingual** (Russian + English) with 17 structured sections and **LaTeX-export** for direct `\input{}` into a thesis.

## Commands

```bash
# Bootstrap environment (first time only)
./scripts/bootstrap.sh

# Run pipeline (configs in order from fastest to most thorough)
.venv/bin/python scripts/run_pipeline.py --config configs/quick_synthetic.yaml  # ~40s synthetic
.venv/bin/python scripts/run_pipeline.py --config configs/smoke_m5.yaml         # tiny M5 sanity check
.venv/bin/python scripts/run_pipeline.py --config configs/quick_m5.yaml
.venv/bin/python scripts/run_pipeline.py --config configs/default.yaml
.venv/bin/python scripts/run_pipeline.py --config configs/aggregated_m5.yaml
.venv/bin/python scripts/run_pipeline.py --config configs/expanding_m5.yaml
.venv/bin/python scripts/run_pipeline.py --config configs/thesis_smoke.yaml     # ★ ~10 min M5 cat_store representative
.venv/bin/python scripts/run_pipeline.py --config configs/thesis_full.yaml      # ★★ recommended for thesis (full M5 dept_store)
.venv/bin/python scripts/run_pipeline.py --config configs/full_m5.yaml          # heaviest run

# Run tests (110 unit tests + 1 opt-in integration; 111 collected across 28 modules)
.venv/bin/python -m pytest                          # all unit + integration
.venv/bin/python -m pytest tests/ -m "not integration"  # unit only (faster)
.venv/bin/python -m pytest tests/test_smoke.py

# Validate outputs after a run (checks 45 expected artifacts; resolves versioned dirs)
.venv/bin/python scripts/validate_outputs.py                          # flat outputs/ (synthetic)
.venv/bin/python scripts/validate_outputs.py --run-dir outputs/thesis_full  # versioned run

# Start browser UI (http://127.0.0.1:8000)
.venv/bin/python scripts/run_ui.py

# Run the deployment demo (Flask)
.venv/bin/python scripts/serve_model.py --config configs/quick_synthetic.yaml --port 8001

# Build / smoke a Docker image
docker build -t demand-stability .
docker run --rm -v $(pwd)/outputs:/app/outputs demand-stability

# Or use Makefile shortcuts: make help, make test, make run-thesis, make run-thesis-smoke,
#                            make validate, make ui, make docker-build, make docker-smoke,
#                            make serve, make pre-commit
```

The `.venv/` is local to this project; always prefix Python/pytest commands with `.venv/bin/`.

## Architecture

### Data Flow

```
configs/*.yaml → load_config() → pipeline.py (main)
                                      │
                        load_dataset() (src/data/loader.py)
                          ├─ M5 CSVs (src/data/m5.py)   ← auto-detected from data/raw/m5/ or dataset/
                          └─ Synthetic fallback (src/data/synthetic.py)
                                      │
                        FeatureBuilder.prepare_training_frame()
                          └─ lags, rolling stats, calendar, price, events, volatility
                                      │
                        Backtester.run() → BacktestResult
                          └─ rolling/expanding splits × models × stability scenarios
                                      │
                        StabilityAnalyzer.run()
                          └─ seeds / history_fractions / feature_drops / noise_levels
                                      │
                        reporting (tables, figures, report.md) → outputs/
```

### Key Modules

- **`src/pipeline.py`** — top-level orchestrator; runs tuning (optional), backtest, stability, significance, the practical-stability criterion + composite stability index, diagnostics, drift, regimes, hierarchy, recovery, business analyses, conformal/CRPS/PIT, multi-horizon and writes the structured bilingual 17-section report + LaTeX export
- **`src/data/loader.py`** — `load_dataset()` returns `LoadedDataset`; applies `dataset.min_history` filter (with relaxation safety)
- **`src/data/m5.py`** — M5 reader; supports an `aggregation_level` knob (see below)
- **`src/data/synthetic.py`** — `generate_synthetic_dataset()` for fallback / smoke tests
- **`src/data/validation.py`** — `validate_dataset()` enforces the required-columns contract
- **`src/evaluation/backtesting.py`** — `Backtester` runs rolling/expanding splits with **vectorised** recursive multi-step; preserves `series_id`/`date` in the predict frame for statistical baselines
- **`src/evaluation/metrics.py`** — MAE, RMSE, MAPE, sMAPE, **MASE**, **WRMSSE**, **pinball loss**, **coverage**, **interval width**
- **`src/evaluation/significance.py`** — Diebold-Mariano (HLN-corrected with `insufficient_sample` flag), Wilcoxon, Friedman + Nemenyi with critical-difference diagram, bootstrap CIs
- **`src/evaluation/probabilistic.py`** — `split_conformal_intervals`, `evaluate_conformal_intervals`, `crps_quantile`, `crps_sample`, `pit_values`, `plot_pit_histogram`
- **`src/evaluation/diagnostics.py`** — Ljung-Box, **proper Breusch-Pagan** (statsmodels `het_breuschpagan`), Jarque-Bera, 4-quadrant residual figure, quantile calibration plot
- **`src/evaluation/volatility.py`** — series-CV ↔ RMSE Spearman, time-window regimes via rolling-CV `transform`, STL decomposition
- **`src/evaluation/regimes.py`** — Markov-switching (`MarkovRegression`) regimes with smoothed probabilities, `regime_error_breakdown` (forecast RMSE by origin volatility regime), OLS-CUSUM (Kolmogorov 5% boundary) and binary-segmentation break detection
- **`src/evaluation/drift.py`** — PSI + KS for train→test feature drift with severity labels
- **`src/evaluation/multi_horizon.py`** — `run_horizon_sweep` (per-horizon configs propagate to statistical models) → rank evolution across h ∈ {7,14,28}
- **`src/evaluation/stability_index.py`** — `evaluate_practical_stability` (formal §1 criterion) + `composite_stability_index` (accuracy × robustness)
- **`src/evaluation/hierarchy.py`** — `build_m5_hierarchy()` and **MinT reconciliation** (OLS, WLS_struct, WLS_var)
- **`src/evaluation/business.py`** — cost-aware loss, promo uplift, log-log price elasticity, IsolationForest anomalies, cold-start priors
- **`src/evaluation/importance.py`** — permutation importance with a 95% CI (normal approx over repeats), best-effort SHAP, Friedman power analysis
- **`src/evaluation/external_baselines.py`** — published M5-leaderboard numbers + auto-comparator
- **`src/evaluation/plotting_style.py`** — `use_thesis_style()` with Wong colorblind-safe palette (8 colours incl. black)
- **`src/evaluation/latex_export.py`** — `dataframe_to_latex` + `export_thesis_tables` for booktabs LaTeX export
- **`src/evaluation/reporting.py`** — bilingual structured `write_report()` (17 sections, RU/EN, executive summary, captions, deltas)
- **`src/features/builder.py`** — `FeatureBuilder` with **memoised** lag/rolling/calendar/price/volatility/Fourier/cross-series/time-since-event features
- **`src/stability/analyzer.py`** — `StabilityAnalyzer` with **parallel** scenarios (joblib/loky processes) + per-scenario predictions checkpoints
- **`src/stability/shocks.py`** — synthetic market-shock injectors with consistent `magnitude` semantics + explicit `zero_fraction` for supply shock; `apply_shock_to_window` perturbs the forecast window for the recovery experiment
- **`src/stability/recovery.py`** — `evaluate_recovery` (shock in the forecast window, one-step-ahead with realised feedback), per-step RMSE, sustained-recovery time, recovery-curve plot
- **`src/stability/sensitivity.py`** — volatility-quantile sweep (q ∈ {0.5, 0.6, 0.7, 0.8})
- **`src/models/base.py`** — `ForecastModel` ABC
- **`src/models/baselines.py`** — `SeasonalNaiveModel`, `NaiveDriftModel`
- **`src/models/ml.py`** — sklearn ElasticNet/RF/GB, **native-categorical** LightGBM, QuantileGBM
- **`src/models/statistical.py`** — ARIMA, ETS, Theta with **joblib-parallel** per-series fit + failure tracking
- **`src/models/intermittent.py`** — Croston, SBA, TSB
- **`src/models/ensemble.py`** — `WeightedEnsembleForecastModel`, `StackingEnsembleForecastModel` (NNLS, **chronological** holdout)
- **`src/models/routing.py`** — `IntermittentRouter` (Syntetos-Boylan ADI/CV² classification), `SegmentRouter` — both wired into the factory via `router_intermittent` / `router_segment`
- **`src/models/factory.py`** — `build_models(config)`; ensemble can be `weighting: stacking | fixed`; ensemble members and router sub-models are built as fresh instances (no shared state); also builds `router_intermittent` / `router_segment`
- **`src/tuning/cv_search.py`** — opt-in TimeSeriesSplit random search → `best_hparams.json`
- **`src/ui/app.py`** — Flask dashboard served by `scripts/run_ui.py`
- **`src/utils/config.py`** — `load_config()`
- **`src/utils/io.py`** — `write_table` (CSV or Parquet by extension), `write_predictions` (both)
- **`src/utils/logging_utils.py`** — text + **JSON Lines** log files
- **`src/utils/output_root.py`** — versioned outputs (`outputs/runs/<ts>_<sha7>/` + `outputs/latest`)
- **`src/utils/provenance.py`** — git SHA, Python version, OS, package versions, **`TimingTracker`**

### Unified Long Format

All data (M5 or synthetic) must conform to long format with required columns: `series_id`, `date`, `demand`, plus optional static identifiers (`state_id`, `store_id`, `cat_id`, `dept_id`, `item_id`) and price/event columns. The `FeatureBuilder` and `Backtester` depend on this contract; `src/data/validation.py::validate_dataset()` enforces it on every load.

### M5 Aggregation Levels

`src/data/m5.py` exposes an `aggregation_level` parameter (set in YAML under `dataset.m5.aggregation_level`) that drives series count and runtime. Valid keys (defined in `AGGREGATION_COLS`):

- `item_store` — raw, ~30,490 series
- `dept_store` — dept × store, ~70 series (default in `configs/default.yaml`; recommended for thesis)
- `cat_store` — cat × store, ~30 series
- `store` — ~10 series
- `dept` — ~7 series
- `cat` — ~3 series
- `state` — ~3 series

For non-`item_store` levels, `demand` is summed and `sell_price` is averaged over the group. `limit_series` is applied **after** aggregation, so it caps groups, not items. When changing this for a thesis run, also reconsider `backtesting.train_window`, `n_splits`, and `dataset.min_history`.

### Config-Driven Execution

All pipeline parameters live in `configs/*.yaml`. The `default.yaml` structure defines sections: `project`, `dataset`, `features`, `backtesting`, `models`, `metrics`, `stability`, `report`. The `quick_synthetic.yaml` config is the fastest path — it forces synthetic data and minimal splits, suitable for smoke testing without M5 files.

### Feature Importance

`ElasticNetForecastModel` returns coefficient magnitudes; `RandomForestForecastModel` returns impurity-based importances. `GradientBoostingForecastModel` (`HistGradientBoostingRegressor`) does not expose `feature_importances_` in sklearn 1.8+ and falls back to the empty-DataFrame base implementation.

### Adding a New Model

1. Implement `ForecastModel` ABC from `src/models/base.py`
2. Register it in `src/models/factory.py` → `build_models()`
3. Add model config section to `configs/default.yaml`
4. Add model name to `models.enabled` in relevant configs

### Adding a New Stability Scenario

Add a new loop in `StabilityAnalyzer.run()` (`src/stability/analyzer.py`) following the existing pattern: run `self.backtester.run(...)`, call `self._summarize_scenario(...)` and `self._segment_scenario_summary(...)`, append to `scenario_rows` / `segment_rows`.

### Adding a New Shock

Implement an injector in `src/stability/shocks.py` (signature: `(frame, ShockSpec) -> frame`), register it in `_DISPATCH`, and reference its `kind` in the YAML `stability.shocks` list.

### Output artifacts (the pipeline can produce all of the below; 45 of them are checked by `scripts/validate_outputs.py`)

Tables: `model_comparison`, `stability_summary`, `scenario_stability`, `segment_comparison`, `segment_stability`, `scenario_segment_stability`, `fold_metrics`, **`wrmsse`** (M5-official 1-step scaling), **`m5_benchmarks`**, `diebold_mariano`, `wilcoxon`, `friedman_ranks`, `friedman_summary.json`, **`power_analysis.json`**, **`practical_stability`**, **`stability_index`**, `bootstrap_rmse`, `bootstrap_mae`, `residual_stats`, `volatility_error_corr`, `time_regime_metrics`, `stl_component_rmse`, `feature_importance`, **`permutation_importance`**, `rank_stability`, `quantile_predictions`, `quantile_pinball`, `quantile_interval.json`, **`crps.json`**, **`conformal_intervals.json`**, **`drift_report`**, **`markov_regimes`**, **`regime_error_breakdown`**, **`structural_breaks`**, **`mint_reconciliation`**, **`recovery_half_life`**, **`cost_summary`**, **`promo_uplift`**, **`price_elasticity`**, **`residual_anomalies`**, **`cold_start_priors`**, **`volatility_quantile_sweep`**, **`horizon_ranks`**.

Figures: `fold_rmse`, `error_distribution`, `segment_rmse`, `actual_vs_prediction`, `feature_importance`, `stability_heatmap`, `rank_stability`, `cv_comparison`, `bootstrap_rmse`, `bootstrap_mae`, `mcb_diagram`, `residual_diagnostics`, `volatility_scatter`, `quantile_calibration`, **`pit_histogram`**, **`recovery_curves`**.

> Note: `markov_regimes` and `regime_error_breakdown` are written **only when the Markov-switching fit converges**. On the aggregated `dept_store` thesis run it did not converge, so these two tables are absent there — and they are **not** among the 45 artifacts checked by `validate_outputs.py`.

Top-level: `report.md` + `report.en.md` (bilingual), `run_config.json`, `dataset_summary.json`, **`provenance.json`**, **`timing.json`**, **`data_quality.json`**, `best_hparams.json` (when tuning enabled), `latex/*.tex` (booktabs export), `predictions/*.csv` + `*.parquet`.

### Methodology and references

* `docs/methodology.md` — formal definition of stability, all scenarios, mapping of code modules to thesis chapters; literature: Hyndman & Athanasopoulos, Demšar, Diebold-Mariano (HLN), Koning et al., Syntetos-Boylan, Makridakis et al. M5, Wickramasuriya et al. (MinT), Hamilton (HMM), Lei et al. (split conformal).
* `docs/shock_calibration.md` — magnitudes calibrated to historical events (COVID, Suez canal, Black Friday, 11.11, sanctions).
* `CHANGELOG.md`, `CITATION.cff`, `LICENSE` — academic provenance.
