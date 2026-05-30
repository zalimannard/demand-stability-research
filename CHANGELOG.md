# Changelog

All notable changes to this thesis project are documented here.
Format inspired by Keep-a-Changelog (https://keepachangelog.com/).

## [1.1.0] — 2026-05-30 (correctness & coverage hardening)

### Added
- **Operationalised stability** (`evaluation/stability_index.py`): the formal
  four-condition "practically stable" criterion from `methodology.md §1`
  (`tables/practical_stability.csv`) and a composite **stability index**
  combining accuracy and robustness (`tables/stability_index.csv`). Surfaced as
  an integrated answer in the report headline and §5.3/§5.4.
- **Per-regime error breakdown** (`regimes.regime_error_breakdown`): forecast
  RMSE bucketed by the volatility regime in effect at the forecast origin
  (`tables/regime_error_breakdown.csv`, report §11.1).
- **Routers wired into the pipeline.** `IntermittentRouter` / `SegmentRouter`
  are now built by `factory.build_models` (`router_intermittent`,
  `router_segment`) and enabled in `thesis_full.yaml` and `quick_synthetic.yaml`.
- **Genuine recovery experiment** (`recovery.evaluate_recovery`,
  `shocks.apply_shock_to_window`): the shock now strikes the forecast window and
  the model forecasts one-step-ahead with realised feedback, so the half-life
  measures actual recovery rather than horizon error growth.
- New regression tests (107 unit tests total).

### Changed
- **WRMSSE** now uses the M5-official 1-step naive scaling denominator (was
  seasonal-7), so it is comparable to the published leaderboard.
- **`per_step_rmse`** groups the horizon step by `split_id` (was conflating
  folds when `n_splits > 1`).
- **Cross-scenario rank stability** excludes no-op baseline scenarios so the
  robustness spread is not deflated.
- **Time-window volatility regimes** split the test horizon per date instead of
  tagging a whole series with one static label.
- **Validation/packaging**: `validate_outputs.py` and `release.py` resolve the
  versioned output layout; `requirements-lock.txt` now pins `pyarrow`;
  `bootstrap.sh` installs the lock file; Docker/CI target Python 3.14/3.12.

### Fixed
- **Theta** no longer biases zero-containing series upward by one unit (the +1
  positivity shift is now subtracted back from the forecast).
- **NaiveDrift** now drifts across the horizon via the recursive `lag_1` instead
  of repeating a flat one-step value.
- **CUSUM** structural-break boundary uses the correct Kolmogorov 5% constant
  (1.358), fixing a ~27% false-positive rate.
- **Markov regime** means/variances are reported in the variance-sorted order
  (high/low-variance labels could previously be swapped).
- **Diebold-Mariano** Newey-West autocovariance normalises by `n` (was `n-lag`).
- **Shock windows** are exclusive of the end index (off-by-one removed).
- **provenance.json** now records the scikit-learn version (was always "n/a").
- **Permutation-importance CI** is an honest normal-approximation interval
  (was mislabelled as a bootstrap CI).
- The anti-leakage test now actually exercises its future-poisoning assertion.

### Removed
- Dead `enbpi_intervals` and the incomplete direct-multi-step cluster
  (`DirectMultiStepWrapper`, `evaluate_recursive_vs_direct`).
- Legacy `configs/thesis_m5.yaml` (superseded by `thesis_full.yaml`).

## [1.0.0] — 2026-05-01 (thesis submission candidate)

### Added
- **Probabilistic forecasting suite.** Split conformal prediction (Lei et al.
  2018), EnbPI (Xu & Xie 2021), CRPS (quantile-grid + sample form) and PIT
  histogram. Wired into the pipeline; `tables/conformal_intervals.json`,
  `tables/crps.json`, `figures/pit_histogram.png`.
- **Multi-horizon sweep** (`evaluation.horizons` in YAML) — re-runs the
  backtester at each horizon and reports rank evolution.
- **Direct multi-step strategy** (`evaluation/multi_horizon.py`) for a
  recursive-vs-direct comparison block in the thesis.
- **Markov-switching regimes (HMM)** and **structural-break detection**
  (CUSUM, binary segmentation) — `tables/markov_regimes.csv`,
  `tables/structural_breaks.csv`.
- **Drift detection** (PSI + KS) on train→test feature distributions —
  `tables/drift_report.csv`.
- **Volatility-quantile sensitivity sweep** at q ∈ {0.5, 0.6, 0.7, 0.8}.
- **Per-segment routing** (`models/routing.py`): IntermittentRouter and
  SegmentRouter, classify by Syntetos-Boylan ADI/CV² taxonomy.
- **Hierarchical reconciliation (MinT)** at OLS / WLS_struct / WLS_var
  weighting — `tables/mint_reconciliation.csv`.
- **Recovery curves and half-life metric** after each shock —
  `figures/recovery_curves.png`, `tables/recovery_half_life.csv`.
- **Business-aware analyses**: cost-aware loss, promo uplift, log-log price
  elasticity, IsolationForest residual anomalies, hierarchical cold-start
  priors.
- **Permutation importance with bootstrap CI** for the top non-statistical
  model — `tables/permutation_importance.csv`.
- **M5 published benchmarks** as constants — `tables/m5_benchmarks.csv`.
  The headline section places our best WRMSSE next to the leaderboard.
- **Power analysis for Friedman/Nemenyi** (`tables/power_analysis.json`)
  with explicit `recommended_n_series`.
- **Bilingual report**: `report.md` + `report.en.md` (controlled by
  `report.language: ru|en`).
- **LaTeX export**: `latex/*.tex` ready for `\input{}` into a thesis.
- **Versioned outputs** (`outputs/runs/<ts>_<sha7>/`) with `outputs/latest`
  symlink; provenance + timing JSON in every run.
- **Anti-leakage unit test** (`tests/test_no_leakage.py`) — would catch any
  feature that references future data.
- **Flask demo** (`scripts/serve_model.py`) for an end-to-end deployment showcase.
- **Dockerfile + docker CI job** for fully reproducible runs.
- **CI matrix** Python 3.11 + 3.12, coverage gate at 70%, output artifact upload.
- **CHANGELOG.md, CITATION.cff** — academic provenance.

### Changed
- **Stacking ensemble** now splits its hold-out chronologically by date
  rather than by row position; previously the last 20% of rows landed on
  the alphabetically-last series, biasing weights.
- **Backtester `_forecast_split`** is now vectorised across series per date,
  ~order-of-magnitude faster on dept_store.
- **`FeatureBuilder.prepare_training_frame`** memoises by frame identity so
  stability scenarios stop rebuilding the lag/rolling/Fourier matrix on
  every iteration.
- **`StabilityAnalyzer.run`** can run scenarios in parallel via
  `stability.n_jobs` and writes per-scenario predictions to
  `outputs/checkpoints/`.
- **LightGBM** now uses native categorical support instead of one-hot
  encoding — faster and often more accurate.
- **MASE seasonality** is now configurable (`metrics.mase_seasonality`).
- **DM-test winners** explicitly mark `insufficient_sample` instead of
  silently returning NaNs.
- **Residual heteroscedasticity test** swapped to true Breusch-Pagan from
  statsmodels (was a slope p-value misnamed BP earlier).
- **Backtester** clips negative recursive-step predictions before re-using
  them as history (was poisoning rolling features when a model went
  negative on one step).
- **Make presentation script** discovers the latest figures dir
  (`outputs/runs/...` or fallbacks) instead of the stale aggregated_m5 path.
- **Loader `min_history`** relaxes if it would drop every series, instead of
  silently emitting an empty frame.

### Fixed
- DataFrame creation in `volatility.assign_time_volatility_regime` for
  pandas 3.0 — replaced `groupby.apply` with `transform`.
- Smoke test now also validates the artifacts and runs without hitting the
  M5 dataset on disk.
- Supply-shock semantics: `magnitude` now consistently maps to
  `zero_fraction`, with an explicit alias field for clarity.
