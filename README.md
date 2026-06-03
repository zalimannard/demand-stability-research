# Demand Stability Research

[![CI](https://github.com/zalimannard/demand-stability-research/actions/workflows/ci.yml/badge.svg)](https://github.com/zalimannard/demand-stability-research/actions)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python: 3.11+](https://img.shields.io/badge/python-3.11%2B-green.svg)](pyproject.toml)
[![Docs: methodology.md](https://img.shields.io/badge/docs-methodology-orange.svg)](docs/methodology.md)

🇷🇺 **README на русском**: [README.ru.md](README.ru.md)

Reproducible research pipeline for the master's thesis topic:

`Анализ устойчивости моделей прогнозирования спроса в условиях волатильного рынка`

The pipeline is designed as a production/research hybrid:

- config-driven execution;
- local isolated environment only;
- no notebook-only steps;
- time-based backtesting with recursive multi-step forecasting;
- robustness analysis across multiple perturbation scenarios;
- persistent artifacts for thesis writing.

## Project Structure

```text
data/
  raw/
    m5/
  processed/
src/
  data/
  evaluation/
  features/
  models/
  stability/
  utils/
configs/
scripts/
outputs/
  figures/
  logs/
  predictions/
  tables/
tests/
```

## Supported Data Sources

### 1. Kaggle M5 Forecasting - Accuracy

Place the standard CSV files into `data/raw/m5/`:

- `sales_train_validation.csv`
- `calendar.csv`
- `sell_prices.csv`

The loader converts them into a unified long format and automatically limits the number of time series according to `configs/default.yaml`.

The project also auto-detects a local `./dataset/` folder with the same CSV files. This is useful when the files are already downloaded manually and you do not want to move or duplicate them.

### 2. Synthetic Fallback

If M5 files are missing, the pipeline starts on a synthetic volatile-demand dataset. This keeps the project runnable from a clean environment and allows fast smoke testing.

## Models Compared

14+ model classes spanning naive, ML, classical statistical, intermittent and
meta-models:

- baselines: `seasonal_naive`, `naive_drift`;
- machine learning: `elastic_net`, `random_forest`, `gradient_boosting`,
  `lightgbm` (native categorical), `quantile_gbm`;
- classical statistical: `arima`, `ets`, `theta`;
- intermittent demand: `croston`, `croston_sba`, `tsb`;
- meta-models: `ensemble` (weighted blend or NNLS stacking),
  `router_intermittent` (Syntetos-Boylan smooth-vs-intermittent routing),
  `router_segment` (calm-vs-volatile routing).

Each config's `models.enabled` list selects which ones run.

## Stability Checks Implemented

- sensitivity to time-based splits;
- sensitivity to random seeds;
- sensitivity to reduced history length;
- sensitivity to dropping feature groups;
- sensitivity to feature noise;
- synthetic market shocks (level shift / variance shift / supply shock /
  promo spike / trend break) with recovery curves and a recovery-time metric;
- calm vs volatile segment comparison.

Computed robustness indicators:

- mean error;
- split-to-split error standard deviation;
- coefficient of variation;
- worst-fold degradation;
- model rank stability;
- segment-level quality change;
- a **composite stability index** (accuracy × robustness) and the formal
  four-condition **"practically stable"** verdict from `docs/methodology.md §1`.

## Features

The feature layer currently supports:

- sales lags;
- rolling mean, std, median;
- calendar features;
- price features;
- promo and event flags;
- volatility indicators;
- zero-demand and intermittency indicators.

## Local Setup

Requirements:

- Python 3.11+ (developed and archived on 3.14);
- no system-wide package installation is needed.

Bootstrap local environment:

```bash
./scripts/bootstrap.sh
```

This creates `.venv/` and installs all dependencies there.

## Run

Run the default M5 subset pipeline:

```bash
.venv/bin/python scripts/run_pipeline.py --config configs/default.yaml
```

Alternative configs:

```bash
.venv/bin/python scripts/run_pipeline.py --config configs/quick_synthetic.yaml
.venv/bin/python scripts/run_pipeline.py --config configs/smoke_m5.yaml
.venv/bin/python scripts/run_pipeline.py --config configs/quick_m5.yaml
.venv/bin/python scripts/run_pipeline.py --config configs/aggregated_m5.yaml
.venv/bin/python scripts/run_pipeline.py --config configs/expanding_m5.yaml
.venv/bin/python scripts/run_pipeline.py --config configs/thesis_smoke.yaml
.venv/bin/python scripts/run_pipeline.py --config configs/full_m5.yaml
```

Recommended thesis-grade run (full M5 `dept_store`):

```bash
.venv/bin/python scripts/run_pipeline.py --config configs/thesis_full.yaml
```

Run tests (110 unit tests + 1 opt-in integration) and validate the 45 expected artifacts:

```bash
.venv/bin/python -m pytest
.venv/bin/python scripts/validate_outputs.py
```

## UI Demo

Start the browser UI:

```bash
.venv/bin/python scripts/run_ui.py
```

Then open `http://127.0.0.1:8000`.

The UI lets you:

- switch between saved experiment runs;
- inspect model comparison and stability tables;
- browse per-series actual vs prediction plots;
- view model-specific error distributions;
- launch a new pipeline run in the background from a selected config.

## PyCharm

For PyCharm:

1. Open the project root.
2. Set interpreter to `.venv/bin/python`.
3. Run `scripts/run_pipeline.py`.
4. Pass `--config configs/default.yaml` in script parameters if needed.

The launcher script injects the project root into `sys.path`, so it works when executed directly from PyCharm.

## Main Outputs

After a successful run, the following artifacts are created in `outputs/`:

- `tables/model_comparison.csv`
- `tables/stability_summary.csv`
- `tables/scenario_stability.csv`
- `tables/segment_comparison.csv`
- `tables/fold_metrics.csv`
- `tables/feature_importance.csv`
- `tables/segment_stability.csv`
- `tables/scenario_segment_stability.csv`
- `predictions/backtest_predictions.csv`
- `figures/fold_rmse.png`
- `figures/error_distribution.png`
- `figures/segment_rmse.png`
- `figures/actual_vs_prediction.png`
- `figures/feature_importance.png`
- `logs/pipeline.log`
- `run_config.json`
- `report.md`

## Reproducibility Notes

- all core parameters are stored in `configs/default.yaml`;
- additional run profiles are available in `configs/quick_synthetic.yaml`, `configs/smoke_m5.yaml`, `configs/quick_m5.yaml`, `configs/aggregated_m5.yaml`, `configs/expanding_m5.yaml`, `configs/thesis_smoke.yaml`, `configs/thesis_full.yaml`, and `configs/full_m5.yaml`;
- all paths use `pathlib`;
- the pipeline has a deterministic project seed;
- every run writes `provenance.json` (git SHA when run inside a repo, Python/OS, pinned package versions) and `timing.json`;
- the synthetic fallback guarantees startup from a clean repository;
- outputs are saved automatically without manual post-processing.

## Extending the Project

To replace the dataset without rewriting the project:

1. Provide a new loader that returns the same unified long format.
2. Keep required columns such as `series_id`, `date`, `demand`, and the static identifiers.
3. Reuse the same feature builder, backtester, evaluation, and stability modules.

## Current Default Runtime

On the synthetic fallback profile from `configs/default.yaml`, the full pipeline takes a few minutes because it runs multiple robustness scenarios, not just a single backtest.
