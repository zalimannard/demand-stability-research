# Анализ устойчивости моделей прогнозирования спроса

Воспроизводимый исследовательский pipeline к магистерской работе
**«Анализ устойчивости моделей прогнозирования спроса в условиях
волатильного рынка»** (КФУ, кафедра анализа данных и технологий
программирования).

Полностью English README: [README.md](README.md).

## Что внутри

* **14+ моделей**: `seasonal_naive`, `naive_drift`, `elastic_net`,
  `random_forest`, `gradient_boosting`, `lightgbm`, `quantile_gbm`,
  `arima`, `ets`, `theta`, `croston`, `croston_sba`, `tsb`, `ensemble`
  (с весами через NNLS-стэкинг или из конфига), а также мета-модели
  `router_intermittent` (роутинг smooth/intermittent по Syntetos-Boylan)
  и `router_segment` (роутинг calm/volatile).
* **Сценарии устойчивости**: seeds, history fractions, feature drops,
  feature noise, **синтетические рыночные шоки** (level / variance /
  supply / promo / trend break).
* **Операционализация устойчивости**: формальный критерий «практической
  устойчивости» из §1 методологии + единый **сводный индекс устойчивости**
  (точность × робастность).
* **Статистическая значимость**: Diebold–Mariano (HLN-correction),
  Wilcoxon signed-rank, Friedman + Nemenyi с MCB-диаграммой,
  bootstrap CI ресэмплом серий.
* **Probabilistic forecasting**: квантильная регрессия, **split conformal**
  c гарантией покрытия (Lei et al. 2018), CRPS, PIT-гистограмма,
  pinball loss, calibration plot.
* **Иерархическая реконсиляция (MinT)** — Wickramasuriya, Athanasopoulos,
  Hyndman 2019.
* **Регимы рынка**: rolling-CV окна + Markov-switching (Hamilton 1989) +
  OLS-CUSUM/binary-segmentation структурные сломы.
* **Drift detection** (PSI, KS) фич train→test.
* **Recovery curves**: шок в окне прогноза + per-step RMSE и шаг восстановления
  (число шагов до устойчивого возврата к 110% baseline).
* **Бизнес-метрики**: cost-aware loss, promo uplift, log-log price
  elasticity, IsolationForest аномалии остатков, cold-start приоры.
* **Двуязычный отчёт** (markdown + LaTeX-таблицы для `\input{}`).

## Быстрый старт

```bash
./scripts/bootstrap.sh
make run-quick                                          # synthetic, ~1 мин
make run CONFIG=configs/thesis_smoke.yaml               # ~10 мин на M5 cat_store
make run-thesis                                         # полный thesis_full
make ui                                                 # дашборд http://127.0.0.1:8000
make validate                                           # проверить outputs/
make test                                               # 111 тестов (110 юнит + 1 интеграционный)
```

Через Docker:

```bash
docker build -t demand-stability .
docker run --rm -v $(pwd)/outputs:/app/outputs demand-stability \
    scripts/run_pipeline.py --config configs/quick_synthetic.yaml
```

## Структура проекта

```
src/
  data/        — M5 загрузчик + синтетика + валидация
  features/    — лаги, rolling, calendar, price, volatility, Fourier, cross-series
  models/      — baselines, ml, statistical, intermittent, ensemble (stacking + weighted), routing
  evaluation/  — backtesting, metrics, significance, diagnostics, volatility, probabilistic,
                 multi_horizon, regimes, drift, hierarchy, importance, business, latex_export
  stability/   — analyzer, shocks, recovery, sensitivity
  tuning/      — TimeSeriesSplit + random search
  ui/          — Flask дашборд
  utils/       — config, io, logging (text + JSON), paths, output_root, provenance
configs/       — quick_synthetic, smoke_m5, quick_m5, default, aggregated_m5,
                 expanding_m5, thesis_smoke, thesis_full, full_m5
docs/          — methodology.md, shock_calibration.md
scripts/       — run_pipeline.py, run_ui.py, validate_outputs.py, serve_model.py,
                 make_presentation.py, bootstrap.sh
tests/         — 110 юнит-тестов + интеграционный, anti-leakage аудит
```

## Документация по методологии

* [docs/methodology.md](docs/methodology.md) — определение устойчивости,
  все сценарии, маппинг модулей на главы ВКР, ссылки на литературу.
* [docs/shock_calibration.md](docs/shock_calibration.md) — обоснование
  магнитуд шоков, привязка к историческим событиям (COVID, Suez, Black
  Friday, 11.11 и т.д.).
* [CHANGELOG.md](CHANGELOG.md) — журнал изменений по версиям.

## Артефакты после прогона

После любого `make run …` в `outputs/[runs/<ts>_<sha>/]` будут:

* `report.md` (+ `report.en.md`) — структурированный 17-секционный отчёт.
* `tables/` — 30+ csv/json: model_comparison, wrmsse, mint_reconciliation,
  diebold_mariano, friedman_ranks, bootstrap_rmse, recovery_half_life,
  drift_report, markov_regimes, regime_error_breakdown, structural_breaks,
  cost_summary, permutation_importance, m5_benchmarks, quantile_pinball,
  **stability_index**, **practical_stability** и т.д.
* `figures/` — 14+ png: stability_heatmap, mcb_diagram, residual_diagnostics,
  recovery_curves, quantile_calibration, pit_histogram, bootstrap_rmse и т.д.
* `predictions/` — csv + parquet с per-(series, date) прогнозами.
* `latex/` — `*.tex` файлы со стандартными `booktabs`-таблицами.
* `provenance.json`, `timing.json`, `data_quality.json`,
  `best_hparams.json` (если включён tuning), `run_config.json`.

## Воспроизводимость

* Точные версии всех зависимостей: `requirements-lock.txt`.
* CI на GitHub Actions: матрица Python 3.12 + 3.14, coverage gate ≥ 70%,
  отдельная docker-job, артефакты `outputs/` сохраняются на 7 дней.
* `provenance.json` фиксирует git SHA, Python, OS, версии библиотек на
  каждом запуске.
* Сид и hash конфига сохраняются в `run_config.json`.

## Лицензия

[MIT](LICENSE).

## Цитирование

См. [CITATION.cff](CITATION.cff).
