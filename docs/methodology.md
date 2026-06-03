# Методология

Документ описывает, как воспроизводимый pipeline в этом репозитории
отвечает на тему магистерской работы:
**«Анализ устойчивости моделей прогнозирования спроса в условиях
волатильного рынка»**.

Все термины ниже опираются на:

- Hyndman, R. J., & Athanasopoulos, G. (2021). _Forecasting: principles
  and practice_, 3rd ed. — общая методология бэктестинга и метрик.
- Demšar, J. (2006). _Statistical comparisons of classifiers over multiple
  data sets._ JMLR — Friedman + Nemenyi и MCB-диаграммы.
- Diebold, F. X., & Mariano, R. S. (1995); Harvey, Leybourne, Newbold
  (1997) — DM-тест с малой выборочной поправкой.
- Koning, A. J., et al. (2005) — MCB в forecasting.
- Syntetos, A. A., & Boylan, J. E. (2005); Teunter, Syntetos, Babai
  (2011) — методы для прерывистого спроса (Croston/SBA/TSB).
- Makridakis, S., et al. (2022) — отчёт о соревновании M5; WRMSSE как
  отраслевой стандарт.

---

## 1. Определение устойчивости

В работе используется **двухуровневое** определение:

1. **Устойчивость рангов** — при случайных возмущениях (seed, история,
   набор фич, шум, шок) относительный порядок моделей не меняется.
   Формализация: стандартное отклонение рангов модели по сценариям
   (`rank_std` в `tables/stability_summary.csv`); диаграмма критической
   разницы (`figures/mcb_diagram.png`).
2. **Устойчивость точности** — абсолютное качество модели на возмущённых
   данных не деградирует значимо относительно базового. Формализация:
   - **CV(RMSE) по сценариям** — коэффициент вариации mean_RMSE модели
     по всем перцел-сценариям (`figures/cv_comparison.png`).
   - **worst-fold degradation** = (worst_RMSE − mean_RMSE) / mean_RMSE
     (`tables/stability_summary.csv`).
   - **Δ-метрики на сегментах** — изменение RMSE/MAE на calm- и
     volatile-сегментах при возмущении (`tables/segment_stability.csv`).

Модель считается «практически устойчивой», если она:
- занимает ≤ топ-3 в **Friedman/Nemenyi** ранжировании,
- имеет CV(RMSE) ≤ медианной по моделям,
- worst-fold degradation < 15% базового RMSE,
- не теряет качество на volatile-сегменте (Δ_RMSE_volatile ≤ 5%
  относительно calm baseline).

Этот критерий **вычисляется автоматически** в
`src/evaluation/stability_index.py::evaluate_practical_stability` и
сохраняется в `tables/practical_stability.csv` (по условиям + итоговый
вердикт `practically_stable`). Дополнительно
`composite_stability_index` сводит точность и робастность в единый
**сводный индекс устойчивости** (`tables/stability_index.csv`), который
и даёт интегральный ответ на вопрос работы (отчёт §5.3–5.4).

## 2. Бэктестинг

**Разбиения по времени:**

- стратегия: `rolling` (по умолчанию) или `expanding`;
- тренировочное окно `train_window`, шаг `step`, горизонт `horizon`,
  число фолдов `n_splits` — все параметры в `configs/*.yaml`;
- глобальные даты: фолды одинаковы для всех серий, что обязательно для
  корректного DM-теста и Friedman-ранжирования.

**Recursive multi-step:** для всех ML-моделей предсказание на день _t+h_
строится из истории, в которой ранние предсказания **уже использованы как
лаги**. Это соответствует промышленному режиму использования.

Альтернатива (direct strategy с отдельной моделью на каждый горизонт)
обсуждается в разделе ограничений и оставлена за скоупом — методически
прозрачнее работать в одном режиме.

## 3. Перцел-сценарии устойчивости (`StabilityAnalyzer`)

Каждый сценарий — независимый перепрогон бэктестера на изменённых
данных или фичах:

| Сценарий | Контролируемый параметр | Что проверяет |
|----------|--------------------------|----------------|
| seed | random seed модели | репродуцируемость |
| history_fraction | доля сохранённой истории на серию | sensitivity к объёму данных |
| feature_drop | удалённая группа фич (lag/rolling/price/calendar/fourier) | критичность каждого блока фич |
| noise_level | шум в фичах | устойчивость к качеству источников |
| shock | искусственный шок: level_shift / variance_shift / supply_shock / promo_spike / trend_break | устойчивость к режимным сдвигам рынка |

Шоки в `StabilityAnalyzer` (`src/stability/shocks.py::apply_shock`)
применяются к **тренировочной** части серии — модель учится на
«искажённой истории», а тест-горизонт остаётся честным. Такая
постановка отвечает на вопрос «сможет ли модель, обученная на
турбулентных периодах, дать корректный прогноз на спокойном будущем».

Отдельно **анализ восстановления** (§14 отчёта,
`src/stability/recovery.py`) использует `apply_shock_to_window`: шок бьёт
**по самому окну прогноза**, а прогноз строится one-step-ahead с
подачей реализованного (шокированного) спроса в историю. Это даёт
корректную кривую восстановления: ошибка подскакивает в момент шока и
спадает, а **шаг восстановления** = число шагов до устойчивого возврата в пределы
110% baseline-ошибки.

## 4. Сегментация спроса

**Series-level (calm vs volatile):** ряд считается volatile, если его
коэффициент вариации в обучающем окне ≥ заданного `volatility_quantile`
(по умолчанию 0.7) от глобального распределения CV.

**Time-window-level:** в `src/evaluation/volatility.py` каждый день
получает регим `calm_window` или `volatile_window` по rolling-CV в окне
28 дней. Метрики считаются **по каждому тестовому дню в его собственном
режиме** (`metrics_by_time_regime` джойнит регим по (series_id, date)),
а не по одному статическому ярлыку на серию — это ортогональный к
series-level разрез.

**Sensitivity к границе:** прогон с `volatility_quantile ∈
{0.5, 0.6, 0.7, 0.8}` **автоматизирован** в
`src/stability/sensitivity.py::volatility_quantile_sweep`
(`tables/volatility_quantile_sweep.csv`).

## 5. Статистическая значимость

Pipeline считает четыре независимых теста:

| Тест | Что сравнивает | Файл |
|------|-----------------|------|
| Diebold–Mariano (HLN-corr.) | средние потери по датам | `tables/diebold_mariano.csv` |
| Wilcoxon signed-rank | per-series MAE | `tables/wilcoxon.csv` |
| Friedman + Nemenyi | средние ранги моделей | `tables/friedman_ranks.csv`, `figures/mcb_diagram.png` |
| Bootstrap CI | RMSE и MAE с ресэмплом серий | `tables/bootstrap_rmse.csv`, `tables/bootstrap_mae.csv` |

Уровень значимости α=0.05 фиксирован. Множественное сравнение в DM/Wilcoxon
интерпретируется через **MCB** (модель попадает в группу «лучших», если ни
один тест против неё не отвергает равенство).

## 6. Метрики качества

| Метрика | Когда применяется | Сильные стороны |
|---------|--------------------|-------------------|
| MAE | базовое сравнение | устойчива к выбросам |
| RMSE | основная для отчёта | штрафует крупные ошибки |
| MAPE | бизнес-интерпретация | нестабильна на нулях |
| sMAPE | симметрия | мягче MAPE на малых значениях |
| **MASE** | сравнение с seasonal-naive | scale-free, не ломается на нулях |
| **WRMSSE** | сравнение с M5-литературой | стандарт соревнования |
| **pinball loss** | quantile-модель | оценивает интервалы |
| **coverage / width** | проверка калибровки интервалов | бизнес-смысл рисков |

В отчёте основной упор делается на RMSE (мин. абсолютное значение) +
MASE (контроль масштаба) + WRMSSE (внешняя валидация).

## 7. Диагностика остатков

`src/evaluation/diagnostics.py` считает:

- Ljung-Box test → есть ли остаточная автокорреляция (модель не
  «вычерпала» зависимость во времени);
- Breusch-Pagan test (statsmodels `het_breuschpagan`) → гетероскедастичность;
- Jarque-Bera test → нормальность остатков;
- Per-model 4-квадрантный плот: residuals vs time, ACF, Q-Q, residuals vs prediction.

Calibration plot (для quantile-модели) показывает соответствие
эмпирического покрытия номинальному уровню квантиля.

## 8. Соответствие модулей и глав диссертации

| Глава ВКР (предлагаемая) | Модули / артефакты |
|--------------------------|----------------------|
| 1. Введение, постановка | `README.md`, `docs/methodology.md` |
| 2. Обзор (модели + методы устойчивости) | `src/models/`, `docs/methodology.md` |
| 3. Данные и фичи | `src/data/`, `src/features/builder.py`, `outputs/dataset_summary.json` |
| 4. Эксперимент, метрики | `src/evaluation/`, `outputs/tables/model_comparison.csv` |
| 5. Устойчивость моделей | `src/stability/`, `outputs/tables/stability_summary.csv`, `stability_index.csv`, `practical_stability.csv`, `figures/stability_heatmap.png` (отчёт §5) |
| 6. Стресс-тесты под шоками | `src/stability/shocks.py`, `recovery.py`, `outputs/tables/scenario_stability.csv` (scenario=shock), `recovery_half_life.csv` |
| 7. Статистическая значимость | `src/evaluation/significance.py`, `tables/diebold_mariano.csv`, `figures/mcb_diagram.png` |
| 8. Probabilistic forecasting | `tables/quantile_pinball.csv`, `figures/quantile_calibration.png` |
| 9. Анализ остатков | `tables/residual_stats.csv`, `figures/residual_diagnostics.png` |
| 10. Заключение | `outputs/report.md` — интегральный ответ в §1 (headline) и §5.3–5.4 |
| Приложение А — конфиги | `configs/*.yaml` |
| Приложение Б — воспроизводимость | `Makefile`, `requirements-lock.txt`, `.github/workflows/ci.yml` |

## 9. Ограничения и направления для будущей работы

1. **Нейросетевые baselines** (NBEATS, TFT, DeepAR) не реализованы из-за
   тяжести зависимостей и времени обучения; обоснование исключения
   приводится в § 5 ВКР.
2. **Автоматический подбор порядка ARIMA** не сделан (используются
   фиксированные `(1,1,1)x(0,1,1,7)`); ускорило бы baseline на 20–30 %.
3. **Per-series локальные модели** не сравниваются с global feature matrix —
   текущая работа сосредоточена на global ML-подходе.

> Ранее в этом разделе значились cross-horizon стабильность и автоматизация
> sensitivity-перебора `volatility_quantile` — оба пункта **реализованы**:
> кросс-горизонтный sweep `horizon ∈ {7,14,28}` (`evaluation.horizons`,
> `tables/horizon_ranks.csv`) и `volatility_quantile_sweep`
> (`tables/volatility_quantile_sweep.csv`).
