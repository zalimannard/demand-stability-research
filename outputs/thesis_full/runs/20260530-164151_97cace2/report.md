# Анализ устойчивости моделей прогнозирования спроса — автоматический отчёт

_Документ перегенерируется при каждом запуске pipeline. Таблицы и графики хранятся в `outputs/tables/` и `outputs/figures/`._

## 1. Краткие выводы

На наборе `m5_dept_store` (70 серий, 133910 строк; 2011-01-29 → 2016-04-24) лучшая модель — **`ensemble`** с RMSE = **131.884** и MASE = 0.896. Она опережает худшую включённую модель на **67.4%** по RMSE. По устойчивости рангов под возмущениями лидирует **`naive_drift`**, по минимальной CV(RMSE) среди сценариев — **`tsb`**.

**Интегральный ответ.** При сведении точности и робастности в единый индекс устойчивости (50/50) лучший компромисс даёт **`theta`** (индекс = 0.749; больше = лучше) — см. §5.3.

**Практически устойчивые** модели (выполнены все 4 условия §1 методологии): `theta` — см. §5.4.

**Качество данных:** 
- доля нулей: 0.3%
- средняя длина серии: 1913
- таксономия SBC: {'smooth': 68, 'intermittent': 0, 'erratic': 2, 'lumpy': 0}

**Замечание о мощности:** в наборе 70 серий; критическая дистанция Nemenyi при α=0.05 = **2.371** ранг-единиц. Для отделимости моделей на 1 ранг при том же числе моделей нужно ≈ **394** серий.

## 2. Эксперимент

- Стратегия бэктеста: **rolling**, n_splits = 4, horizon = 28, step = 28, train_window = 730.
- Включённые модели: `seasonal_naive`, `naive_drift`, `elastic_net`, `random_forest`, `gradient_boosting`, `lightgbm`, `quantile_gbm`, `ets`, `theta`, `croston_sba`, `tsb`, `ensemble`, `router_intermittent`, `router_segment`
- Сценарии устойчивости: seeds [42, 77, 123], history_fractions [1.0, 0.7, 0.5], feature_drops [[], ['price'], ['calendar'], ['rolling'], ['fourier']], noise_levels [0.0, 0.02, 0.05], shocks: ['level_shift', 'variance_shift', 'supply_shock', 'promo_spike'].

## 3. Сравнение моделей (точечные оценки)

**Таблица 3.1.** Метрики моделей в агрегате.

| model_name | mean_mae | mean_rmse | mean_mape | mean_smape | std_rmse | std_mae | mean_mase | std_mase | cv_rmse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ensemble | 72.9207 | 131.8844 | 18.4367 | 16.182 | 25.3825 | 9.0006 | 0.8958 | 0.0444 | 0.1925 |
| lightgbm | 72.9969 | 132.1045 | 18.46 | 16.1936 | 25.4867 | 9.0022 | 0.8963 | 0.0444 | 0.1929 |
| router_intermittent | 72.9969 | 132.1045 | 18.46 | 16.1936 | 25.4867 | 9.0022 | 0.8963 | 0.0444 | 0.1929 |
| random_forest | 75.501 | 133.0212 | 17.5936 | 16.0594 | 19.4331 | 9.2128 | 0.9161 | 0.0702 | 0.1461 |
| gradient_boosting | 76.5145 | 134.6083 | 17.8962 | 17.3762 | 22.9849 | 11.2903 | 0.956 | 0.0895 | 0.1708 |
| router_segment | 74.5607 | 135.3285 | 17.2439 | 15.7742 | 21.6882 | 8.1376 | 0.8936 | 0.0636 | 0.1603 |
| theta | 76.4713 | 141.0366 | 17.6154 | 16.2586 | 8.0312 | 2.8468 | 0.893 | 0.0459 | 0.0569 |
| ets | 79.9569 | 144.9408 | 18.3232 | 16.8338 | 1.731 | 4.2913 | 0.9285 | 0.0582 | 0.0119 |
| quantile_gbm | 81.0917 | 149.4489 | 17.2134 | 16.8045 | 33.9229 | 14.4429 | 0.9427 | 0.096 | 0.227 |
| seasonal_naive | 97.7741 | 174.8101 | 21.8769 | 20.8082 | 17.0206 | 11.2044 | 1.129 | 0.0998 | 0.0974 |
| tsb | 108.9579 | 189.925 | 22.1263 | 20.3706 | 6.8188 | 2.1989 | 1.2289 | 0.0228 | 0.0359 |
| elastic_net | 115.8678 | 194.3463 | 31.5199 | 42.7467 | 27.1783 | 9.4345 | 1.5716 | 0.0355 | 0.1398 |
| croston_sba | 109.6674 | 200.6136 | 21.0009 | 20.3562 | 12.9997 | 4.9796 | 1.2191 | 0.0498 | 0.0648 |
| naive_drift | 237.5943 | 404.1901 | 49.8285 | 39.4271 | 55.4177 | 31.6822 | 2.7396 | 0.355 | 0.1371 |

### 3.1. WRMSSE (официальная метрика M5)

**Таблица 3.2.** WRMSSE моделей (меньше = лучше).

| model_name | wrmsse |
| --- | --- |
| router_segment | 0.8749 |
| ensemble | 0.8792 |
| router_intermittent | 0.8796 |
| lightgbm | 0.8796 |
| random_forest | 0.8937 |
| theta | 0.8987 |
| ets | 0.9219 |
| quantile_gbm | 0.931 |
| gradient_boosting | 0.9437 |
| tsb | 1.1236 |
| seasonal_naive | 1.1245 |
| croston_sba | 1.1601 |
| elastic_net | 1.474 |
| naive_drift | 2.3317 |

### 3.2. Bootstrap 95% доверительные интервалы по RMSE (ресэмпл серий)

**Таблица 3.3.** Средний RMSE с 95% bootstrap CI ресэмплом серий.

| model_name | metric | point_estimate | ci_lower | ci_upper | bootstrap_std | n_series |
| --- | --- | --- | --- | --- | --- | --- |
| ensemble | rmse | 95.4044 | 75.0151 | 118.0021 | 11.0141 | 70 |
| lightgbm | rmse | 95.5213 | 73.9862 | 118.8408 | 11.1282 | 70 |
| router_intermittent | rmse | 95.5213 | 75.7358 | 118.1105 | 10.9544 | 70 |
| router_segment | rmse | 97.6405 | 77.5461 | 122.7874 | 11.6345 | 70 |
| random_forest | rmse | 98.8126 | 78.4524 | 121.9009 | 11.2138 | 70 |
| theta | rmse | 99.6781 | 77.134 | 125.5001 | 12.1398 | 70 |
| gradient_boosting | rmse | 100.6926 | 80.0793 | 122.923 | 10.767 | 70 |
| ets | rmse | 102.724 | 78.139 | 128.7642 | 12.5654 | 70 |
| quantile_gbm | rmse | 107.5312 | 83.5913 | 134.557 | 13.0694 | 70 |
| seasonal_naive | rmse | 125.812 | 98.8903 | 156.2167 | 14.6546 | 70 |
| tsb | rmse | 135.0005 | 103.4222 | 167.6941 | 16.3911 | 70 |
| croston_sba | rmse | 141.2189 | 110.0218 | 175.7541 | 16.9831 | 70 |
| elastic_net | rmse | 143.6324 | 114.5568 | 174.9691 | 15.7544 | 70 |
| naive_drift | rmse | 280.7459 | 218.0422 | 352.5688 | 35.5705 | 70 |

_Forest plot: `figures/bootstrap_rmse.png`._

### 3.3. Сравнение с опубликованными результатами M5

**Таблица 3.4.** Лучшая модель в сравнении с опубликованными числами M5.

| model_name | wrmsse | closest_m5_benchmark | ratio_vs_top1 |
| --- | --- | --- | --- |
| router_segment | 0.8749 | Exp. smoothing top-down | 1.68× top-1 |
| ensemble | 0.8792 | Exp. smoothing top-down | 1.69× top-1 |
| router_intermittent | 0.8796 | Exp. smoothing top-down | 1.69× top-1 |

## 4. Статистическая значимость

### 4.1. Diebold–Mariano (squared loss, HLN-correction)

| model_a | model_b | loss | n_obs | dm_stat | p_value | winner |
| --- | --- | --- | --- | --- | --- | --- |
| croston_sba | elastic_net | se | 112 | 0.7075 | 0.4808 | tie |
| croston_sba | ensemble | se | 112 | 6.9443 | 0.0 | ensemble |
| croston_sba | ets | se | 112 | 5.9789 | 0.0 | ets |
| croston_sba | gradient_boosting | se | 112 | 7.2253 | 0.0 | gradient_boosting |
| croston_sba | lightgbm | se | 112 | 6.9118 | 0.0 | lightgbm |
| croston_sba | naive_drift | se | 112 | -10.2871 | 0.0 | croston_sba |
| croston_sba | quantile_gbm | se | 112 | 5.4504 | 0.0 | quantile_gbm |
| croston_sba | random_forest | se | 112 | 7.7755 | 0.0 | random_forest |
| croston_sba | router_intermittent | se | 112 | 6.9118 | 0.0 | router_intermittent |
| croston_sba | router_segment | se | 112 | 6.9005 | 0.0 | router_segment |
| croston_sba | seasonal_naive | se | 112 | 2.5692 | 0.0115 | seasonal_naive |
| croston_sba | theta | se | 112 | 6.406 | 0.0 | theta |
| croston_sba | tsb | se | 112 | 3.7727 | 0.0003 | tsb |
| elastic_net | ensemble | se | 112 | 10.1561 | 0.0 | ensemble |
| elastic_net | ets | se | 112 | 6.538 | 0.0 | ets |
| elastic_net | gradient_boosting | se | 112 | 11.3457 | 0.0 | gradient_boosting |
| elastic_net | lightgbm | se | 112 | 10.1211 | 0.0 | lightgbm |
| elastic_net | naive_drift | se | 112 | -11.5929 | 0.0 | elastic_net |
| elastic_net | quantile_gbm | se | 112 | 13.1525 | 0.0 | quantile_gbm |
| elastic_net | random_forest | se | 112 | 10.9217 | 0.0 | random_forest |

- **63** из 91 парных тестов отвергли равную точность при α=0.05.
- 1 пар помечены как `insufficient_sample` (выборки слишком малы для устойчивого HLN-DM).

### 4.2. Wilcoxon signed-rank (per-series MAE)

| model_a | model_b | n_series | wilcoxon_stat | p_value | median_mae_diff | winner |
| --- | --- | --- | --- | --- | --- | --- |
| croston_sba | elastic_net | 70 | 974.0 | 0.1161 | -10.6523 | tie |
| croston_sba | ensemble | 70 | 94.0 | 0.0 | 17.0931 | ensemble |
| croston_sba | ets | 70 | 300.0 | 0.0 | 14.0928 | ets |
| croston_sba | gradient_boosting | 70 | 131.0 | 0.0 | 11.3902 | gradient_boosting |
| croston_sba | lightgbm | 70 | 94.0 | 0.0 | 17.1401 | lightgbm |
| croston_sba | naive_drift | 70 | 3.0 | 0.0 | -67.0654 | croston_sba |
| croston_sba | quantile_gbm | 70 | 72.0 | 0.0 | 14.6657 | quantile_gbm |
| croston_sba | random_forest | 70 | 56.0 | 0.0 | 15.7222 | random_forest |
| croston_sba | router_intermittent | 70 | 94.0 | 0.0 | 17.1401 | router_intermittent |
| croston_sba | router_segment | 70 | 33.0 | 0.0 | 17.1401 | router_segment |
| croston_sba | seasonal_naive | 70 | 889.0 | 0.0386 | 1.3507 | seasonal_naive |
| croston_sba | theta | 70 | 219.0 | 0.0 | 14.4076 | theta |
| croston_sba | tsb | 70 | 1157.0 | 0.6168 | -0.1548 | tie |
| elastic_net | ensemble | 70 | 2.0 | 0.0 | 25.457 | ensemble |
| elastic_net | ets | 70 | 219.0 | 0.0 | 24.3776 | ets |
| elastic_net | gradient_boosting | 70 | 17.0 | 0.0 | 22.5607 | gradient_boosting |
| elastic_net | lightgbm | 70 | 2.0 | 0.0 | 25.5211 | lightgbm |
| elastic_net | naive_drift | 70 | 169.0 | 0.0 | -59.4963 | elastic_net |
| elastic_net | quantile_gbm | 70 | 14.0 | 0.0 | 20.6097 | quantile_gbm |
| elastic_net | random_forest | 70 | 7.0 | 0.0 | 21.8933 | random_forest |

- **62** из 91 пар различаются значимо при α=0.05.

### 4.3. Friedman + Nemenyi критическая дистанция

- Friedman p-value: **2.368e-100**
- Критическая дистанция Nemenyi (α=0.05): **2.371**

**Таблица 4.1.** Средние ранги по сериям.

| model_name | mean_rank |
| --- | --- |
| theta | 4.5571 |
| router_segment | 4.65 |
| ensemble | 4.6857 |
| lightgbm | 4.8929 |
| router_intermittent | 4.8929 |
| ets | 5.3143 |
| random_forest | 5.5786 |
| quantile_gbm | 6.9429 |
| gradient_boosting | 7.4 |
| tsb | 9.6857 |
| seasonal_naive | 10.4429 |
| croston_sba | 10.5429 |
| elastic_net | 11.6714 |
| naive_drift | 13.7429 |

_Diagram: `figures/mcb_diagram.png`._

## 5. Устойчивость к возмущениям

**Таблица 5.1.** Агрегаты устойчивости по сценариям. Меньше CV(RMSE) и rank_std — лучше.

| model_name | mean_rmse | std_rmse | worst_rmse | cv_rmse | worst_fold_degradation | scenario | rank_std | rank_min | rank_max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| croston_sba | 200.6136 | 12.9997 | 213.8679 | 0.0648 | 0.0661 | time_splits | 1.9612 | 6 | 13 |
| elastic_net | 194.3463 | 27.1783 | 222.6405 | 0.1398 | 0.1456 | time_splits | 0.7703 | 11 | 13 |
| ensemble | 131.8844 | 25.3825 | 158.3179 | 0.1925 | 0.2004 | time_splits | 2.8138 | 1 | 9 |
| ets | 144.9408 | 1.731 | 147.4352 | 0.0119 | 0.0172 | time_splits | 2.977 | 1 | 9 |
| gradient_boosting | 134.6083 | 22.9849 | 154.0096 | 0.1708 | 0.1441 | time_splits | 2.4088 | 1 | 8 |
| lightgbm | 132.1045 | 25.4867 | 158.3179 | 0.1929 | 0.1984 | time_splits | 3.1308 | 1 | 11 |
| naive_drift | 404.1901 | 55.4177 | 447.5244 | 0.1371 | 0.1072 | time_splits | 0.0 | 14 | 14 |
| quantile_gbm | 149.4489 | 33.9229 | 196.1484 | 0.227 | 0.3125 | time_splits | 1.859 | 4 | 10 |
| random_forest | 133.0212 | 19.4331 | 151.0761 | 0.1461 | 0.1357 | time_splits | 2.9511 | 1 | 12 |
| router_intermittent | 132.1045 | 25.4867 | 158.3179 | 0.1929 | 0.1984 | time_splits | 3.2783 | 2 | 12 |
| router_segment | 135.3285 | 21.6882 | 158.2841 | 0.1603 | 0.1696 | time_splits | 1.8694 | 4 | 10 |
| seasonal_naive | 174.8101 | 17.0206 | 193.4694 | 0.0974 | 0.1067 | time_splits | 2.1989 | 4 | 10 |
| theta | 141.0366 | 8.0312 | 149.0992 | 0.0569 | 0.0572 | time_splits | 2.3812 | 1 | 7 |
| tsb | 189.925 | 6.8188 | 198.3318 | 0.0359 | 0.0443 | time_splits | 1.989 | 5 | 12 |

Детально по сценариям: `tables/scenario_stability.csv`. Тепловая карта: `figures/stability_heatmap.png`. Эволюция рангов: `figures/rank_stability.png`. CV-сводка: `figures/cv_comparison.png`.

**Таблица 5.2.** Наихудшее Δ-RMSE (%) по типу сценария относительно лучшего у модели.

| model_name | scenario | rmse_delta_pct |
| --- | --- | --- |
| router_intermittent | shock | 135.8322 |
| lightgbm | shock | 135.8322 |
| router_segment | shock | 123.0466 |
| ensemble | shock | 107.484 |
| random_forest | shock | 101.4412 |
| elastic_net | shock | 81.8814 |
| gradient_boosting | shock | 75.5617 |
| lightgbm | feature_drop | 56.2998 |
| router_intermittent | feature_drop | 56.2998 |
| ensemble | feature_drop | 54.1746 |
| elastic_net | feature_drop | 52.1864 |
| router_segment | feature_drop | 51.9416 |
| gradient_boosting | feature_drop | 49.5626 |
| quantile_gbm | shock | 43.0505 |
| quantile_gbm | history_fraction | 30.9285 |

### 5.3. Сводный индекс устойчивости (точность × робастность)

**Таблица 5.3.** Сводный индекс устойчивости = 50% оценка точности + 50% оценка робастности (робастность штрафует CV(RMSE) по возмущениям и разброс рангов). Больше = лучше.

| model_name | mean_rmse | cv_rmse | rank_std | accuracy_score | robustness_score | stability_index |
| --- | --- | --- | --- | --- | --- | --- |
| theta | 141.0366 | 0.0569 | 2.3812 | 0.9664 | 0.5322 | 0.7493 |
| ets | 144.9408 | 0.0119 | 2.977 | 0.9521 | 0.546 | 0.749 |
| tsb | 189.925 | 0.0359 | 1.989 | 0.7869 | 0.6409 | 0.7139 |
| router_segment | 135.3285 | 0.1603 | 1.8694 | 0.9874 | 0.37 | 0.6787 |
| elastic_net | 194.3463 | 0.1398 | 0.7703 | 0.7706 | 0.5851 | 0.6779 |
| croston_sba | 200.6136 | 0.0648 | 1.9612 | 0.7476 | 0.578 | 0.6628 |
| seasonal_naive | 174.8101 | 0.0974 | 2.1989 | 0.8424 | 0.466 | 0.6542 |
| gradient_boosting | 134.6083 | 0.1708 | 2.4088 | 0.99 | 0.2634 | 0.6267 |
| random_forest | 133.0212 | 0.1461 | 2.9511 | 0.9958 | 0.238 | 0.6169 |
| quantile_gbm | 149.4489 | 0.227 | 1.859 | 0.9355 | 0.2165 | 0.576 |
| ensemble | 131.8844 | 0.1925 | 2.8138 | 1.0 | 0.1511 | 0.5756 |
| lightgbm | 132.1045 | 0.1929 | 3.1308 | 0.9992 | 0.1017 | 0.5504 |
| router_intermittent | 132.1045 | 0.1929 | 3.2783 | 0.9992 | 0.0792 | 0.5392 |
| naive_drift | 404.1901 | 0.1371 | 0.0 | 0.0 | 0.709 | 0.3545 |

### 5.4. Формальный критерий «практической устойчивости» (§1 методологии)

**Таблица 5.4.** Проверка четырёх условий §1 по моделям (топ-3 ранг Nemenyi, CV(RMSE) ≤ медианы, worst-fold деградация < 15%, деградация на volatile-сегменте ≤ 5%). `practically_stable` = все четыре выполнены.

| model_name | cv_rmse | worst_fold_degradation | mean_rank | rank_position | c_top_rank | cv_median | c_cv_below_median | c_worst_fold | volatile_rel_degradation | c_volatile_robust | conditions_met | practically_stable |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| theta | 0.0569 | 0.0572 | 4.5571 | 1 | True | 0.143 | True | True | 0.0039 | True | 4 | True |
| ets | 0.0119 | 0.0172 | 5.3143 | 6 | False | 0.143 | True | True | 0.0021 | True | 3 | False |
| tsb | 0.0359 | 0.0443 | 9.6857 | 10 | False | 0.143 | True | True | -0.0 | True | 3 | False |
| croston_sba | 0.0648 | 0.0661 | 10.5429 | 12 | False | 0.143 | True | True | -0.0 | True | 3 | False |
| seasonal_naive | 0.0974 | 0.1067 | 10.4429 | 11 | False | 0.143 | True | True | 0.0013 | True | 3 | False |
| naive_drift | 0.1371 | 0.1072 | 13.7429 | 14 | False | 0.143 | True | True | 0.0101 | True | 3 | False |
| elastic_net | 0.1398 | 0.1456 | 11.6714 | 13 | False | 0.143 | True | True | 0.0852 | False | 2 | False |
| random_forest | 0.1461 | 0.1357 | 5.5786 | 7 | False | 0.143 | False | True | 0.0561 | False | 1 | False |
| router_segment | 0.1603 | 0.1696 | 4.65 | 2 | True | 0.143 | False | False | 0.0996 | False | 1 | False |
| gradient_boosting | 0.1708 | 0.1441 | 7.4 | 9 | False | 0.143 | False | True | 0.0512 | False | 1 | False |
| ensemble | 0.1925 | 0.2004 | 4.6857 | 3 | True | 0.143 | False | False | 0.1457 | False | 1 | False |
| quantile_gbm | 0.227 | 0.3125 | 6.9429 | 8 | False | 0.143 | False | False | 0.0468 | True | 1 | False |
| lightgbm | 0.1929 | 0.1984 | 4.8929 | 4 | False | 0.143 | False | False | 0.1487 | False | 0 | False |
| router_intermittent | 0.1929 | 0.1984 | 4.8929 | 5 | False | 0.143 | False | False | 0.1487 | False | 0 | False |

## 6. Сегментный анализ (calm vs volatile)

**Таблица 6.1.** Сегментные метрики с дельтами от calm-baseline модели.

| model_name | segment | mean_rmse | mean_rmse_delta | worst_rmse_delta | mean_mae_delta |
| --- | --- | --- | --- | --- | --- |
| theta | calm | 126.0233 | 2.0575 | 13.6909 | 1.1375 |
| ets | calm | 130.4656 | 1.0235 | 8.1601 | 0.45 |
| random_forest | calm | 145.1405 | 12.9281 | 147.1629 | 6.9305 |
| gradient_boosting | calm | 145.954 | 9.5202 | 91.7709 | 5.0128 |
| ensemble | calm | 157.0471 | 20.9855 | 144.6142 | 13.5424 |
| seasonal_naive | calm | 157.2456 | 0.4552 | 6.8438 | 0.6203 |
| lightgbm | calm | 159.8159 | 23.4291 | 184.6904 | 13.9526 |
| router_intermittent | calm | 159.8159 | 23.4291 | 184.6904 | 13.9526 |
| router_segment | calm | 160.4215 | 24.4301 | 169.1603 | 13.9254 |
| quantile_gbm | calm | 162.8928 | 11.4867 | 55.8516 | 6.2678 |
| tsb | calm | 186.0271 | -0.0006 | 0.0 | -0.0001 |
| croston_sba | calm | 196.595 | -0.0009 | 0.0 | -0.0003 |
| elastic_net | calm | 217.7573 | 19.794 | 140.4497 | 17.6807 |
| naive_drift | calm | 424.5061 | 0.6399 | 11.295 | 1.3611 |
| gradient_boosting | volatile | 142.1442 | 6.9201 | 68.2325 | 4.9515 |
| random_forest | volatile | 146.1072 | 7.7624 | 88.0384 | 4.4081 |
| ensemble | volatile | 146.6917 | 18.6584 | 122.4079 | 10.5221 |
| lightgbm | volatile | 147.0756 | 19.0417 | 153.9915 | 10.8571 |
| router_intermittent | volatile | 147.0756 | 19.0417 | 153.9915 | 10.8571 |
| router_segment | volatile | 151.8505 | 13.756 | 136.7283 | 7.0804 |
| quantile_gbm | volatile | 161.6242 | 7.2288 | 41.9453 | 4.1606 |
| theta | volatile | 175.6408 | 0.689 | 13.1109 | 0.6761 |
| ets | volatile | 176.2556 | 0.3636 | 8.3185 | 0.2547 |
| tsb | volatile | 199.0132 | -0.0005 | 0.0 | -0.0001 |
| elastic_net | volatile | 206.7722 | 16.2302 | 110.0257 | 11.7647 |
| croston_sba | volatile | 210.6934 | -0.0006 | 0.0 | -0.0002 |
| seasonal_naive | volatile | 212.9476 | 0.2851 | 4.281 | 0.8517 |
| naive_drift | volatile | 368.4281 | 3.6945 | 51.1489 | 4.0803 |

### 6.1. Регимы по времени (rolling-CV)

| model_name | time_regime | rmse | mae | n_obs |
| --- | --- | --- | --- | --- |
| random_forest | calm_window | 125.1034 | 70.1531 | 5506 |
| gradient_boosting | calm_window | 128.4603 | 71.9617 | 5506 |
| ensemble | calm_window | 130.1644 | 69.5475 | 5506 |
| lightgbm | calm_window | 130.4959 | 69.6545 | 5506 |
| router_intermittent | calm_window | 130.4959 | 69.6545 | 5506 |
| router_segment | calm_window | 133.6678 | 71.0796 | 5506 |
| theta | calm_window | 140.768 | 73.6482 | 5506 |
| quantile_gbm | calm_window | 141.4158 | 75.1014 | 5506 |
| ets | calm_window | 142.4941 | 75.5747 | 5506 |
| seasonal_naive | calm_window | 163.7832 | 90.4344 | 5506 |
| tsb | calm_window | 180.5869 | 101.9966 | 5506 |
| elastic_net | calm_window | 190.7202 | 115.6464 | 5506 |
| croston_sba | calm_window | 191.2016 | 103.0045 | 5506 |
| naive_drift | calm_window | 409.6662 | 233.4388 | 5506 |
| ensemble | volatile_window | 141.7034 | 80.878 | 2334 |
| lightgbm | volatile_window | 141.7198 | 80.8818 | 2334 |
| router_intermittent | volatile_window | 141.7198 | 80.8818 | 2334 |
| theta | volatile_window | 142.2405 | 83.1312 | 2334 |
| router_segment | volatile_window | 143.3622 | 82.7727 | 2334 |
| ets | volatile_window | 150.5805 | 90.2948 | 2334 |
| gradient_boosting | volatile_window | 152.5309 | 87.2548 | 2334 |
| random_forest | volatile_window | 153.1907 | 88.1168 | 2334 |
| quantile_gbm | volatile_window | 175.3456 | 95.2232 | 2334 |
| seasonal_naive | volatile_window | 200.2404 | 115.0887 | 2334 |
| elastic_net | volatile_window | 207.1842 | 116.39 | 2334 |
| tsb | volatile_window | 210.5958 | 125.38 | 2334 |
| croston_sba | volatile_window | 222.196 | 125.3853 | 2334 |
| naive_drift | volatile_window | 400.7405 | 247.3975 | 2334 |

### 6.2. Корреляция Спирмена: CV серии ↔ её RMSE

| model_name | n_series | spearman_rho | spearman_p | median_cv | median_rmse |
| --- | --- | --- | --- | --- | --- |
| croston_sba | 70 | -0.2819 | 0.0181 | 0.3151 | 90.073 |
| elastic_net | 70 | -0.2924 | 0.014 | 0.3151 | 92.9304 |
| ensemble | 70 | -0.2743 | 0.0216 | 0.3151 | 68.5046 |
| ets | 70 | -0.2904 | 0.0147 | 0.3151 | 70.4051 |
| gradient_boosting | 70 | -0.2668 | 0.0256 | 0.3151 | 73.5186 |
| lightgbm | 70 | -0.2745 | 0.0215 | 0.3151 | 68.4626 |
| naive_drift | 70 | -0.2662 | 0.0259 | 0.3151 | 159.3078 |
| quantile_gbm | 70 | -0.2478 | 0.0386 | 0.3151 | 71.7556 |
| random_forest | 70 | -0.2569 | 0.0318 | 0.3151 | 68.5072 |
| router_intermittent | 70 | -0.2745 | 0.0215 | 0.3151 | 68.4626 |
| router_segment | 70 | -0.2508 | 0.0362 | 0.3151 | 69.2235 |
| seasonal_naive | 70 | -0.2667 | 0.0256 | 0.3151 | 93.0913 |
| theta | 70 | -0.2945 | 0.0133 | 0.3151 | 69.0463 |
| tsb | 70 | -0.2807 | 0.0186 | 0.3151 | 88.1723 |

### 6.3. Чувствительность к выбору квантиля сегментации

RMSE по (модель, сегмент) при разных порогах квантиля волатильности.

| quantile | model_name | segment | rmse | mae | n_obs |
| --- | --- | --- | --- | --- | --- |
| 0.5 | croston_sba | calm | 219.2683 | 123.4756 | 3920 |
| 0.5 | croston_sba | volatile | 180.7388 | 95.8591 | 3920 |
| 0.5 | elastic_net | calm | 223.0838 | 136.318 | 3920 |
| 0.5 | elastic_net | volatile | 163.9591 | 95.4176 | 3920 |
| 0.5 | ensemble | calm | 153.2639 | 84.4937 | 3920 |
| 0.5 | ensemble | volatile | 110.741 | 61.3477 | 3920 |
| 0.5 | ets | calm | 143.6711 | 87.2764 | 3920 |
| 0.5 | ets | volatile | 146.2149 | 72.6374 | 3920 |
| 0.5 | gradient_boosting | calm | 152.0944 | 87.2273 | 3920 |
| 0.5 | gradient_boosting | volatile | 117.8919 | 65.8018 | 3920 |
| 0.5 | lightgbm | calm | 153.6717 | 84.6478 | 3920 |
| 0.5 | lightgbm | volatile | 110.7365 | 61.346 | 3920 |
| 0.5 | naive_drift | calm | 472.6198 | 282.0759 | 3920 |
| 0.5 | naive_drift | volatile | 328.5977 | 193.1128 | 3920 |
| 0.5 | quantile_gbm | calm | 169.1975 | 91.2584 | 3920 |
| 0.5 | quantile_gbm | volatile | 133.2978 | 70.9251 | 3920 |
| 0.5 | random_forest | calm | 146.7198 | 84.3034 | 3920 |
| 0.5 | random_forest | volatile | 120.1211 | 66.6986 | 3920 |
| 0.5 | router_intermittent | calm | 153.6717 | 84.6478 | 3920 |
| 0.5 | router_intermittent | volatile | 110.7365 | 61.346 | 3920 |
| 0.5 | router_segment | calm | 153.0864 | 84.6752 | 3920 |
| 0.5 | router_segment | volatile | 117.8887 | 64.4462 | 3920 |
| 0.5 | seasonal_naive | calm | 173.9039 | 105.723 | 3920 |
| 0.5 | seasonal_naive | volatile | 176.9439 | 89.8253 | 3920 |
| 0.5 | theta | calm | 137.2486 | 82.2821 | 3920 |
| 0.5 | theta | volatile | 145.0593 | 70.6605 | 3920 |
| 0.5 | tsb | calm | 206.9033 | 122.1641 | 3920 |
| 0.5 | tsb | volatile | 171.4752 | 95.7518 | 3920 |
| 0.6 | croston_sba | calm | 207.4882 | 116.675 | 4704 |
| 0.6 | croston_sba | volatile | 190.6682 | 99.156 | 3136 |
| 0.6 | elastic_net | calm | 209.4763 | 127.7711 | 4704 |
| 0.6 | elastic_net | volatile | 173.1783 | 98.0127 | 3136 |
| 0.6 | ensemble | calm | 144.0494 | 80.1747 | 4704 |
| 0.6 | ensemble | volatile | 116.4748 | 62.0396 | 3136 |
| 0.6 | ets | calm | 136.3101 | 83.557 | 4704 |
| 0.6 | ets | volatile | 157.0177 | 74.5568 | 3136 |
| 0.6 | gradient_boosting | calm | 143.6433 | 83.0419 | 4704 |
| 0.6 | gradient_boosting | volatile | 123.8504 | 66.7235 | 3136 |
| 0.6 | lightgbm | calm | 144.4106 | 80.3006 | 4704 |
| 0.6 | lightgbm | volatile | 116.4701 | 62.0413 | 3136 |
| 0.6 | naive_drift | calm | 449.9643 | 268.9889 | 4704 |
| 0.6 | naive_drift | volatile | 332.3863 | 190.5025 | 3136 |
| 0.6 | quantile_gbm | calm | 159.8945 | 87.0588 | 4704 |
| 0.6 | quantile_gbm | volatile | 140.1632 | 72.1411 | 3136 |
| 0.6 | random_forest | calm | 138.8594 | 80.55 | 4704 |
| 0.6 | random_forest | volatile | 126.5773 | 67.9274 | 3136 |
| 0.6 | router_intermittent | calm | 144.4106 | 80.3006 | 4704 |
| 0.6 | router_intermittent | volatile | 116.4701 | 62.0413 | 3136 |
| 0.6 | router_segment | calm | 143.8917 | 80.3234 | 4704 |
| 0.6 | router_segment | volatile | 124.937 | 65.9166 | 3136 |
| 0.6 | seasonal_naive | calm | 164.04 | 100.1614 | 4704 |
| 0.6 | seasonal_naive | volatile | 191.2484 | 94.1932 | 3136 |
| 0.6 | theta | calm | 130.3976 | 78.9231 | 4704 |
| 0.6 | theta | volatile | 156.0254 | 72.7937 | 3136 |
| 0.6 | tsb | calm | 195.9658 | 116.0037 | 4704 |
| 0.6 | tsb | volatile | 180.7263 | 98.3893 | 3136 |
| 0.7 | croston_sba | calm | 196.5959 | 111.5507 | 5488 |
| 0.7 | croston_sba | volatile | 210.6941 | 105.273 | 2352 |
| 0.7 | elastic_net | calm | 197.9632 | 120.8075 | 5488 |
| 0.7 | elastic_net | volatile | 190.542 | 104.3417 | 2352 |
| 0.7 | ensemble | calm | 136.0616 | 76.4195 | 5488 |
| 0.7 | ensemble | volatile | 128.0333 | 64.7566 | 2352 |
| 0.7 | ets | calm | 129.4422 | 79.7491 | 5488 |
| 0.7 | ets | volatile | 175.892 | 80.4419 | 2352 |
| 0.7 | gradient_boosting | calm | 136.4339 | 79.7467 | 5488 |
| 0.7 | gradient_boosting | volatile | 135.2241 | 68.9728 | 2352 |
| 0.7 | lightgbm | calm | 136.3869 | 76.5239 | 5488 |
| 0.7 | lightgbm | volatile | 128.034 | 64.7671 | 2352 |
| 0.7 | naive_drift | calm | 423.8662 | 251.7554 | 5488 |
| 0.7 | naive_drift | volatile | 364.7337 | 204.5519 | 2352 |
| 0.7 | quantile_gbm | calm | 151.4061 | 83.3813 | 5488 |
| 0.7 | quantile_gbm | volatile | 154.3954 | 75.7494 | 2352 |
| 0.7 | random_forest | calm | 132.2125 | 77.7041 | 5488 |
| 0.7 | random_forest | volatile | 138.3449 | 70.3603 | 2352 |
| 0.7 | router_intermittent | calm | 136.3869 | 76.5239 | 5488 |
| 0.7 | router_intermittent | volatile | 128.034 | 64.7671 | 2352 |
| 0.7 | router_segment | calm | 135.9914 | 76.6941 | 5488 |
| 0.7 | router_segment | volatile | 138.0945 | 69.5828 | 2352 |
| 0.7 | seasonal_naive | calm | 156.7904 | 96.7201 | 5488 |
| 0.7 | seasonal_naive | volatile | 212.6625 | 100.2334 | 2352 |
| 0.7 | theta | calm | 123.9657 | 75.5483 | 5488 |
| 0.7 | theta | volatile | 174.9518 | 78.625 | 2352 |
| 0.7 | tsb | calm | 186.0277 | 111.1544 | 5488 |
| 0.7 | tsb | volatile | 199.0137 | 103.8329 | 2352 |
| 0.8 | croston_sba | calm | 212.7205 | 121.7364 | 6272 |
| 0.8 | croston_sba | volatile | 144.439 | 61.3914 | 1568 |
| 0.8 | elastic_net | calm | 209.7743 | 127.6526 | 6272 |
| 0.8 | elastic_net | volatile | 124.9057 | 68.7282 | 1568 |
| 0.8 | ensemble | calm | 142.677 | 80.5424 | 6272 |
| 0.8 | ensemble | volatile | 89.1998 | 42.4339 | 1568 |
| 0.8 | ets | calm | 146.4734 | 86.2271 | 6272 |
| 0.8 | ets | volatile | 138.6817 | 54.8764 | 1568 |
| 0.8 | gradient_boosting | calm | 143.7322 | 84.1705 | 6272 |
| 0.8 | gradient_boosting | volatile | 99.7107 | 45.8907 | 1568 |
| 0.8 | lightgbm | calm | 142.9514 | 80.6348 | 6272 |
| 0.8 | lightgbm | volatile | 89.1824 | 42.4454 | 1568 |
| 0.8 | naive_drift | calm | 440.3454 | 267.6479 | 6272 |
| 0.8 | naive_drift | volatile | 229.6704 | 117.3801 | 1568 |
| 0.8 | quantile_gbm | calm | 160.0415 | 88.8426 | 6272 |
| 0.8 | quantile_gbm | volatile | 116.3489 | 50.0882 | 1568 |
| 0.8 | random_forest | calm | 139.4791 | 82.4009 | 6272 |
| 0.8 | random_forest | volatile | 109.8714 | 47.9013 | 1568 |
| 0.8 | router_intermittent | calm | 142.9514 | 80.6348 | 6272 |
| 0.8 | router_intermittent | volatile | 89.1824 | 42.4454 | 1568 |
| 0.8 | router_segment | calm | 143.512 | 81.6387 | 6272 |
| 0.8 | router_segment | volatile | 104.643 | 46.2488 | 1568 |
| 0.8 | seasonal_naive | calm | 178.8922 | 105.8477 | 6272 |
| 0.8 | seasonal_naive | volatile | 160.8405 | 65.4796 | 1568 |
| 0.8 | theta | calm | 141.9661 | 82.1691 | 6272 |
| 0.8 | theta | volatile | 138.1338 | 53.6802 | 1568 |
| 0.8 | tsb | calm | 201.036 | 121.0572 | 6272 |
| 0.8 | tsb | volatile | 137.3675 | 60.5608 | 1568 |

## 7. Вероятностный прогноз

**Таблица 7.1.** Pinball loss и эмпирическое покрытие квантильного GBM.

| quantile | pinball_loss | empirical_coverage |
| --- | --- | --- |
| 0.1 | 17.5982 | 0.0837 |
| 0.5 | 33.027 | 0.4536 |
| 0.9 | 16.6199 | 0.8286 |

_n_obs = 1960; график калибровки: `figures/quantile_calibration.png`._

**Conformal prediction (split):**
- target_coverage = 0.90, empirical_coverage = 0.867, mean_width = 270.917

- CRPS = **49.5092** (оценка по сетке квантилей)

## 8. Диагностика остатков

| model_name | n_obs | mean_residual | std_residual | skewness | kurtosis | ljung_box_stat | ljung_box_pvalue | het_pvalue | het_r2 | jarque_bera_stat | jarque_bera_pvalue |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| croston_sba | 7840 | 46.7115 | 195.4366 | 2.4643 | 10.354 | 14180.2792 | 0.0 | 0.0 | 0.2118 | 42955.3874 | 0.0 |
| elastic_net | 7840 | 94.893 | 171.2412 | 2.5512 | 10.6286 | 9531.1854 | 0.0 | 0.0 | 0.2368 | 45406.825 | 0.0 |
| ensemble | 7840 | 27.7704 | 130.7964 | 2.6102 | 16.0314 | 4996.4728 | 0.0 | 0.0 | 0.1791 | 92858.3977 | 0.0 |
| ets | 7840 | 24.1387 | 142.9336 | 2.0212 | 15.1476 | 3613.5332 | 0.0 | 0.0 | 0.1282 | 80291.7953 | 0.0 |
| gradient_boosting | 7840 | 43.4822 | 128.9458 | 2.2989 | 13.875 | 5223.0349 | 0.0 | 0.0 | 0.1896 | 69793.9239 | 0.0 |
| lightgbm | 7840 | 27.8088 | 131.0253 | 2.6245 | 16.1615 | 5028.6431 | 0.0 | 0.0 | 0.1773 | 94323.8785 | 0.0 |
| naive_drift | 7840 | -176.3317 | 366.875 | -2.0171 | 6.6646 | 5320.6692 | 0.0 | 0.0 | 0.4793 | 19826.0943 | 0.0 |
| quantile_gbm | 7840 | 45.1708 | 145.4659 | 2.9513 | 18.2683 | 6116.6185 | 0.0 | 0.0 | 0.1358 | 120400.319 | 0.0 |
| random_forest | 7840 | 26.4504 | 131.4552 | 2.2499 | 14.2316 | 4977.3331 | 0.0 | 0.0 | 0.1686 | 72776.9416 | 0.0 |
| router_intermittent | 7840 | 27.8088 | 131.0253 | 2.6245 | 16.1615 | 5028.6431 | 0.0 | 0.0 | 0.1773 | 94323.8785 | 0.0 |
| router_segment | 7840 | 27.8427 | 133.7672 | 2.4958 | 14.8609 | 4225.8765 | 0.0 | 0.0 | 0.1798 | 80282.2161 | 0.0 |
| seasonal_naive | 7840 | 33.8438 | 172.146 | 1.371 | 13.2014 | 5405.837 | 0.0 | 0.0 | 0.1324 | 59386.3575 | 0.0 |
| theta | 7840 | 26.8495 | 138.6407 | 2.2708 | 16.6295 | 3860.563 | 0.0 | 0.0 | 0.1217 | 97073.7833 | 0.0 |
| tsb | 7840 | 17.8408 | 189.1894 | 1.925 | 9.207 | 14087.253 | 0.0 | 0.0 | 0.2356 | 32533.5482 | 0.0 |

- Ljung-Box отвергает независимость остатков у **14/14** моделей.
- Breusch-Pagan отвергает гомоскедастичность у **14/14** моделей.

_`figures/residual_diagnostics.png`_

## 9. Кросс-горизонт

Средний ранг модели на каждом горизонте.

| model_name | rmse | rank | horizon |
| --- | --- | --- | --- |
| lightgbm | 90.2748 | 1 | 7 |
| router_intermittent | 90.2748 | 2 | 7 |
| ensemble | 90.4997 | 3 | 7 |
| gradient_boosting | 96.1108 | 4 | 7 |
| router_segment | 97.7879 | 5 | 7 |
| quantile_gbm | 102.462 | 6 | 7 |
| random_forest | 102.4956 | 7 | 7 |
| theta | 109.0529 | 8 | 7 |
| ets | 113.3201 | 9 | 7 |
| elastic_net | 128.1154 | 10 | 7 |
| seasonal_naive | 148.038 | 11 | 7 |
| croston_sba | 183.5555 | 12 | 7 |
| tsb | 185.0366 | 13 | 7 |
| naive_drift | 347.2223 | 14 | 7 |
| gradient_boosting | 113.3395 | 1 | 14 |
| ensemble | 113.9284 | 2 | 14 |
| lightgbm | 114.024 | 3 | 14 |
| router_intermittent | 114.024 | 4 | 14 |
| random_forest | 116.2955 | 5 | 14 |
| quantile_gbm | 117.7846 | 6 | 14 |
| router_segment | 119.6563 | 7 | 14 |
| theta | 143.4693 | 8 | 14 |
| ets | 148.2186 | 9 | 14 |
| elastic_net | 154.303 | 10 | 14 |
| seasonal_naive | 158.7105 | 11 | 14 |
| croston_sba | 186.482 | 12 | 14 |
| tsb | 186.5276 | 13 | 14 |
| naive_drift | 354.6736 | 14 | 14 |
| ensemble | 131.8844 | 1 | 28 |
| lightgbm | 132.1045 | 2 | 28 |
| router_intermittent | 132.1045 | 3 | 28 |
| random_forest | 133.0212 | 4 | 28 |
| gradient_boosting | 134.6083 | 5 | 28 |
| router_segment | 135.3285 | 6 | 28 |
| theta | 141.0366 | 7 | 28 |
| ets | 144.9408 | 8 | 28 |
| quantile_gbm | 149.4489 | 9 | 28 |
| seasonal_naive | 174.8101 | 10 | 28 |
| tsb | 189.925 | 11 | 28 |
| elastic_net | 194.3463 | 12 | 28 |
| croston_sba | 200.6136 | 13 | 28 |
| naive_drift | 404.1901 | 14 | 28 |

## 10. Дрифт фич train→test

Топ фич по PSI. Severity ≥ 0.25 — значимый дрифт.

| feature | psi | ks_stat | ks_p | severity |
| --- | --- | --- | --- | --- |
| sell_price | 1.4251 | 0.1051 | 0.0 | significant |
| snap_CA | 0.0 | 0.0284 | 0.0938 | low |
| snap_TX | 0.0 | 0.0284 | 0.0938 | low |
| snap_WI | 0.0 | 0.0284 | 0.0938 | low |

## 12. Структурные сломы

CUSUM и binary-segmentation по сериям (топ-20).

| series_id | n_obs | cusum_max | cusum_break_idx | cusum_crossing_5pct | binseg_break_idx |
| --- | --- | --- | --- | --- | --- |
| FOODS_1_CA_1 | 1913 | 9.4382 | 74 | True | 412 |
| FOODS_1_CA_2 | 1913 | 4.8148 | 88 | True | 302 |
| FOODS_1_CA_3 | 1913 | 8.2698 | 67 | True | 357 |
| FOODS_1_CA_4 | 1913 | 12.6896 | 37 | True | 418 |
| FOODS_1_TX_1 | 1913 | 10.8792 | 49 | True | 333 |
| FOODS_1_TX_2 | 1913 | 8.3334 | 55 | True | 342 |
| FOODS_1_TX_3 | 1913 | 13.2737 | 44 | True | 636 |
| FOODS_1_WI_1 | 1913 | 7.0916 | 95 | True | 357 |
| FOODS_1_WI_2 | 1913 | 12.7244 | 50 | True | 488 |
| FOODS_1_WI_3 | 1913 | 6.1484 | 60 | True | 305 |
| FOODS_2_CA_1 | 1913 | 4.3591 | 641 | True | 1337 |
| FOODS_2_CA_2 | 1913 | 14.4555 | 234 | True | 1589 |
| FOODS_2_CA_3 | 1913 | 2.485 | 378 | True | 1678 |
| FOODS_2_CA_4 | 1913 | 8.5661 | 144 | True | 1338 |
| FOODS_2_TX_1 | 1913 | 3.5828 | 380 | True | 1492 |
| FOODS_2_TX_2 | 1913 | 5.1525 | 193 | True | 786 |
| FOODS_2_TX_3 | 1913 | 7.3962 | 514 | True | 1496 |
| FOODS_2_WI_1 | 1913 | 16.8913 | 54 | True | 636 |
| FOODS_2_WI_2 | 1913 | 13.3913 | 54 | True | 490 |
| FOODS_2_WI_3 | 1913 | 7.8206 | 76 | True | 779 |

## 13. Иерархическая реконсиляция (MinT)

Выигрыш MinT-реконсиляции на bottom-level RMSE.

| model_name | weighting | rmse_unreconciled | rmse_reconciled | delta_rmse | improvement_pct | n_levels | n_bottom |
| --- | --- | --- | --- | --- | --- | --- | --- |
| seasonal_naive | ols | 175.4305 | 175.4305 | -0.0 | 0.0 | 84 | 70 |
| theta | ols | 141.208 | 141.208 | -0.0 | 0.0 | 84 | 70 |
| ets | ols | 144.9486 | 144.9486 | -0.0 | 0.0 | 84 | 70 |
| naive_drift | ols | 407.0295 | 407.0295 | -0.0 | 0.0 | 84 | 70 |
| tsb | ols | 190.0167 | 190.0167 | -0.0 | 0.0 | 84 | 70 |
| croston_sba | ols | 200.9292 | 200.9292 | -0.0 | 0.0 | 84 | 70 |
| ensemble | ols | 133.7038 | 133.7038 | -0.0 | 0.0 | 84 | 70 |
| elastic_net | ols | 195.7664 | 195.7664 | -0.0 | 0.0 | 84 | 70 |
| gradient_boosting | ols | 136.0721 | 136.0721 | -0.0 | 0.0 | 84 | 70 |
| router_segment | ols | 136.6257 | 136.6257 | -0.0 | 0.0 | 84 | 70 |
| quantile_gbm | ols | 152.309 | 152.309 | -0.0 | 0.0 | 84 | 70 |
| lightgbm | ols | 133.9357 | 133.9357 | -0.0 | 0.0 | 84 | 70 |
| router_intermittent | ols | 133.9357 | 133.9357 | -0.0 | 0.0 | 84 | 70 |
| random_forest | ols | 134.0816 | 134.0816 | -0.0 | 0.0 | 84 | 70 |

## 14. Восстановление после шоков

Сколько шагов нужно модели, чтобы пошаговая ошибка вернулась и осталась в пределах 110% baseline после шока в окне прогноза (`recovered_step`; 0 = не выходила за допуск, -1 = не восстановилась к концу горизонта).

| model_name | baseline_rmse | peak_rmse | recovered_step | max_step_observed | still_recovering | shock_kind | shock_magnitude |
| --- | --- | --- | --- | --- | --- | --- | --- |
| croston_sba | 173.8778 | 477.1432 | 6 | 27 | False | level_shift | 0.3 |
| ets | 138.5734 | 313.9433 | 6 | 27 | False | level_shift | 0.3 |
| theta | 133.8418 | 317.7022 | 6 | 27 | False | level_shift | 0.3 |
| tsb | 177.7479 | 434.5655 | 6 | 27 | False | level_shift | 0.3 |
| naive_drift | 161.6737 | 371.6634 | 7 | 27 | False | level_shift | 0.3 |
| seasonal_naive | 140.256 | 299.8018 | 13 | 27 | False | level_shift | 0.3 |
| elastic_net | 105.496 | 294.9933 | 14 | 27 | False | level_shift | 0.3 |
| quantile_gbm | 89.755 | 255.7318 | 17 | 27 | False | level_shift | 0.3 |
| gradient_boosting | 82.3738 | 222.8487 | 17 | 27 | False | level_shift | 0.3 |
| random_forest | 92.7593 | 255.2791 | 17 | 27 | False | level_shift | 0.3 |
| lightgbm | 80.1434 | 196.7129 | 19 | 27 | False | level_shift | 0.3 |
| ensemble | 80.1434 | 196.7129 | 19 | 27 | False | level_shift | 0.3 |
| router_segment | 85.8731 | 200.7166 | 19 | 27 | False | level_shift | 0.3 |
| router_intermittent | 80.1434 | 196.7129 | 19 | 27 | False | level_shift | 0.3 |
| croston_sba | 173.8778 | 586.8651 | 6 | 27 | False | variance_shift | 1.0 |
| ets | 138.5734 | 429.6027 | 6 | 27 | False | variance_shift | 1.0 |
| theta | 133.8418 | 429.8673 | 6 | 27 | False | variance_shift | 1.0 |
| tsb | 177.7479 | 547.0597 | 6 | 27 | False | variance_shift | 1.0 |
| naive_drift | 161.6737 | 509.04 | 7 | 27 | False | variance_shift | 1.0 |
| random_forest | 92.7593 | 396.9292 | 11 | 27 | False | variance_shift | 1.0 |
| seasonal_naive | 140.256 | 423.6405 | 13 | 27 | False | variance_shift | 1.0 |
| ensemble | 80.1434 | 346.0829 | 16 | 27 | False | variance_shift | 1.0 |
| router_segment | 85.8731 | 361.7983 | 16 | 27 | False | variance_shift | 1.0 |
| router_intermittent | 80.1434 | 346.0829 | 16 | 27 | False | variance_shift | 1.0 |
| gradient_boosting | 82.3738 | 348.7343 | 16 | 27 | False | variance_shift | 1.0 |
| lightgbm | 80.1434 | 346.0829 | 16 | 27 | False | variance_shift | 1.0 |
| quantile_gbm | 89.755 | 376.2477 | 18 | 27 | False | variance_shift | 1.0 |
| elastic_net | 105.496 | 427.7777 | 18 | 27 | False | variance_shift | 1.0 |
| elastic_net | 105.496 | 774.1824 | -1 | 27 | True | supply_shock | 0.4 |
| croston_sba | 173.8778 | 839.3963 | 2 | 27 | False | supply_shock | 0.4 |
| ets | 138.5734 | 845.0623 | 2 | 27 | False | supply_shock | 0.4 |
| tsb | 177.7479 | 883.5753 | 2 | 27 | False | supply_shock | 0.4 |
| theta | 133.8418 | 839.9018 | 2 | 27 | False | supply_shock | 0.4 |
| naive_drift | 161.6737 | 1031.8892 | 3 | 27 | False | supply_shock | 0.4 |
| router_segment | 85.8731 | 781.2651 | 8 | 27 | False | supply_shock | 0.4 |
| gradient_boosting | 82.3738 | 771.3456 | 9 | 27 | False | supply_shock | 0.4 |
| seasonal_naive | 140.256 | 843.464 | 9 | 27 | False | supply_shock | 0.4 |
| random_forest | 92.7593 | 789.5768 | 9 | 27 | False | supply_shock | 0.4 |
| ensemble | 80.1434 | 779.4907 | 14 | 27 | False | supply_shock | 0.4 |
| lightgbm | 80.1434 | 779.4907 | 14 | 27 | False | supply_shock | 0.4 |
| router_intermittent | 80.1434 | 779.4907 | 14 | 27 | False | supply_shock | 0.4 |
| quantile_gbm | 89.755 | 770.2459 | 16 | 27 | False | supply_shock | 0.4 |
| elastic_net | 105.496 | 1457.2635 | -1 | 27 | True | promo_spike | 0.5 |
| croston_sba | 173.8778 | 1824.6484 | 7 | 27 | False | promo_spike | 0.5 |
| ets | 138.5734 | 1619.0918 | 7 | 27 | False | promo_spike | 0.5 |
| tsb | 177.7479 | 1780.6905 | 7 | 27 | False | promo_spike | 0.5 |
| theta | 133.8418 | 1611.9839 | 7 | 27 | False | promo_spike | 0.5 |
| naive_drift | 161.6737 | 1834.862 | 8 | 27 | False | promo_spike | 0.5 |
| seasonal_naive | 140.256 | 1662.9247 | 14 | 27 | False | promo_spike | 0.5 |
| random_forest | 92.7593 | 1440.9881 | 17 | 27 | False | promo_spike | 0.5 |
| quantile_gbm | 89.755 | 1460.1023 | 19 | 27 | False | promo_spike | 0.5 |
| lightgbm | 80.1434 | 1449.0803 | 19 | 27 | False | promo_spike | 0.5 |
| gradient_boosting | 82.3738 | 1457.3048 | 19 | 27 | False | promo_spike | 0.5 |
| ensemble | 80.1434 | 1449.0803 | 19 | 27 | False | promo_spike | 0.5 |
| router_segment | 85.8731 | 1447.6578 | 19 | 27 | False | promo_spike | 0.5 |
| router_intermittent | 80.1434 | 1449.0803 | 19 | 27 | False | promo_spike | 0.5 |

_`figures/recovery_curves.png`_

## 15. Бизнес-стоимость прогноза

Cost-aware loss с дефолтным соотношением 1:4 overstock/understock.

| model_name | mean_total_cost | mean_overstock_cost | mean_understock_cost | overstock_units | understock_units | overstock_unit_cost | understock_unit_cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ensemble | 223.9572 | 22.5752 | 201.3821 | 22.5752 | 50.3455 | 1.0 | 4.0 |
| lightgbm | 224.2054 | 22.594 | 201.6114 | 22.594 | 50.4028 | 1.0 | 4.0 |
| router_intermittent | 224.2054 | 22.594 | 201.6114 | 22.594 | 50.4028 | 1.0 | 4.0 |
| router_segment | 228.1658 | 23.359 | 204.8068 | 23.359 | 51.2017 | 1.0 | 4.0 |
| random_forest | 228.428 | 24.5253 | 203.9027 | 24.5253 | 50.9757 | 1.0 | 4.0 |
| theta | 231.4526 | 24.8109 | 206.6417 | 24.8109 | 51.6604 | 1.0 | 4.0 |
| ets | 236.1003 | 27.9091 | 208.1912 | 27.9091 | 52.0478 | 1.0 | 4.0 |
| gradient_boosting | 256.5097 | 16.5162 | 239.9935 | 16.5162 | 59.9984 | 1.0 | 4.0 |
| quantile_gbm | 270.4855 | 17.9605 | 252.525 | 17.9605 | 63.1312 | 1.0 | 4.0 |
| seasonal_naive | 295.2009 | 31.9652 | 263.2357 | 31.9652 | 65.8089 | 1.0 | 4.0 |
| tsb | 299.156 | 45.5586 | 253.5974 | 45.5586 | 63.3994 | 1.0 | 4.0 |
| naive_drift | 329.4883 | 206.963 | 122.5253 | 206.963 | 30.6313 | 1.0 | 4.0 |
| croston_sba | 344.2358 | 31.4779 | 312.7578 | 31.4779 | 78.1895 | 1.0 | 4.0 |
| elastic_net | 432.0089 | 10.4874 | 421.5215 | 10.4874 | 105.3804 | 1.0 | 4.0 |

**Permutation importance (топ-15) с bootstrap CI.**

| feature | importance_mean | importance_std | ci_lower | ci_upper | n_repeats |
| --- | --- | --- | --- | --- | --- |
| rolling_mean_7 | 206.2486 | 4.2779 | 203.2842 | 209.213 | 8 |
| lag_28 | 159.9333 | 2.9506 | 157.8887 | 161.978 | 8 |
| lag_1 | 97.3122 | 2.0717 | 95.8765 | 98.7478 | 8 |
| day_of_week | 31.5204 | 2.0581 | 30.0942 | 32.9466 | 8 |
| lag_7 | 28.7024 | 0.8377 | 28.1219 | 29.2829 | 8 |
| lag_14 | 27.6951 | 0.3708 | 27.4382 | 27.952 | 8 |
| rolling_mean_14 | 17.9643 | 0.7756 | 17.4268 | 18.5018 | 8 |
| snap_WI | 14.4297 | 2.6485 | 12.5944 | 16.265 | 8 |
| snap_TX | 9.0184 | 0.9148 | 8.3845 | 9.6523 | 8 |
| store_id | 8.792 | 0.5028 | 8.4436 | 9.1405 | 8 |
| rolling_median_7 | 7.867 | 0.2189 | 7.7154 | 8.0187 | 8 |
| event_name_1 | 7.4231 | 2.2872 | 5.8382 | 9.0081 | 8 |
| fourier_cos_365_2 | 6.1241 | 0.9541 | 5.4629 | 6.7853 | 8 |
| fourier_cos_365_1 | 4.1802 | 0.5339 | 3.8102 | 4.5502 | 8 |
| state_id | 4.1085 | 0.4047 | 3.8281 | 4.389 | 8 |

## 16. Ограничения работы

- Базовый горизонт — 28 дней. Кросс-горизонт раскрыт в отдельной секции, если включён.
- Сегментация по CV зависит от выбора квантиля; sensitivity-сводка приводится отдельно.
- Синтетические шоки воспроизводят форму регимных сломов, не их экономическую природу.
- Statistical baselines работают с фиксированными порядками; auto-ARIMA даст лучшее число ценой ×10 wall-time.

## 17. Воспроизводимость

- Снимок конфига: `outputs/run_config.json`
- Сид: `42`
- Lock-файл: `requirements-lock.txt`
- Лог: `outputs/logs/pipeline.log`
- Провенанс: `outputs/provenance.json` (git SHA, Python, OS).

_Перегенерация: `make run-thesis` (или `python scripts/run_pipeline.py --config <path>`)._
