# facts.md — РЕАЛЬНЫЕ результаты прогона thesis_full (источник чисел для главы 4)

Прогон: `outputs/thesis_full/runs/20260530-164151_97cace2/`. Данные: M5 dept_store, 70 рядов, 133910 строк, 2011-01-29 — 2016-04-24, горизонт 28, 4 фолда.

## Сравнение моделей (model_comparison), сортировка по RMSE
| model_name | mean_rmse | mean_mae | mean_mape | mean_smape | mean_mase | cv_rmse |
| --- | --- | --- | --- | --- | --- | --- |
| ensemble | 131.884 | 72.921 | 18.437 | 16.182 | 0.896 | 0.192 |
| lightgbm | 132.104 | 72.997 | 18.46 | 16.194 | 0.896 | 0.193 |
| router_intermittent | 132.104 | 72.997 | 18.46 | 16.194 | 0.896 | 0.193 |
| random_forest | 133.021 | 75.501 | 17.594 | 16.059 | 0.916 | 0.146 |
| gradient_boosting | 134.608 | 76.515 | 17.896 | 17.376 | 0.956 | 0.171 |
| router_segment | 135.329 | 74.561 | 17.244 | 15.774 | 0.894 | 0.16 |
| theta | 141.037 | 76.471 | 17.615 | 16.259 | 0.893 | 0.057 |
| ets | 144.941 | 79.957 | 18.323 | 16.834 | 0.928 | 0.012 |
| quantile_gbm | 149.449 | 81.092 | 17.213 | 16.805 | 0.943 | 0.227 |
| seasonal_naive | 174.81 | 97.774 | 21.877 | 20.808 | 1.129 | 0.097 |
| tsb | 189.925 | 108.958 | 22.126 | 20.371 | 1.229 | 0.036 |
| elastic_net | 194.346 | 115.868 | 31.52 | 42.747 | 1.572 | 0.14 |
| croston_sba | 200.614 | 109.667 | 21.001 | 20.356 | 1.219 | 0.065 |
| naive_drift | 404.19 | 237.594 | 49.829 | 39.427 | 2.74 | 0.137 |

## WRMSSE (M5-метрика, 1-step scaling)
| model_name | wrmsse |
| --- | --- |
| router_segment | 0.875 |
| ensemble | 0.879 |
| router_intermittent | 0.88 |
| lightgbm | 0.88 |
| random_forest | 0.894 |
| theta | 0.899 |
| ets | 0.922 |
| quantile_gbm | 0.931 |
| gradient_boosting | 0.944 |
| tsb | 1.124 |
| seasonal_naive | 1.124 |
| croston_sba | 1.16 |
| elastic_net | 1.474 |
| naive_drift | 2.332 |

## M5 опубликованные бенчмарки
| model_name | wrmsse | source |
| --- | --- | --- |
| Naive | 1.752 | M5 paper Table 4 |
| Seasonal Naive (sNaive) | 1.151 | M5 paper Table 4 |
| ETS (statsmodels) | 1.024 | M5 paper Table 4 |
| ARIMA (auto) | 1.074 | M5 paper Table 4 |
| Exp. smoothing top-down | 0.806 | M5 paper Table 4 |
| LGBM (top-1 single) | 0.606 | M5 winner write-up |
| Top-1 ensemble | 0.52 | M5 paper Table 5 |
| Top-50 average | 0.56 | M5 paper Section 5.1 |
| Top-100 average | 0.58 | M5 paper Section 5.1 |

## Сводный индекс устойчивости (выше=лучше)
| model_name | mean_rmse | cv_rmse | rank_std | accuracy_score | robustness_score | stability_index |
| --- | --- | --- | --- | --- | --- | --- |
| theta | 141.037 | 0.057 | 2.381 | 0.966 | 0.532 | 0.749 |
| ets | 144.941 | 0.012 | 2.977 | 0.952 | 0.546 | 0.749 |
| tsb | 189.925 | 0.036 | 1.989 | 0.787 | 0.641 | 0.714 |
| router_segment | 135.329 | 0.16 | 1.869 | 0.987 | 0.37 | 0.679 |
| elastic_net | 194.346 | 0.14 | 0.77 | 0.771 | 0.585 | 0.678 |
| croston_sba | 200.614 | 0.065 | 1.961 | 0.748 | 0.578 | 0.663 |
| seasonal_naive | 174.81 | 0.097 | 2.199 | 0.842 | 0.466 | 0.654 |
| gradient_boosting | 134.608 | 0.171 | 2.409 | 0.99 | 0.263 | 0.627 |
| random_forest | 133.021 | 0.146 | 2.951 | 0.996 | 0.238 | 0.617 |
| quantile_gbm | 149.449 | 0.227 | 1.859 | 0.935 | 0.216 | 0.576 |
| ensemble | 131.884 | 0.192 | 2.814 | 1.0 | 0.151 | 0.576 |
| lightgbm | 132.104 | 0.193 | 3.131 | 0.999 | 0.102 | 0.55 |
| router_intermittent | 132.104 | 0.193 | 3.278 | 0.999 | 0.079 | 0.539 |
| naive_drift | 404.19 | 0.137 | 0.0 | 0.0 | 0.709 | 0.354 |

## Критерий «практической устойчивости» (4 условия §1)
| model_name | rank_position | c_top_rank | c_cv_below_median | c_worst_fold | c_volatile_robust | conditions_met | practically_stable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| theta | 1 | True | True | True | True | 4 | True |
| ets | 6 | False | True | True | True | 3 | False |
| tsb | 10 | False | True | True | True | 3 | False |
| croston_sba | 12 | False | True | True | True | 3 | False |
| seasonal_naive | 11 | False | True | True | True | 3 | False |
| naive_drift | 14 | False | True | True | True | 3 | False |
| elastic_net | 13 | False | True | True | False | 2 | False |
| random_forest | 7 | False | False | True | False | 1 | False |
| router_segment | 2 | True | False | False | False | 1 | False |
| gradient_boosting | 9 | False | False | True | False | 1 | False |
| ensemble | 3 | True | False | False | False | 1 | False |
| quantile_gbm | 8 | False | False | False | True | 1 | False |
| lightgbm | 4 | False | False | False | False | 0 | False |
| router_intermittent | 5 | False | False | False | False | 0 | False |

## Сводка устойчивости (stability_summary)
| model_name | mean_rmse | cv_rmse | worst_fold_degradation | rank_std | rank_min | rank_max |
| --- | --- | --- | --- | --- | --- | --- |
| croston_sba | 200.614 | 0.065 | 0.066 | 1.961 | 6 | 13 |
| elastic_net | 194.346 | 0.14 | 0.146 | 0.77 | 11 | 13 |
| ensemble | 131.884 | 0.192 | 0.2 | 2.814 | 1 | 9 |
| ets | 144.941 | 0.012 | 0.017 | 2.977 | 1 | 9 |
| gradient_boosting | 134.608 | 0.171 | 0.144 | 2.409 | 1 | 8 |
| lightgbm | 132.104 | 0.193 | 0.198 | 3.131 | 1 | 11 |
| naive_drift | 404.19 | 0.137 | 0.107 | 0.0 | 14 | 14 |
| quantile_gbm | 149.449 | 0.227 | 0.312 | 1.859 | 4 | 10 |
| random_forest | 133.021 | 0.146 | 0.136 | 2.951 | 1 | 12 |
| router_intermittent | 132.104 | 0.193 | 0.198 | 3.278 | 2 | 12 |
| router_segment | 135.329 | 0.16 | 0.17 | 1.869 | 4 | 10 |
| seasonal_naive | 174.81 | 0.097 | 0.107 | 2.199 | 4 | 10 |
| theta | 141.037 | 0.057 | 0.057 | 2.381 | 1 | 7 |
| tsb | 189.925 | 0.036 | 0.044 | 1.989 | 5 | 12 |

## Восстановление после шока (recovery_half_life)
| model_name | baseline_rmse | peak_rmse | recovered_step | max_step_observed | still_recovering | shock_kind | shock_magnitude |
| --- | --- | --- | --- | --- | --- | --- | --- |
| croston_sba | 173.878 | 477.143 | 6 | 27 | False | level_shift | 0.3 |
| ets | 138.573 | 313.943 | 6 | 27 | False | level_shift | 0.3 |
| theta | 133.842 | 317.702 | 6 | 27 | False | level_shift | 0.3 |
| tsb | 177.748 | 434.566 | 6 | 27 | False | level_shift | 0.3 |
| naive_drift | 161.674 | 371.663 | 7 | 27 | False | level_shift | 0.3 |
| seasonal_naive | 140.256 | 299.802 | 13 | 27 | False | level_shift | 0.3 |
| elastic_net | 105.496 | 294.993 | 14 | 27 | False | level_shift | 0.3 |
| quantile_gbm | 89.755 | 255.732 | 17 | 27 | False | level_shift | 0.3 |
| gradient_boosting | 82.374 | 222.849 | 17 | 27 | False | level_shift | 0.3 |
| random_forest | 92.759 | 255.279 | 17 | 27 | False | level_shift | 0.3 |
| lightgbm | 80.143 | 196.713 | 19 | 27 | False | level_shift | 0.3 |
| ensemble | 80.143 | 196.713 | 19 | 27 | False | level_shift | 0.3 |
| router_segment | 85.873 | 200.717 | 19 | 27 | False | level_shift | 0.3 |
| router_intermittent | 80.143 | 196.713 | 19 | 27 | False | level_shift | 0.3 |
| croston_sba | 173.878 | 586.865 | 6 | 27 | False | variance_shift | 1.0 |
| ets | 138.573 | 429.603 | 6 | 27 | False | variance_shift | 1.0 |
| theta | 133.842 | 429.867 | 6 | 27 | False | variance_shift | 1.0 |
| tsb | 177.748 | 547.06 | 6 | 27 | False | variance_shift | 1.0 |
| naive_drift | 161.674 | 509.04 | 7 | 27 | False | variance_shift | 1.0 |
| random_forest | 92.759 | 396.929 | 11 | 27 | False | variance_shift | 1.0 |
| seasonal_naive | 140.256 | 423.64 | 13 | 27 | False | variance_shift | 1.0 |
| ensemble | 80.143 | 346.083 | 16 | 27 | False | variance_shift | 1.0 |
| router_segment | 85.873 | 361.798 | 16 | 27 | False | variance_shift | 1.0 |
| router_intermittent | 80.143 | 346.083 | 16 | 27 | False | variance_shift | 1.0 |
| gradient_boosting | 82.374 | 348.734 | 16 | 27 | False | variance_shift | 1.0 |
| lightgbm | 80.143 | 346.083 | 16 | 27 | False | variance_shift | 1.0 |
| quantile_gbm | 89.755 | 376.248 | 18 | 27 | False | variance_shift | 1.0 |
| elastic_net | 105.496 | 427.778 | 18 | 27 | False | variance_shift | 1.0 |
| elastic_net | 105.496 | 774.182 | -1 | 27 | True | supply_shock | 0.4 |
| croston_sba | 173.878 | 839.396 | 2 | 27 | False | supply_shock | 0.4 |

## Friedman/Nemenyi
Friedman p = 2.368328864351001e-100; CD = 2.3713658538423488

Средние ранги:
| model_name | mean_rank |
| --- | --- |
| theta | 4.557 |
| router_segment | 4.65 |
| ensemble | 4.686 |
| lightgbm | 4.893 |
| router_intermittent | 4.893 |
| ets | 5.314 |
| random_forest | 5.579 |
| quantile_gbm | 6.943 |
| gradient_boosting | 7.4 |
| tsb | 9.686 |
| seasonal_naive | 10.443 |
| croston_sba | 10.543 |
| elastic_net | 11.671 |
| naive_drift | 13.743 |

## Diebold-Mariano: 63 из 91 пар значимы (alpha=0.05). Примеры:
| model_a | model_b | loss | n_obs | dm_stat | p_value | winner |
| --- | --- | --- | --- | --- | --- | --- |
| croston_sba | elastic_net | se | 112 | 0.707 | 0.481 | tie |
| croston_sba | ensemble | se | 112 | 6.944 | 0.0 | ensemble |
| croston_sba | ets | se | 112 | 5.979 | 0.0 | ets |
| croston_sba | gradient_boosting | se | 112 | 7.225 | 0.0 | gradient_boosting |
| croston_sba | lightgbm | se | 112 | 6.912 | 0.0 | lightgbm |
| croston_sba | naive_drift | se | 112 | -10.287 | 0.0 | croston_sba |
| croston_sba | quantile_gbm | se | 112 | 5.45 | 0.0 | quantile_gbm |
| croston_sba | random_forest | se | 112 | 7.775 | 0.0 | random_forest |

## Wilcoxon: 62 из 91 пар значимы (alpha=0.05).

## Bootstrap 95% CI по RMSE
| model_name | metric | point_estimate | ci_lower | ci_upper | bootstrap_std | n_series |
| --- | --- | --- | --- | --- | --- | --- |
| ensemble | rmse | 95.404 | 75.015 | 118.002 | 11.014 | 70 |
| lightgbm | rmse | 95.521 | 73.986 | 118.841 | 11.128 | 70 |
| router_intermittent | rmse | 95.521 | 75.736 | 118.111 | 10.954 | 70 |
| router_segment | rmse | 97.64 | 77.546 | 122.787 | 11.635 | 70 |
| random_forest | rmse | 98.813 | 78.452 | 121.901 | 11.214 | 70 |
| theta | rmse | 99.678 | 77.134 | 125.5 | 12.14 | 70 |
| gradient_boosting | rmse | 100.693 | 80.079 | 122.923 | 10.767 | 70 |
| ets | rmse | 102.724 | 78.139 | 128.764 | 12.565 | 70 |
| quantile_gbm | rmse | 107.531 | 83.591 | 134.557 | 13.069 | 70 |
| seasonal_naive | rmse | 125.812 | 98.89 | 156.217 | 14.655 | 70 |
| tsb | rmse | 135.001 | 103.422 | 167.694 | 16.391 | 70 |
| croston_sba | rmse | 141.219 | 110.022 | 175.754 | 16.983 | 70 |
| elastic_net | rmse | 143.632 | 114.557 | 174.969 | 15.754 | 70 |
| naive_drift | rmse | 280.746 | 218.042 | 352.569 | 35.571 | 70 |

## Split-conformal: цель=0.9, покрытие=0.867, gap=-0.033, ширина=270.9, n_calib=10220, модель=lightgbm

## CRPS = 49.50920445015512

## Квантильный интервал: покрытие=0.745, ширина=229.5, n=1960

Pinball loss:
| quantile | pinball_loss | empirical_coverage |
| --- | --- | --- |
| 0.1 | 17.598 | 0.084 |
| 0.5 | 33.027 | 0.454 |
| 0.9 | 16.62 | 0.829 |

## Остатки: Ljung-Box отвергает независимость у 14/14; Breusch-Pagan — гетероскедастичность у 14/14.

## MinT реконсиляция
| model_name | weighting | rmse_unreconciled | rmse_reconciled | delta_rmse | improvement_pct | n_levels | n_bottom |
| --- | --- | --- | --- | --- | --- | --- | --- |
| seasonal_naive | ols | 175.43 | 175.43 | -0.0 | 0.0 | 84 | 70 |
| theta | ols | 141.208 | 141.208 | -0.0 | 0.0 | 84 | 70 |
| ets | ols | 144.949 | 144.949 | -0.0 | 0.0 | 84 | 70 |
| naive_drift | ols | 407.029 | 407.029 | -0.0 | 0.0 | 84 | 70 |
| tsb | ols | 190.017 | 190.017 | -0.0 | 0.0 | 84 | 70 |
| croston_sba | ols | 200.929 | 200.929 | -0.0 | 0.0 | 84 | 70 |
| ensemble | ols | 133.704 | 133.704 | -0.0 | 0.0 | 84 | 70 |
| elastic_net | ols | 195.766 | 195.766 | -0.0 | 0.0 | 84 | 70 |
| gradient_boosting | ols | 136.072 | 136.072 | -0.0 | 0.0 | 84 | 70 |
| router_segment | ols | 136.626 | 136.626 | -0.0 | 0.0 | 84 | 70 |
| quantile_gbm | ols | 152.309 | 152.309 | -0.0 | 0.0 | 84 | 70 |
| lightgbm | ols | 133.936 | 133.936 | -0.0 | 0.0 | 84 | 70 |
| router_intermittent | ols | 133.936 | 133.936 | -0.0 | 0.0 | 84 | 70 |
| random_forest | ols | 134.082 | 134.082 | -0.0 | 0.0 | 84 | 70 |

## Спирмен CV ряда — RMSE
| model_name | n_series | spearman_rho | spearman_p | median_cv | median_rmse |
| --- | --- | --- | --- | --- | --- |
| croston_sba | 70 | -0.282 | 0.018 | 0.315 | 90.073 |
| elastic_net | 70 | -0.292 | 0.014 | 0.315 | 92.93 |
| ensemble | 70 | -0.274 | 0.022 | 0.315 | 68.505 |
| ets | 70 | -0.29 | 0.015 | 0.315 | 70.405 |
| gradient_boosting | 70 | -0.267 | 0.026 | 0.315 | 73.519 |
| lightgbm | 70 | -0.275 | 0.021 | 0.315 | 68.463 |
| naive_drift | 70 | -0.266 | 0.026 | 0.315 | 159.308 |
| quantile_gbm | 70 | -0.248 | 0.039 | 0.315 | 71.756 |
| random_forest | 70 | -0.257 | 0.032 | 0.315 | 68.507 |
| router_intermittent | 70 | -0.275 | 0.021 | 0.315 | 68.463 |
| router_segment | 70 | -0.251 | 0.036 | 0.315 | 69.224 |
| seasonal_naive | 70 | -0.267 | 0.026 | 0.315 | 93.091 |
| theta | 70 | -0.294 | 0.013 | 0.315 | 69.046 |
| tsb | 70 | -0.281 | 0.019 | 0.315 | 88.172 |

## Sweep по volatility_quantile
| quantile | model_name | segment | rmse | mae | n_obs |
| --- | --- | --- | --- | --- | --- |
| 0.5 | croston_sba | calm | 219.268 | 123.476 | 3920 |
| 0.5 | croston_sba | volatile | 180.739 | 95.859 | 3920 |
| 0.5 | elastic_net | calm | 223.084 | 136.318 | 3920 |
| 0.5 | elastic_net | volatile | 163.959 | 95.418 | 3920 |
| 0.5 | ensemble | calm | 153.264 | 84.494 | 3920 |
| 0.5 | ensemble | volatile | 110.741 | 61.348 | 3920 |
| 0.5 | ets | calm | 143.671 | 87.276 | 3920 |
| 0.5 | ets | volatile | 146.215 | 72.637 | 3920 |
| 0.5 | gradient_boosting | calm | 152.094 | 87.227 | 3920 |
| 0.5 | gradient_boosting | volatile | 117.892 | 65.802 | 3920 |
| 0.5 | lightgbm | calm | 153.672 | 84.648 | 3920 |
| 0.5 | lightgbm | volatile | 110.736 | 61.346 | 3920 |
| 0.5 | naive_drift | calm | 472.62 | 282.076 | 3920 |
| 0.5 | naive_drift | volatile | 328.598 | 193.113 | 3920 |
| 0.5 | quantile_gbm | calm | 169.197 | 91.258 | 3920 |
| 0.5 | quantile_gbm | volatile | 133.298 | 70.925 | 3920 |
| 0.5 | random_forest | calm | 146.72 | 84.303 | 3920 |
| 0.5 | random_forest | volatile | 120.121 | 66.699 | 3920 |
| 0.5 | router_intermittent | calm | 153.672 | 84.648 | 3920 |
| 0.5 | router_intermittent | volatile | 110.736 | 61.346 | 3920 |

## Кросс-горизонт (horizon_ranks)
| model_name | rmse | rank | horizon |
| --- | --- | --- | --- |
| lightgbm | 90.275 | 1 | 7 |
| router_intermittent | 90.275 | 2 | 7 |
| ensemble | 90.5 | 3 | 7 |
| gradient_boosting | 96.111 | 4 | 7 |
| router_segment | 97.788 | 5 | 7 |
| quantile_gbm | 102.462 | 6 | 7 |
| random_forest | 102.496 | 7 | 7 |
| theta | 109.053 | 8 | 7 |
| ets | 113.32 | 9 | 7 |
| elastic_net | 128.115 | 10 | 7 |
| seasonal_naive | 148.038 | 11 | 7 |
| croston_sba | 183.555 | 12 | 7 |
| tsb | 185.037 | 13 | 7 |
| naive_drift | 347.222 | 14 | 7 |
| gradient_boosting | 113.34 | 1 | 14 |
| ensemble | 113.928 | 2 | 14 |
| lightgbm | 114.024 | 3 | 14 |
| router_intermittent | 114.024 | 4 | 14 |
| random_forest | 116.296 | 5 | 14 |
| quantile_gbm | 117.785 | 6 | 14 |
| router_segment | 119.656 | 7 | 14 |
| theta | 143.469 | 8 | 14 |
| ets | 148.219 | 9 | 14 |
| elastic_net | 154.303 | 10 | 14 |
| seasonal_naive | 158.71 | 11 | 14 |
| croston_sba | 186.482 | 12 | 14 |
| tsb | 186.528 | 13 | 14 |
| naive_drift | 354.674 | 14 | 14 |
| ensemble | 131.884 | 1 | 28 |
| lightgbm | 132.104 | 2 | 28 |
| router_intermittent | 132.104 | 3 | 28 |
| random_forest | 133.021 | 4 | 28 |
| gradient_boosting | 134.608 | 5 | 28 |
| router_segment | 135.329 | 6 | 28 |
| theta | 141.037 | 7 | 28 |
| ets | 144.941 | 8 | 28 |
| quantile_gbm | 149.449 | 9 | 28 |
| seasonal_naive | 174.81 | 10 | 28 |
| tsb | 189.925 | 11 | 28 |
| elastic_net | 194.346 | 12 | 28 |

## Power analysis: CD=2.371, рекомендуемое N рядов ≈ 394

## Структурные сломы: CUSUM выявил слом у 50/50 рядов.

## Дрейф (PSI/KS), топ-10
| feature | psi | ks_stat | ks_p | severity |
| --- | --- | --- | --- | --- |
| sell_price | 1.425 | 0.105 | 0.0 | significant |
| snap_CA | 0.0 | 0.028 | 0.094 | low |
| snap_TX | 0.0 | 0.028 | 0.094 | low |
| snap_WI | 0.0 | 0.028 | 0.094 | low |

## Сегментная устойчивость (calm/volatile)
| model_name | segment | mean_rmse | mean_rmse_delta | worst_rmse_delta | mean_mae_delta |
| --- | --- | --- | --- | --- | --- |
| theta | calm | 126.023 | 2.058 | 13.691 | 1.138 |
| ets | calm | 130.466 | 1.023 | 8.16 | 0.45 |
| random_forest | calm | 145.141 | 12.928 | 147.163 | 6.93 |
| gradient_boosting | calm | 145.954 | 9.52 | 91.771 | 5.013 |
| ensemble | calm | 157.047 | 20.986 | 144.614 | 13.542 |
| seasonal_naive | calm | 157.246 | 0.455 | 6.844 | 0.62 |
| lightgbm | calm | 159.816 | 23.429 | 184.69 | 13.953 |
| router_intermittent | calm | 159.816 | 23.429 | 184.69 | 13.953 |
| router_segment | calm | 160.422 | 24.43 | 169.16 | 13.925 |
| quantile_gbm | calm | 162.893 | 11.487 | 55.852 | 6.268 |
| tsb | calm | 186.027 | -0.001 | 0.0 | -0.0 |
| croston_sba | calm | 196.595 | -0.001 | 0.0 | -0.0 |
| elastic_net | calm | 217.757 | 19.794 | 140.45 | 17.681 |
| naive_drift | calm | 424.506 | 0.64 | 11.295 | 1.361 |
| gradient_boosting | volatile | 142.144 | 6.92 | 68.233 | 4.952 |
| random_forest | volatile | 146.107 | 7.762 | 88.038 | 4.408 |
| ensemble | volatile | 146.692 | 18.658 | 122.408 | 10.522 |
| lightgbm | volatile | 147.076 | 19.042 | 153.992 | 10.857 |
| router_intermittent | volatile | 147.076 | 19.042 | 153.992 | 10.857 |
| router_segment | volatile | 151.851 | 13.756 | 136.728 | 7.08 |
| quantile_gbm | volatile | 161.624 | 7.229 | 41.945 | 4.161 |
| theta | volatile | 175.641 | 0.689 | 13.111 | 0.676 |
| ets | volatile | 176.256 | 0.364 | 8.318 | 0.255 |
| tsb | volatile | 199.013 | -0.0 | 0.0 | -0.0 |
| elastic_net | volatile | 206.772 | 16.23 | 110.026 | 11.765 |
| croston_sba | volatile | 210.693 | -0.001 | 0.0 | -0.0 |
| seasonal_naive | volatile | 212.948 | 0.285 | 4.281 | 0.852 |
| naive_drift | volatile | 368.428 | 3.694 | 51.149 | 4.08 |
