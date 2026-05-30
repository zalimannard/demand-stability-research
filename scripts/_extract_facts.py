"""Extract real thesis_full results into latex/diplom/facts.md (no tabulate dep)."""
import pandas as pd, json, glob, os

d = sorted(glob.glob('outputs/thesis_full/runs/*/'))[-1]
T = d + 'tables/'

def csv(n):
    p = T + n
    return pd.read_csv(p) if os.path.exists(p) else None

def js(n):
    p = T + n
    return json.load(open(p)) if os.path.exists(p) else None

def md(df, cols=None, n=30, fmt=3):
    if cols is None:
        cols = list(df.columns)
    df = df[cols].head(n).copy()
    for c in cols:
        if df[c].dtype.kind == 'f':
            df[c] = df[c].round(fmt)
    head = '| ' + ' | '.join(map(str, cols)) + ' |'
    sep = '| ' + ' | '.join('---' for _ in cols) + ' |'
    rows = ['| ' + ' | '.join(str(v) for v in r) + ' |' for r in df.itertuples(index=False)]
    return '\n'.join([head, sep] + rows)

out = []
W = out.append
W("# facts.md — РЕАЛЬНЫЕ результаты прогона thesis_full (источник чисел для главы 4)\n")
W(f"Прогон: `{d}`. Данные: M5 dept_store, 70 рядов, 133910 строк, "
  "2011-01-29 — 2016-04-24, горизонт 28, 4 фолда.\n")

mc = csv('model_comparison.csv')
if mc is not None:
    cols = [c for c in ['model_name','mean_rmse','mean_mae','mean_mape','mean_smape','mean_mase','cv_rmse'] if c in mc.columns]
    W("## Сравнение моделей (model_comparison), сортировка по RMSE\n" + md(mc.sort_values('mean_rmse'), cols) + "\n")
wr = csv('wrmsse.csv')
if wr is not None:
    W("## WRMSSE (M5-метрика, 1-step scaling)\n" + md(wr.sort_values('wrmsse')) + "\n")
mb = csv('m5_benchmarks.csv')
if mb is not None:
    W("## M5 опубликованные бенчмарки\n" + md(mb, n=12) + "\n")
si = csv('stability_index.csv')
if si is not None:
    cols = [c for c in ['model_name','mean_rmse','cv_rmse','rank_std','accuracy_score','robustness_score','stability_index'] if c in si.columns]
    W("## Сводный индекс устойчивости (выше=лучше)\n" + md(si, cols) + "\n")
ps = csv('practical_stability.csv')
if ps is not None:
    cols = [c for c in ['model_name','rank_position','c_top_rank','c_cv_below_median','c_worst_fold','c_volatile_robust','conditions_met','practically_stable'] if c in ps.columns]
    W("## Критерий «практической устойчивости» (4 условия §1)\n" + md(ps, cols) + "\n")
ss = csv('stability_summary.csv')
if ss is not None:
    cols = [c for c in ['model_name','mean_rmse','cv_rmse','worst_fold_degradation','rank_std','rank_min','rank_max'] if c in ss.columns]
    W("## Сводка устойчивости (stability_summary)\n" + md(ss, cols) + "\n")
rec = csv('recovery_half_life.csv')
if rec is not None:
    cols = [c for c in ['model_name','baseline_rmse','peak_rmse','recovered_step','max_step_observed','still_recovering','shock_kind','shock_magnitude'] if c in rec.columns]
    W("## Восстановление после шока (recovery_half_life)\n" + md(rec, cols) + "\n")
fr = js('friedman_summary.json'); frk = csv('friedman_ranks.csv')
if fr:
    W(f"## Friedman/Nemenyi\nFriedman p = {fr.get('friedman_p')}; CD = {fr.get('critical_distance')}\n")
if frk is not None:
    W("Средние ранги:\n" + md(frk) + "\n")
dm = csv('diebold_mariano.csv')
if dm is not None:
    sig = int((dm['p_value'] < 0.05).sum()) if 'p_value' in dm.columns else '?'
    W(f"## Diebold-Mariano: {sig} из {len(dm)} пар значимы (alpha=0.05). Примеры:\n" + md(dm, n=8) + "\n")
wx = csv('wilcoxon.csv')
if wx is not None:
    sig = int((wx['p_value'] < 0.05).sum()) if 'p_value' in wx.columns else '?'
    W(f"## Wilcoxon: {sig} из {len(wx)} пар значимы (alpha=0.05).\n")
br = csv('bootstrap_rmse.csv')
if br is not None:
    W("## Bootstrap 95% CI по RMSE\n" + md(br) + "\n")
cf = js('conformal_intervals.json')
if cf:
    W(f"## Split-conformal: цель={cf.get('target_coverage')}, покрытие={round(cf.get('empirical_coverage',0),3)}, "
      f"gap={round(cf.get('coverage_gap',0),3)}, ширина={round(cf.get('mean_width',0),1)}, "
      f"n_calib={cf.get('n_calibration')}, модель={cf.get('point_model')}\n")
cr = js('crps.json'); qi = js('quantile_interval.json'); qp = csv('quantile_pinball.csv')
if cr: W(f"## CRPS = {cr.get('crps')}\n")
if qi: W(f"## Квантильный интервал: покрытие={round(qi.get('empirical_coverage',0),3)}, "
         f"ширина={round(qi.get('mean_width',0),1)}, n={qi.get('n_observations')}\n")
if qp is not None: W("Pinball loss:\n" + md(qp) + "\n")
rs = csv('residual_stats.csv')
if rs is not None:
    na = int((rs['ljung_box_pvalue'] < 0.05).sum()) if 'ljung_box_pvalue' in rs.columns else '?'
    nh = int((rs['het_pvalue'] < 0.05).sum()) if 'het_pvalue' in rs.columns else '?'
    W(f"## Остатки: Ljung-Box отвергает независимость у {na}/{len(rs)}; Breusch-Pagan — гетероскедастичность у {nh}/{len(rs)}.\n")
mt = csv('mint_reconciliation.csv')
if mt is not None: W("## MinT реконсиляция\n" + md(mt) + "\n")
vc = csv('volatility_error_corr.csv')
if vc is not None: W("## Спирмен CV ряда — RMSE\n" + md(vc) + "\n")
vq = csv('volatility_quantile_sweep.csv')
if vq is not None: W("## Sweep по volatility_quantile\n" + md(vq, n=20) + "\n")
hr = csv('horizon_ranks.csv')
if hr is not None: W("## Кросс-горизонт (horizon_ranks)\n" + md(hr, n=40) + "\n")
else: W("## Кросс-горизонт: horizon_ranks ещё не готов (multi-horizon фаза) — заполнить при наличии.\n")
pa = js('power_analysis.json')
if pa: W(f"## Power analysis: CD={round(pa.get('critical_distance',0),3)}, рекомендуемое N рядов ≈ {round(pa.get('recommended_n_series',0))}\n")
sb = csv('structural_breaks.csv')
if sb is not None and 'cusum_crossing_5pct' in sb.columns:
    W(f"## Структурные сломы: CUSUM выявил слом у {int(sb['cusum_crossing_5pct'].sum())}/{len(sb)} рядов.\n")
dr = csv('drift_report.csv')
if dr is not None: W("## Дрейф (PSI/KS), топ-10\n" + md(dr, n=10) + "\n")
seg = csv('segment_stability.csv')
if seg is not None: W("## Сегментная устойчивость (calm/volatile)\n" + md(seg, n=30) + "\n")

open('latex/diplom/facts.md', 'w').write("\n".join(out))
print("facts.md written:", len("\n".join(out)), "chars; figures dir:", d + 'figures/')
print("figures:", ', '.join(sorted(os.path.basename(f) for f in glob.glob(d + 'figures/*.png'))))
