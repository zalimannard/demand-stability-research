from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.regimes import regime_error_breakdown
from src.evaluation.stability_index import composite_stability_index, evaluate_practical_stability


def _stability_summary() -> pd.DataFrame:
    return pd.DataFrame({
        "model_name": ["a", "b", "c"],
        "mean_rmse": [10.0, 12.0, 20.0],
        "std_rmse": [1.0, 2.0, 6.0],
        "cv_rmse": [0.10, 0.17, 0.30],
        "worst_fold_degradation": [0.05, 0.12, 0.40],
        "rank_std": [0.5, 1.0, 2.5],
    })


def _segment_stability() -> pd.DataFrame:
    return pd.DataFrame({
        "model_name": ["a", "b", "c"],
        "segment": ["volatile", "volatile", "volatile"],
        "mean_rmse": [11.0, 13.0, 22.0],
        "mean_rmse_delta": [0.2, 0.4, 3.0],
    })


def _nemenyi() -> dict:
    return {"mean_ranks": pd.DataFrame({"model_name": ["a", "b", "c"], "mean_rank": [1.2, 2.0, 2.8]})}


def test_composite_index_ranks_accurate_and_stable_first() -> None:
    out = composite_stability_index(_stability_summary())
    assert {"model_name", "stability_index", "accuracy_score", "robustness_score"}.issubset(out.columns)
    # 'a' is both most accurate and most stable → highest index, ranked first.
    assert out.iloc[0]["model_name"] == "a"
    assert (out["stability_index"] >= 0).all() and (out["stability_index"] <= 1).all()


def test_practical_stability_applies_four_conditions() -> None:
    out = evaluate_practical_stability(_nemenyi(), _stability_summary(), _segment_stability())
    cond_cols = ["c_top_rank", "c_cv_below_median", "c_worst_fold", "c_volatile_robust"]
    assert set(cond_cols).issubset(out.columns)
    row_a = out[out["model_name"] == "a"].iloc[0]
    assert bool(row_a["practically_stable"]) is True
    # 'c' fails worst-fold (0.40 > 0.15) and volatile degradation → not stable.
    row_c = out[out["model_name"] == "c"].iloc[0]
    assert bool(row_c["practically_stable"]) is False


def test_practical_stability_empty_inputs() -> None:
    assert evaluate_practical_stability(None, pd.DataFrame(), pd.DataFrame()).empty


def test_regime_error_breakdown_buckets_by_origin_regime() -> None:
    rows = pd.DataFrame({
        "series_id": ["s1", "s2", "s1", "s2"],
        "model_name": ["m", "m", "m", "m"],
        "origin_regime": ["high_var", "low_var", "high_var", "low_var"],
        "rmse": [5.0, 2.0, 7.0, 1.0],
    })
    out = regime_error_breakdown(rows)
    assert {"model_name", "rmse_high_var", "rmse_low_var", "volatility_penalty"}.issubset(out.columns)
    row = out.iloc[0]
    assert row["rmse_high_var"] == np.mean([5.0, 7.0])
    assert row["rmse_low_var"] == np.mean([2.0, 1.0])
    assert row["volatility_penalty"] == row["rmse_high_var"] - row["rmse_low_var"]
