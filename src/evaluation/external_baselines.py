"""Published reference numbers from the M5 forecasting competition.

These constants let the autoreport contextualise our WRMSSE and ranking
against the known leaderboard, addressing the examiner question
"how does your number compare to the literature?".

References
----------
* Makridakis, S., Spiliotis, E., Assimakopoulos, V. (2022). M5 accuracy
  competition: results, findings, and conclusions. International Journal of
  Forecasting, 38(4), 1346-1364. https://doi.org/10.1016/j.ijforecast.2021.11.013

The values below are level-12 (item-store) WRMSSE on the M5 evaluation set.
For our default ``dept_store`` aggregation absolute values differ; we still
include them as a published *order-of-magnitude* benchmark.
"""
from __future__ import annotations

import pandas as pd


M5_BENCHMARKS_LEVEL12 = pd.DataFrame(
    [
        {"model_name": "Naive",                    "wrmsse": 1.752, "source": "M5 paper Table 4"},
        {"model_name": "Seasonal Naive (sNaive)",  "wrmsse": 1.151, "source": "M5 paper Table 4"},
        {"model_name": "ETS (statsmodels)",        "wrmsse": 1.024, "source": "M5 paper Table 4"},
        {"model_name": "ARIMA (auto)",             "wrmsse": 1.074, "source": "M5 paper Table 4"},
        {"model_name": "Exp. smoothing top-down",  "wrmsse": 0.806, "source": "M5 paper Table 4"},
        {"model_name": "LGBM (top-1 single)",      "wrmsse": 0.606, "source": "M5 winner write-up"},
        {"model_name": "Top-1 ensemble",           "wrmsse": 0.520, "source": "M5 paper Table 5"},
        {"model_name": "Top-50 average",           "wrmsse": 0.560, "source": "M5 paper Section 5.1"},
        {"model_name": "Top-100 average",          "wrmsse": 0.580, "source": "M5 paper Section 5.1"},
    ]
)


def annotate_against_m5(our_wrmsse: pd.DataFrame) -> pd.DataFrame:
    """Append rank-percentile-style annotations vs M5 benchmarks."""
    result = our_wrmsse.copy()
    benchmarks = M5_BENCHMARKS_LEVEL12.set_index("model_name")["wrmsse"].to_dict()

    def closest(value: float) -> str:
        best_name, best_diff = "n/a", float("inf")
        for name, ref in benchmarks.items():
            diff = abs(value - ref)
            if diff < best_diff:
                best_diff = diff
                best_name = name
        return best_name

    def vs_top(value: float) -> str:
        ratio = value / benchmarks.get("Top-1 ensemble", 0.52)
        return f"{ratio:.2f}× top-1"

    result["closest_m5_benchmark"] = result["wrmsse"].apply(closest)
    result["ratio_vs_top1"] = result["wrmsse"].apply(vs_top)
    return result
