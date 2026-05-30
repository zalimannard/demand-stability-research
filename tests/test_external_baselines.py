from __future__ import annotations

import pandas as pd

from src.evaluation.external_baselines import M5_BENCHMARKS_LEVEL12, annotate_against_m5


def test_benchmarks_have_expected_models() -> None:
    names = set(M5_BENCHMARKS_LEVEL12["model_name"])
    assert {"Naive", "Top-1 ensemble"}.issubset(names)


def test_annotate_against_m5_columns() -> None:
    ours = pd.DataFrame({"model_name": ["lightgbm", "ensemble"], "wrmsse": [0.65, 0.70]})
    out = annotate_against_m5(ours)
    assert {"closest_m5_benchmark", "ratio_vs_top1"}.issubset(out.columns)
