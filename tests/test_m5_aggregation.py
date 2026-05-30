from __future__ import annotations

import pandas as pd
import pytest

from src.data.m5 import AGGREGATION_COLS, _aggregate_frame


def _make_item_store_frame() -> pd.DataFrame:
    """Minimal long-format item-store frame for aggregation tests."""
    dates = pd.date_range("2020-01-01", periods=5)
    rows = []
    # 2 depts × 2 stores × 2 items = 8 item-store series
    for dept_id, cat_id in [("HOBBIES_1", "HOBBIES"), ("FOODS_1", "FOODS")]:
        for store_id, state_id in [("CA_1", "CA"), ("TX_1", "TX")]:
            for item_id in [f"{dept_id}_001", f"{dept_id}_002"]:
                series_id = f"{store_id}_{item_id}"
                for date in dates:
                    rows.append(
                        {
                            "series_id": series_id,
                            "date": date,
                            "demand": 1.0,
                            "sell_price": 2.0,
                            "item_id": item_id,
                            "dept_id": dept_id,
                            "cat_id": cat_id,
                            "store_id": store_id,
                            "state_id": state_id,
                            "event_name_1": None,
                            "event_type_1": None,
                            "snap_CA": 0,
                            "snap_TX": 0,
                            "snap_WI": 0,
                        }
                    )
    return pd.DataFrame(rows)


def test_dept_store_series_count() -> None:
    df = _make_item_store_frame()
    result = _aggregate_frame(df, "dept_store")
    # 2 depts × 2 stores = 4 series
    assert result["series_id"].nunique() == 4


def test_dept_store_series_id_format() -> None:
    df = _make_item_store_frame()
    result = _aggregate_frame(df, "dept_store")
    # series_id should be dept_id + "_" + store_id
    expected = {"HOBBIES_1_CA_1", "HOBBIES_1_TX_1", "FOODS_1_CA_1", "FOODS_1_TX_1"}
    assert set(result["series_id"].unique()) == expected


def test_demand_is_summed() -> None:
    df = _make_item_store_frame()
    result = _aggregate_frame(df, "dept_store")
    # Each dept-store has 2 items each with demand=1 → aggregated demand should be 2
    assert (result["demand"] == 2.0).all()


def test_sell_price_is_averaged() -> None:
    df = _make_item_store_frame()
    result = _aggregate_frame(df, "dept_store")
    # All items have sell_price=2.0 → average is 2.0
    assert (result["sell_price"] == 2.0).all()


def test_store_level_series_count() -> None:
    df = _make_item_store_frame()
    result = _aggregate_frame(df, "store")
    # 2 stores
    assert result["series_id"].nunique() == 2


def test_aggregation_preserves_date_count() -> None:
    df = _make_item_store_frame()
    result = _aggregate_frame(df, "dept_store")
    # Each of 4 series has 5 dates
    assert len(result) == 4 * 5


def test_unknown_aggregation_level_raises() -> None:
    from src.data.m5 import load_m5_dataset
    with pytest.raises(ValueError, match="Unknown aggregation_level"):
        load_m5_dataset(Path("/nonexistent"), aggregation_level="bad_level")


def test_aggregation_cols_coverage() -> None:
    expected_levels = {"item_store", "dept_store", "cat_store", "store", "dept", "cat", "state"}
    assert set(AGGREGATION_COLS.keys()) == expected_levels


from pathlib import Path
