from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

LOGGER = logging.getLogger(__name__)

# Maps aggregation_level names to the columns used as group keys.
AGGREGATION_COLS: dict[str, list[str]] = {
    "item_store": [],          # no aggregation – original 30 490 series
    "dept_store": ["dept_id", "store_id"],   # 70 series  ← recommended for thesis
    "cat_store": ["cat_id", "store_id"],     # 30 series
    "store": ["store_id"],                   # 10 series
    "dept": ["dept_id"],                     # 7 series
    "cat": ["cat_id"],                       # 3 series
    "state": ["state_id"],                   # 3 series
}

_CALENDAR_COLS = ["event_name_1", "event_type_1", "snap_CA", "snap_TX", "snap_WI"]

# Extra static columns that can be inferred from the group keys (1-to-1 relations in M5).
_LEVEL_EXTRAS: dict[str, list[str]] = {
    "item_store": [],
    "dept_store": ["cat_id", "state_id"],   # dept→cat is 1:1; store→state is 1:1
    "cat_store": ["state_id"],              # store→state is 1:1
    "store": ["state_id"],
    "dept": ["cat_id"],                     # dept→cat is 1:1
    "cat": [],
    "state": [],
}


def m5_files_exist(root: Path, sales_file: str = "sales_train_validation.csv") -> bool:
    """Check whether the standard M5 files exist."""
    required = {sales_file, "calendar.csv", "sell_prices.csv"}
    if not root.exists():
        return False
    existing = {path.name for path in root.glob("*.csv")}
    return required.issubset(existing)


def load_m5_dataset(
    root: Path,
    limit_series: int | None = None,
    sales_file: str = "sales_train_validation.csv",
    aggregation_level: str = "item_store",
) -> pd.DataFrame:
    """Load M5 files and return a unified long-format frame.

    Parameters
    ----------
    root:
        Directory that contains the three M5 CSV files.
    limit_series:
        If set, keep at most this many unique ``series_id`` values.
        Applied *after* aggregation, so with ``dept_store`` it limits the
        number of department × store combinations, not items.
    sales_file:
        Name of the sales CSV (validation or evaluation variant).
    aggregation_level:
        One of the keys in ``AGGREGATION_COLS``.  ``"item_store"`` keeps the
        original granularity; all other values aggregate demand by summing and
        sell_price by averaging.
    """
    if aggregation_level not in AGGREGATION_COLS:
        raise ValueError(
            f"Unknown aggregation_level '{aggregation_level}'. "
            f"Valid choices: {list(AGGREGATION_COLS)}"
        )

    sales_path = root / sales_file
    if not sales_path.exists():
        raise FileNotFoundError(f"Sales file not found: {sales_path}")

    LOGGER.info("Reading M5 CSV files from %s ...", root)
    sales = pd.read_csv(sales_path)
    calendar = pd.read_csv(root / "calendar.csv")
    prices = pd.read_csv(root / "sell_prices.csv")
    LOGGER.info("CSV files loaded. Melting to long format (%d rows × %d day-columns) ...",
                len(sales), sum(1 for c in sales.columns if c.startswith("d_")))

    # For item_store we can limit rows early to avoid melting 30 K rows.
    if aggregation_level == "item_store" and limit_series is not None:
        sales = sales.head(limit_series).copy()

    day_columns = [col for col in sales.columns if col.startswith("d_")]
    id_columns = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    long_sales = sales.melt(
        id_vars=id_columns, value_vars=day_columns, var_name="d", value_name="demand"
    )
    long_sales["series_id"] = long_sales["store_id"] + "_" + long_sales["item_id"]

    calendar_subset = calendar[["d", "date", "wm_yr_wk"] + _CALENDAR_COLS].copy()
    calendar_subset["date"] = pd.to_datetime(calendar_subset["date"])

    merged = long_sales.merge(calendar_subset, on="d", how="left")
    merged = merged.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    merged = merged.sort_values(["series_id", "date"]).reset_index(drop=True)
    merged["sell_price"] = (
        merged.groupby("series_id")["sell_price"]
        .transform(lambda s: s.ffill().bfill())
    )
    merged["sell_price"] = merged["sell_price"].fillna(merged["sell_price"].median())

    if aggregation_level != "item_store":
        LOGGER.info("Aggregating to %s level ...", aggregation_level)
        merged = _aggregate_frame(merged, aggregation_level)
        LOGGER.info("Aggregation done: %d series.", merged["series_id"].nunique())

    # Limit series count (after aggregation for non-item_store levels).
    if limit_series is not None and aggregation_level != "item_store":
        keep = merged["series_id"].drop_duplicates().head(limit_series)
        merged = merged[merged["series_id"].isin(keep)].copy()
        LOGGER.info("Limited to %d series.", merged["series_id"].nunique())

    LOGGER.info("Dataset ready: %d series, %d rows.", merged["series_id"].nunique(), len(merged))
    output_cols = [
        "series_id", "date", "demand",
        "item_id", "dept_id", "cat_id", "store_id", "state_id",
        "sell_price",
    ] + _CALENDAR_COLS
    present_cols = [c for c in output_cols if c in merged.columns]
    return merged[present_cols].sort_values(["series_id", "date"]).reset_index(drop=True)


def _aggregate_frame(df: pd.DataFrame, aggregation_level: str) -> pd.DataFrame:
    """Aggregate item-level long frame to the requested granularity."""
    agg_cols = AGGREGATION_COLS[aggregation_level]
    extra_static = [c for c in _LEVEL_EXTRAS[aggregation_level] if c in df.columns]
    calendar_pass = [c for c in _CALENDAR_COLS if c in df.columns]

    group_keys = agg_cols + ["date"]
    agg_spec: dict[str, str] = {"demand": "sum", "sell_price": "mean"}
    for col in extra_static + calendar_pass:
        agg_spec[col] = "first"

    aggregated = df.groupby(group_keys, sort=True).agg(agg_spec).reset_index()
    aggregated["series_id"] = (
        aggregated[agg_cols].astype(str).apply("_".join, axis=1)
    )

    # Re-apply forward/backward fill after aggregation.
    aggregated["sell_price"] = (
        aggregated.groupby("series_id")["sell_price"]
        .transform(lambda s: s.ffill().bfill())
    )
    aggregated["sell_price"] = aggregated["sell_price"].fillna(aggregated["sell_price"].median())

    return aggregated.sort_values(["series_id", "date"]).reset_index(drop=True)
