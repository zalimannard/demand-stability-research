from __future__ import annotations

from pathlib import Path

import pandas as pd


# Only these three are mandatory in the unified long format. The static
# identifiers (dept_id / cat_id / store_id / state_id / item_id) are OPTIONAL:
# which ones are present depends on the M5 aggregation level (e.g. cat_store has
# no dept_id, store has neither dept_id nor cat_id). FeatureBuilder, hierarchy
# building and segmentation all probe for these columns defensively.
REQUIRED_COLUMNS = {
    "series_id",
    "date",
    "demand",
}

OPTIONAL_STATIC_COLUMNS = {"dept_id", "cat_id", "store_id", "state_id", "item_id"}


def validate_dataset(frame: pd.DataFrame, data_path: Path | None = None) -> None:
    """Validate the unified dataset schema (mandatory columns + dtypes)."""
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        source = f" in {data_path}" if data_path else ""
        raise ValueError(f"Dataset schema is invalid{source}. Missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Dataset is empty.")
    if not pd.api.types.is_datetime64_any_dtype(frame["date"]):
        raise ValueError("Column 'date' must be datetime64.")
    if frame["series_id"].isna().any():
        raise ValueError("Column 'series_id' contains nulls.")

