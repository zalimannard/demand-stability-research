from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def write_json(payload: dict[str, Any], path: Path) -> None:
    """Persist a dictionary to JSON (UTF-8, indented)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def write_table(frame: pd.DataFrame, path: Path) -> None:
    """Persist a dataframe — CSV or Parquet by extension."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        try:
            frame.to_parquet(path, index=False)
            return
        except Exception:
            # Fall back to CSV if pyarrow/fastparquet missing.
            path = path.with_suffix(".csv")
    frame.to_csv(path, index=False)


def write_predictions(frame: pd.DataFrame, path_csv: Path, path_parquet: Path | None = None) -> None:
    """Always emit a CSV (canonical reference) and a parquet copy if pyarrow is available.

    Parquet is far smaller and faster for large prediction frames; the CSV
    keeps backward compatibility with the UI / validate_outputs.
    """
    write_table(frame, path_csv)
    if path_parquet is None:
        return
    try:
        path_parquet.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path_parquet, index=False)
    except Exception:
        pass

