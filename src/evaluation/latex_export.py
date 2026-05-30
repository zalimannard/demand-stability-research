"""Tiny LaTeX exporter for tables.

We don't pull in jinja or pandas.io.formats — keeps the dep surface zero.
Generated tables use ``booktabs`` (\\toprule / \\midrule / \\bottomrule),
which is the de-facto thesis convention.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def dataframe_to_latex(df: pd.DataFrame, caption: str = "", label: str = "", precision: int = 3) -> str:
    if df.empty:
        return "\\begin{table}[h]\\centering\\caption{" + caption + "}\\label{" + label + "}\n" \
               "\\begin{tabular}{c}\\toprule no data \\\\\\bottomrule\\end{tabular}\\end{table}\n"
    rounded = df.copy()
    for col in rounded.select_dtypes(include="number").columns:
        rounded[col] = rounded[col].round(precision)
    cols = list(rounded.columns)
    col_spec = "l" + "r" * (len(cols) - 1)
    lines = [
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{" + caption.replace("&", "\\&") + "}",
        "\\label{" + label + "}",
        "\\begin{tabular}{" + col_spec + "}",
        "\\toprule",
        " & ".join(str(c).replace("_", "\\_") for c in cols) + " \\\\",
        "\\midrule",
    ]
    for _, row in rounded.iterrows():
        cells = [str(v).replace("_", "\\_") for v in row.tolist()]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def export_thesis_tables(
    tables: dict[str, pd.DataFrame],
    output_dir: Path,
) -> None:
    """Dump each named table as a standalone .tex file ready to \\input{}."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        path = output_dir / f"{name}.tex"
        path.write_text(
            dataframe_to_latex(frame, caption=name.replace("_", " ").title(), label=f"tab:{name}"),
            encoding="utf-8",
        )
