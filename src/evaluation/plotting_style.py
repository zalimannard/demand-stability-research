"""Project-wide matplotlib styling for thesis-grade figures.

Call :func:`use_thesis_style` once at the start of any script or notebook to
get colorblind-safe palette, larger fonts and consistent grid lines. The
default backend is forced to Agg so figures save reliably in headless CI
environments.
"""
from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt


# Wong-7 colorblind-safe palette (Nature Methods 2011) — order optimised for
# accessibility and grayscale printing.
WONG_PALETTE = [
    "#000000",  # black
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # bluish green
    "#F0E442",  # yellow
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
]


def use_thesis_style(headless: bool = True) -> None:
    if headless:
        matplotlib.use("Agg")
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "font.family": "DejaVu Sans",
        "font.size": 11.0,
        "axes.titlesize": 12.0,
        "axes.labelsize": 11.0,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "legend.fontsize": 9.5,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": plt.cycler(color=WONG_PALETTE),
    })
