"""Synthetic market-shock injectors for stress-testing forecasters.

Each injector takes a long-format demand frame and returns a copy with the
shock applied to the *training* portion of the series — leaving the test
horizon untouched so that we measure how a model trained on a perturbed
history behaves on the original future. Use cases:

* **level_shift** — abrupt step change in mean (supply-chain disruption,
  pandemic-style demand lift / drop).
* **variance_shift** — multiply residual variability while keeping the mean,
  emulating an increase in market volatility.
* **promo_spike** — randomly insert short-lived demand spikes (flash sales,
  viral events).
* **supply_shock** — zero out demand inside a window (stock-out, force majeure).
* **trend_break** — change the slope of the underlying trend after a date.

The shock spec is a small dataclass; :class:`ShockScenario` glues together
a ready-to-feed pipeline frame and a label that downstream stability
analysis records in its tables.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(slots=True)
class ShockSpec:
    """Specification of a single shock.

    ``magnitude`` semantics differ by ``kind``:

    * ``level_shift`` — additive multiplier on baseline (e.g. 0.3 = +30%).
    * ``variance_shift`` — residual scale multiplier (0.5 = 1.5×, 1.0 = 2×).
    * ``promo_spike`` — relative spike intensity over baseline.
    * ``supply_shock`` — fraction of the window that is zeroed out (0..1).
    * ``trend_break`` — absolute slope as fraction of baseline per remaining day.

    For ``supply_shock`` you can alternatively set ``zero_fraction`` to make the
    semantics explicit; if both are present, ``zero_fraction`` wins.
    """

    kind: str
    magnitude: float = 0.3
    start_fraction: float = 0.6
    duration_fraction: float = 0.2
    seed: int = 42
    zero_fraction: float | None = None  # supply_shock-only override


@dataclass(slots=True)
class ShockScenario:
    """Pair (label, frame) consumed by StabilityAnalyzer."""

    label: str
    frame: pd.DataFrame
    spec: ShockSpec


def _series_window(
    series: pd.Series,
    start_fraction: float,
    duration_fraction: float,
) -> tuple[int, int]:
    n = len(series)
    start = int(np.floor(n * start_fraction))
    end = min(n, start + max(1, int(np.ceil(n * duration_fraction))))
    return start, end


def apply_level_shift(frame: pd.DataFrame, spec: ShockSpec) -> pd.DataFrame:
    work = frame.sort_values(["series_id", "date"]).copy()
    # Demand may be int64 (e.g. aggregated M5 sums); shocks add fractional
    # values, and pandas 3.0 refuses a lossy int<-float assignment. Cast up front.
    work["demand"] = work["demand"].astype(float)
    parts: list[pd.DataFrame] = []
    for _, group in work.groupby("series_id", sort=False):
        group = group.copy().reset_index(drop=True)
        start, end = _series_window(group["demand"], spec.start_fraction, spec.duration_fraction)
        baseline = float(group["demand"].iloc[:start].mean()) if start > 0 else float(group["demand"].mean())
        dcol = group.columns.get_loc("demand")
        group.iloc[start:end, dcol] = group.iloc[start:end, dcol].to_numpy() + baseline * spec.magnitude
        group["demand"] = group["demand"].clip(lower=0.0)
        parts.append(group)
    return pd.concat(parts, ignore_index=True)


def apply_variance_shift(frame: pd.DataFrame, spec: ShockSpec) -> pd.DataFrame:
    rng = np.random.default_rng(spec.seed)
    work = frame.sort_values(["series_id", "date"]).copy()
    # Demand may be int64 (e.g. aggregated M5 sums); shocks add fractional
    # values, and pandas 3.0 refuses a lossy int<-float assignment. Cast up front.
    work["demand"] = work["demand"].astype(float)
    parts: list[pd.DataFrame] = []
    for _, group in work.groupby("series_id", sort=False):
        group = group.copy().reset_index(drop=True)
        start, end = _series_window(group["demand"], spec.start_fraction, spec.duration_fraction)
        dcol = group.columns.get_loc("demand")
        window = group.iloc[start:end, dcol].to_numpy()
        if window.size < 2:
            parts.append(group)
            continue
        mean = float(window.mean())
        residual = window - mean
        scaled = mean + residual * (1.0 + spec.magnitude) + rng.normal(0.0, max(1e-3, mean * spec.magnitude / 4), size=window.size)
        group.iloc[start:end, dcol] = np.clip(scaled, 0.0, None)
        parts.append(group)
    return pd.concat(parts, ignore_index=True)


def apply_promo_spike(frame: pd.DataFrame, spec: ShockSpec) -> pd.DataFrame:
    rng = np.random.default_rng(spec.seed)
    work = frame.sort_values(["series_id", "date"]).copy()
    # Demand may be int64 (e.g. aggregated M5 sums); shocks add fractional
    # values, and pandas 3.0 refuses a lossy int<-float assignment. Cast up front.
    work["demand"] = work["demand"].astype(float)
    parts: list[pd.DataFrame] = []
    for _, group in work.groupby("series_id", sort=False):
        group = group.copy().reset_index(drop=True)
        start, end = _series_window(group["demand"], spec.start_fraction, spec.duration_fraction)
        window_size = end - start
        if window_size <= 0:
            parts.append(group)
            continue
        n_spikes = max(1, int(window_size * 0.1))
        idx = rng.choice(np.arange(start, end), size=min(n_spikes, window_size), replace=False)
        baseline = float(group["demand"].iloc[:start].mean()) if start > 0 else float(group["demand"].mean())
        group.loc[idx, "demand"] = group.loc[idx, "demand"] + baseline * (1 + spec.magnitude * 2)
        parts.append(group)
    return pd.concat(parts, ignore_index=True)


def apply_supply_shock(frame: pd.DataFrame, spec: ShockSpec) -> pd.DataFrame:
    work = frame.sort_values(["series_id", "date"]).copy()
    # Demand may be int64 (e.g. aggregated M5 sums); shocks add fractional
    # values, and pandas 3.0 refuses a lossy int<-float assignment. Cast up front.
    work["demand"] = work["demand"].astype(float)
    parts: list[pd.DataFrame] = []
    fraction = spec.zero_fraction if spec.zero_fraction is not None else spec.magnitude
    fraction = float(min(max(fraction, 0.0), 1.0))
    for _, group in work.groupby("series_id", sort=False):
        group = group.copy().reset_index(drop=True)
        start, end = _series_window(group["demand"], spec.start_fraction, spec.duration_fraction)
        window_size = end - start
        zero_size = max(1, int(window_size * fraction))
        zero_end = min(end, start + zero_size)
        group.iloc[start:zero_end, group.columns.get_loc("demand")] = 0.0
        parts.append(group)
    return pd.concat(parts, ignore_index=True)


def apply_trend_break(frame: pd.DataFrame, spec: ShockSpec) -> pd.DataFrame:
    work = frame.sort_values(["series_id", "date"]).copy()
    # Demand may be int64 (e.g. aggregated M5 sums); shocks add fractional
    # values, and pandas 3.0 refuses a lossy int<-float assignment. Cast up front.
    work["demand"] = work["demand"].astype(float)
    parts: list[pd.DataFrame] = []
    for _, group in work.groupby("series_id", sort=False):
        group = group.copy().reset_index(drop=True)
        start, _ = _series_window(group["demand"], spec.start_fraction, 0.0)
        n = len(group)
        if start >= n:
            parts.append(group)
            continue
        baseline = float(group["demand"].iloc[:start].mean()) if start > 0 else float(group["demand"].mean())
        slope = baseline * spec.magnitude / max(1, n - start)
        adjustment = np.arange(n - start) * slope
        group.loc[start:, "demand"] = group.loc[start:, "demand"] + adjustment
        group["demand"] = group["demand"].clip(lower=0.0)
        parts.append(group)
    return pd.concat(parts, ignore_index=True)


_DISPATCH = {
    "level_shift": apply_level_shift,
    "variance_shift": apply_variance_shift,
    "promo_spike": apply_promo_spike,
    "supply_shock": apply_supply_shock,
    "trend_break": apply_trend_break,
}


def apply_shock(frame: pd.DataFrame, spec: ShockSpec) -> pd.DataFrame:
    if spec.kind not in _DISPATCH:
        raise ValueError(f"Unknown shock kind: {spec.kind}. Valid: {sorted(_DISPATCH)}")
    return _DISPATCH[spec.kind](frame, spec)


def apply_shock_to_window(
    frame: pd.DataFrame,
    spec: ShockSpec,
    window_dates: Iterable[pd.Timestamp],
) -> pd.DataFrame:
    """Apply a shock to ONLY the rows whose date falls in ``window_dates``.

    Unlike the training-history injectors above, this perturbs the *forecast
    window* itself so that a market shock strikes **during** the prediction
    period — the setup the recovery analysis needs. The shock is active over the
    first ``duration_fraction`` of the window and demand returns to normal
    afterwards, which is what makes a recovery (error-decay) curve meaningful.
    Magnitude semantics match :class:`ShockSpec`.
    """
    window = list(window_dates)
    out = frame.sort_values(["series_id", "date"]).copy()
    out["demand"] = out["demand"].astype(float)  # allow fractional shocks on int demand
    if not window:
        return out
    k = max(1, int(np.ceil(len(window) * spec.duration_fraction)))
    # Honour start_fraction: the shock begins ``start_fraction`` of the way into
    # the window (the recovery driver passes 0.0 so the shock lands at the
    # horizon start, leaving the full horizon to observe recovery).
    offset = int(len(window) * float(min(max(spec.start_fraction, 0.0), 1.0)))
    shock_dates = set(window[offset:offset + k])
    window_set = set(window)
    rng = np.random.default_rng(spec.seed)
    fraction = spec.zero_fraction if spec.zero_fraction is not None else spec.magnitude
    fraction = float(min(max(fraction, 0.0), 1.0))
    parts: list[pd.DataFrame] = []
    for _, group in out.groupby("series_id", sort=False):
        group = group.copy().reset_index(drop=True)
        dcol = group.columns.get_loc("demand")
        mask = group["date"].isin(shock_dates).to_numpy()
        if not mask.any():
            parts.append(group)
            continue
        pre = group.loc[~group["date"].isin(window_set), "demand"]
        baseline = float(pre.mean()) if len(pre) else float(group["demand"].mean())
        vals = group.iloc[:, dcol].to_numpy(dtype=float, copy=True)
        idx = np.where(mask)[0]
        if spec.kind == "level_shift":
            vals[idx] = vals[idx] + baseline * spec.magnitude
        elif spec.kind == "supply_shock":
            n_zero = max(1, int(len(idx) * fraction))
            vals[idx[:n_zero]] = 0.0
        elif spec.kind == "promo_spike":
            vals[idx] = vals[idx] + baseline * (1 + spec.magnitude * 2)
        elif spec.kind == "variance_shift":
            seg = vals[idx]
            mean = float(seg.mean())
            noise = rng.normal(0.0, max(1e-3, mean * spec.magnitude / 4), size=seg.size)
            vals[idx] = mean + (seg - mean) * (1.0 + spec.magnitude) + noise
        elif spec.kind == "trend_break":
            vals[idx] = vals[idx] + baseline * spec.magnitude * np.arange(1, len(idx) + 1) / len(idx)
        else:
            raise ValueError(f"Unknown shock kind: {spec.kind}. Valid: {sorted(_DISPATCH)}")
        group.iloc[:, dcol] = np.clip(vals, 0.0, None)
        parts.append(group)
    return pd.concat(parts, ignore_index=True)


def build_scenarios(specs: Iterable[dict]) -> list[ShockScenario]:
    """Convert config-style dicts into ShockScenario objects without applying the shock yet."""
    scenarios: list[ShockScenario] = []
    for raw in specs:
        spec = ShockSpec(**raw)
        scenarios.append(
            ShockScenario(
                label=f"{spec.kind}_{spec.magnitude}",
                frame=pd.DataFrame(),
                spec=spec,
            )
        )
    return scenarios


def materialise(frame: pd.DataFrame, scenarios: list[ShockScenario]) -> list[ShockScenario]:
    """Apply each shock to the frame, returning ready-to-use scenarios."""
    materialised: list[ShockScenario] = []
    for scenario in scenarios:
        shocked = apply_shock(frame, scenario.spec)
        materialised.append(ShockScenario(label=scenario.label, frame=shocked, spec=scenario.spec))
    return materialised
