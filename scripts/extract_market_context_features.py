#!/usr/bin/env python3
"""Build benchmark-based market context features around each earnings call."""

from __future__ import annotations

import math
import sys
from datetime import timedelta
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / ".vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

import pandas as pd
import yfinance as yf


INPUT_PATH = ROOT / "outputs" / "modeling_dataset_v9.csv"
OUTPUT_FEATURE_DIR = ROOT / "outputs" / "market_context"
OUTPUT_FEATURE_PATH = OUTPUT_FEATURE_DIR / "market_context_features.csv"
OUTPUT_MODELING_PATH = ROOT / "outputs" / "modeling_dataset_v10.csv"
BENCHMARK = "QQQ"

DATE_FIELD = "Call Date"
EARNINGS_TIME_FIELD = "Earnings Time"


def pct_change(start_value: Optional[float], end_value: Optional[float]) -> Optional[float]:
    if start_value in (None, 0) or end_value is None:
        return None
    if pd.isna(start_value) or pd.isna(end_value):
        return None
    return (end_value / start_value) - 1.0


def trading_window(series: pd.Series, target_date: pd.Timestamp) -> tuple[dict[str, Optional[float]], Optional[int]]:
    if series.empty:
        return {label: None for label in ["T-5", "T-3", "T-1", "T0", "T+1", "T+2"]}, None

    trading_dates = [ts.date() for ts in series.index.to_pydatetime()]
    position = None
    for idx, trading_date in enumerate(trading_dates):
        if trading_date == target_date.date():
            position = idx
            break
    if position is None:
        prior = [idx for idx, trading_date in enumerate(trading_dates) if trading_date < target_date.date()]
        if not prior:
            return {label: None for label in ["T-5", "T-3", "T-1", "T0", "T+1", "T+2"]}, None
        position = prior[-1]

    offsets = {"T-5": -5, "T-3": -3, "T-1": -1, "T0": 0, "T+1": 1, "T+2": 2}
    values: dict[str, Optional[float]] = {}
    for label, offset in offsets.items():
        target_idx = position + offset
        if 0 <= target_idx < len(series):
            values[label] = float(series.iloc[target_idx])
        else:
            values[label] = None
    return values, position


def realized_volatility(series: pd.Series, position: Optional[int], lookback: int) -> Optional[float]:
    if position is None or position <= 1:
        return None
    returns = series.pct_change().dropna()
    if returns.empty:
        return None
    end_idx = position - 1
    start_idx = max(1, end_idx - lookback + 1)
    window = returns.iloc[start_idx:end_idx + 1]
    if len(window) < max(3, min(lookback, 5)):
        return None
    return float(window.std(ddof=0))


def event_benchmark_return(window: dict[str, Optional[float]], earnings_time: str) -> Optional[float]:
    timing = (earnings_time or "").lower()
    if "before" in timing:
        return pct_change(window["T-1"], window["T0"])
    return pct_change(window["T0"], window["T+1"])


def download_benchmark_history(start_date: pd.Timestamp, end_date: pd.Timestamp) -> pd.Series:
    raw = yf.download(
        tickers=BENCHMARK,
        start=(start_date - timedelta(days=45)).date().isoformat(),
        end=(end_date + timedelta(days=5)).date().isoformat(),
        auto_adjust=False,
        progress=False,
        group_by="ticker",
        threads=False,
    )
    if "Close" in raw:
        series = raw["Close"].dropna()
    else:
        series = raw[BENCHMARK]["Close"].dropna()
    if series.empty:
        raise RuntimeError(f"No benchmark history returned for {BENCHMARK}.")
    return series


def main() -> None:
    df = pd.read_csv(INPUT_PATH)
    df[DATE_FIELD] = pd.to_datetime(df[DATE_FIELD])
    benchmark_series = download_benchmark_history(df[DATE_FIELD].min(), df[DATE_FIELD].max())

    feature_rows = []
    for _, row in df.iterrows():
        call_date = row[DATE_FIELD]
        earnings_time = row[EARNINGS_TIME_FIELD]
        window, position = trading_window(benchmark_series, call_date)
        bench_pre_1d = pct_change(window["T-1"], window["T0"])
        bench_pre_3d = pct_change(window["T-3"], window["T0"])
        bench_pre_5d = pct_change(window["T-5"], window["T0"])
        bench_event_1d = event_benchmark_return(window, earnings_time)
        vol_5d = realized_volatility(benchmark_series, position, 5)
        vol_20d = realized_volatility(benchmark_series, position, 20)

        feature_rows.append(
            {
                "Observation ID": row["Observation ID"],
                "benchmark_pre_return_1d": bench_pre_1d,
                "benchmark_pre_return_3d": bench_pre_3d,
                "benchmark_pre_return_5d": bench_pre_5d,
                "benchmark_event_return_1d": bench_event_1d,
                "benchmark_realized_vol_5d": vol_5d,
                "benchmark_realized_vol_20d": vol_20d,
                "benchmark_abs_pre_return_1d": abs(bench_pre_1d) if bench_pre_1d is not None else None,
                "benchmark_abs_event_return_1d": abs(bench_event_1d) if bench_event_1d is not None else None,
                "benchmark_symbol": BENCHMARK,
            }
        )

    feature_df = pd.DataFrame(feature_rows)
    merged = df.merge(feature_df, on="Observation ID", how="left")

    OUTPUT_FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    feature_df.to_csv(OUTPUT_FEATURE_PATH, index=False)
    merged.to_csv(OUTPUT_MODELING_PATH, index=False)

    print(f"Wrote {OUTPUT_FEATURE_PATH}")
    print(f"Wrote {OUTPUT_MODELING_PATH}")


if __name__ == "__main__":
    main()
