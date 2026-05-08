#!/usr/bin/env python3
"""Fill earnings-event price data in the project workbook using Yahoo Finance.

Assumptions:
- The sample is defined by the workbook's existing rows.
- One row corresponds to one earnings call.
- `Close T-5`, `Close T-3`, `Close T-1`, `Close T0`, `Close T+1`, and
  `Close T+2` are mapped using trading-session offsets around the call date.
- Post-event return windows depend on `Earnings Time`:
  - `After Market`: reaction starts after the `T0` close, so post 1D is T0->T+1.
  - `Before Market`: reaction starts before the `T0` session, so post 1D is T-1->T0.

This script updates only the price-related columns and leaves transcript fields
and other metadata untouched.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / ".vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

import pandas as pd
import yfinance as yf
from openpyxl import load_workbook


WORKBOOK_PATH = ROOT / "data" / "Big_Tech_Earnings_Call_Analysis_Template.xlsx"
SHEET_NAME = "Call Data Template"
DEFAULT_BENCHMARK = "QQQ"


PRICE_COLUMNS = [
    "Price Data Source",
    "Close T-5",
    "Close T-3",
    "Close T-1",
    "Close T0",
    "Close T+1",
    "Close T+2",
    "Benchmark Return T0 to T+1",
    "Pre Return 1D",
    "Pre Return 3D",
    "Pre Return 5D",
    "Post Return 1D",
    "Post Return 2D",
    "Abnormal Return 1D",
    "Binary Label 1D",
]


@dataclass
class EventRow:
    excel_row: int
    observation_id: str
    ticker: str
    call_date: date
    earnings_time: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workbook",
        type=Path,
        default=WORKBOOK_PATH,
        help="Workbook to update.",
    )
    parser.add_argument(
        "--benchmark",
        default=DEFAULT_BENCHMARK,
        help="Benchmark ticker used for abnormal return calculations.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit for testing on the first N rows.",
    )
    parser.add_argument(
        "--tickers",
        nargs="*",
        default=None,
        help="Optional subset of tickers to process.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute values without writing them back to the workbook.",
    )
    return parser.parse_args()


def parse_excel_date(value: object) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return datetime.strptime(value[:10], "%Y-%m-%d").date()
    raise ValueError(f"Unsupported date value: {value!r}")


def load_event_rows(
    workbook_path: Path,
    limit: Optional[int] = None,
    tickers: Optional[Sequence[str]] = None,
) -> tuple[object, object, Dict[str, int], List[EventRow]]:
    wb = load_workbook(workbook_path)
    ws = wb[SHEET_NAME]
    headers = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
    header_index = {header: idx + 1 for idx, header in enumerate(headers)}

    ticker_filter = {ticker.upper() for ticker in tickers} if tickers else None
    rows: List[EventRow] = []
    for excel_row in range(2, ws.max_row + 1):
        ticker = ws.cell(excel_row, header_index["Ticker"]).value
        if not ticker:
            continue
        if ticker_filter and str(ticker).upper() not in ticker_filter:
            continue

        call_date_value = ws.cell(excel_row, header_index["Call Date"]).value
        if not call_date_value:
            continue

        rows.append(
            EventRow(
                excel_row=excel_row,
                observation_id=str(ws.cell(excel_row, header_index["Observation ID"]).value),
                ticker=str(ticker).upper(),
                call_date=parse_excel_date(call_date_value),
                earnings_time=str(
                    ws.cell(excel_row, header_index["Earnings Time"]).value or ""
                ).strip(),
            )
        )

    rows.sort(key=lambda row: (row.ticker, row.call_date, row.observation_id))
    if limit is not None:
        rows = rows[:limit]
    return wb, ws, header_index, rows


def download_price_history(
    tickers: Iterable[str],
    start_date: date,
    end_date: date,
) -> Dict[str, pd.Series]:
    ticker_list = sorted(set(tickers))
    raw = yf.download(
        tickers=ticker_list,
        start=start_date.isoformat(),
        end=(end_date + timedelta(days=1)).isoformat(),
        auto_adjust=False,
        progress=False,
        group_by="ticker",
        threads=True,
    )

    history: Dict[str, pd.Series] = {}
    if len(ticker_list) == 1:
        ticker = ticker_list[0]
        close_series = raw["Close"].dropna()
        history[ticker] = close_series
        return history

    for ticker in ticker_list:
        if ticker not in raw:
            raise RuntimeError(f"Yahoo Finance did not return data for ticker {ticker}.")
        close_series = raw[ticker]["Close"].dropna()
        history[ticker] = close_series
    return history


def trading_window(series: pd.Series, target_date: date) -> Dict[str, Optional[float]]:
    if series.empty:
        return {label: None for label in ["T-5", "T-3", "T-1", "T0", "T+1", "T+2"]}

    trading_dates = [ts.date() for ts in series.index.to_pydatetime()]
    position = None
    for idx, trading_date in enumerate(trading_dates):
        if trading_date == target_date:
            position = idx
            break
    if position is None:
        prior = [idx for idx, trading_date in enumerate(trading_dates) if trading_date < target_date]
        if not prior:
            return {label: None for label in ["T-5", "T-3", "T-1", "T0", "T+1", "T+2"]}
        position = prior[-1]

    offsets = {"T-5": -5, "T-3": -3, "T-1": -1, "T0": 0, "T+1": 1, "T+2": 2}
    values: Dict[str, Optional[float]] = {}
    for label, offset in offsets.items():
        target_idx = position + offset
        if 0 <= target_idx < len(series):
            values[label] = float(series.iloc[target_idx])
        else:
            values[label] = None
    return values


def pct_change(start_value: Optional[float], end_value: Optional[float]) -> Optional[float]:
    if start_value in (None, 0) or end_value is None:
        return None
    if math.isnan(start_value) or math.isnan(end_value):
        return None
    return (end_value / start_value) - 1.0


def compute_event_metrics(
    price_window: Dict[str, Optional[float]],
    benchmark_window: Dict[str, Optional[float]],
    earnings_time: str,
) -> Dict[str, Optional[float] | str]:
    timing = earnings_time.lower()

    pre_1d = pct_change(price_window["T-1"], price_window["T0"])
    pre_3d = pct_change(price_window["T-3"], price_window["T0"])
    pre_5d = pct_change(price_window["T-5"], price_window["T0"])

    if "before" in timing:
        post_1d = pct_change(price_window["T-1"], price_window["T0"])
        post_2d = pct_change(price_window["T-1"], price_window["T+1"])
        benchmark_1d = pct_change(benchmark_window["T-1"], benchmark_window["T0"])
    else:
        post_1d = pct_change(price_window["T0"], price_window["T+1"])
        post_2d = pct_change(price_window["T0"], price_window["T+2"])
        benchmark_1d = pct_change(benchmark_window["T0"], benchmark_window["T+1"])

    abnormal_1d = None
    if post_1d is not None and benchmark_1d is not None:
        abnormal_1d = post_1d - benchmark_1d

    binary_label = None
    if post_1d is not None:
        binary_label = 1 if post_1d > 0 else 0

    return {
        "Benchmark Return T0 to T+1": benchmark_1d,
        "Pre Return 1D": pre_1d,
        "Pre Return 3D": pre_3d,
        "Pre Return 5D": pre_5d,
        "Post Return 1D": post_1d,
        "Post Return 2D": post_2d,
        "Abnormal Return 1D": abnormal_1d,
        "Binary Label 1D": binary_label,
    }


def write_value(cell, value: Optional[float] | str | int) -> None:
    cell.value = value
    if isinstance(value, float):
        cell.number_format = "0.0000"


def main() -> None:
    args = parse_args()
    workbook_path = args.workbook.resolve()
    wb, ws, header_index, rows = load_event_rows(workbook_path, args.limit, args.tickers)
    if not rows:
        raise SystemExit("No matching workbook rows found.")

    price_tickers = {row.ticker for row in rows}
    price_tickers.add(args.benchmark.upper())

    earliest = min(row.call_date for row in rows) - timedelta(days=14)
    latest = max(row.call_date for row in rows) + timedelta(days=14)
    history = download_price_history(price_tickers, earliest, latest)

    summary = []
    for row in rows:
        ticker_prices = history.get(row.ticker)
        benchmark_prices = history.get(args.benchmark.upper())
        if ticker_prices is None or benchmark_prices is None:
            raise RuntimeError(f"Missing downloaded history for {row.ticker} or benchmark.")

        price_window = trading_window(ticker_prices, row.call_date)
        benchmark_window = trading_window(benchmark_prices, row.call_date)
        metrics = compute_event_metrics(price_window, benchmark_window, row.earnings_time)

        updates = {
            "Price Data Source": f"Yahoo Finance via yfinance; benchmark={args.benchmark.upper()}",
            "Close T-5": price_window["T-5"],
            "Close T-3": price_window["T-3"],
            "Close T-1": price_window["T-1"],
            "Close T0": price_window["T0"],
            "Close T+1": price_window["T+1"],
            "Close T+2": price_window["T+2"],
            **metrics,
        }

        summary.append(
            (
                row.observation_id,
                row.ticker,
                row.call_date.isoformat(),
                updates["Close T0"],
                updates["Post Return 1D"],
            )
        )

        if args.dry_run:
            continue

        for column_name, value in updates.items():
            write_value(ws.cell(row.excel_row, header_index[column_name]), value)

    if not args.dry_run:
        wb.save(workbook_path)

    print(f"Processed {len(rows)} rows from {workbook_path.name}")
    print("Sample:")
    for item in summary[: min(10, len(summary))]:
        print(item)
    if args.dry_run:
        print("Dry run only: workbook not saved.")


if __name__ == "__main__":
    main()
