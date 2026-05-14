#!/usr/bin/env python3
"""Fetch EPS/revenue surprise data from FMP and merge it into the workbook."""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / ".vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

import requests
from openpyxl import load_workbook


WORKBOOK_PATH = ROOT / "data" / "Big_Tech_Earnings_Call_Analysis_Template.xlsx"
OUTPUT_DIR = ROOT / "outputs" / "earnings_surprises"
MATCHES_CSV = OUTPUT_DIR / "fmp_earnings_matches.csv"
RAW_JSON_DIR = OUTPUT_DIR / "raw_fmp_responses"
SHEET_NAME = "Call Data Template"
API_BASE = "https://financialmodelingprep.com/stable/earnings"
DATE_FMT = "%Y-%m-%d"
MAX_DATE_GAP_DAYS = 10
REQUEST_SLEEP_SECONDS = 0.25
CHECKPOINT_EVERY_SYMBOLS = 5
MAX_RETRIES = 3

TARGET_COLUMNS = [
    "EPS Actual",
    "EPS Estimate",
    "EPS Surprise %",
    "Revenue Actual",
    "Revenue Estimate",
    "Revenue Surprise %",
]


@dataclass
class WorkbookRow:
    row_number: int
    ticker: str
    fiscal_year: int
    fiscal_quarter: str
    call_date: str
    include_in_model: str
    in_sample: str


def load_api_key() -> str:
    api_key = os.getenv("FMP_API_KEY", "").strip()
    if api_key:
        return api_key
    raise SystemExit(
        "Missing FMP_API_KEY. Export it in your shell first, for example:\n"
        "export FMP_API_KEY='your_key_here'"
    )


def parse_date(value: str) -> datetime:
    return datetime.strptime(value, DATE_FMT)


def compute_surprise_pct(actual: Any, estimate: Any) -> float | None:
    try:
        actual_f = float(actual)
        estimate_f = float(estimate)
    except (TypeError, ValueError):
        return None
    if estimate_f == 0:
        return None
    return (actual_f - estimate_f) / abs(estimate_f)


def get_headers(ws) -> dict[str, int]:
    return {cell.value: idx for idx, cell in enumerate(ws[1], start=1)}


def iter_target_rows(ws, headers: dict[str, int]) -> list[WorkbookRow]:
    rows: list[WorkbookRow] = []
    for row_num in range(2, ws.max_row + 1):
        ticker = ws.cell(row=row_num, column=headers["Ticker"]).value
        call_date = ws.cell(row=row_num, column=headers["Call Date"]).value
        if not ticker or not call_date:
            continue
        rows.append(
            WorkbookRow(
                row_number=row_num,
                ticker=str(ticker),
                fiscal_year=int(ws.cell(row=row_num, column=headers["Fiscal Year"]).value),
                fiscal_quarter=str(ws.cell(row=row_num, column=headers["Fiscal Quarter"]).value),
                call_date=str(call_date),
                include_in_model=str(
                    ws.cell(row=row_num, column=headers["Include in Model?"]).value or ""
                ),
                in_sample=str(
                    ws.cell(
                        row=row_num,
                        column=headers["In Sample (2023-01-01 to 2026-03-31)?"],
                    ).value
                    or ""
                ),
            )
        )
    return rows


def fetch_symbol_data(session: requests.Session, api_key: str, symbol: str) -> list[dict[str, Any]]:
    params = {"symbol": symbol, "apikey": api_key}
    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = session.get(API_BASE, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            if isinstance(data, dict):
                if data.get("Error Message"):
                    raise RuntimeError(f"{symbol}: {data['Error Message']}")
                if data.get("error"):
                    raise RuntimeError(f"{symbol}: {data['error']}")
            if not isinstance(data, list):
                raise RuntimeError(f"{symbol}: unexpected response shape")
            return data
        except Exception as exc:
            last_error = exc
            time.sleep(attempt)
    raise RuntimeError(f"{symbol}: failed after {MAX_RETRIES} attempts: {last_error}")


def select_best_match(call_date: str, candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    target_date = parse_date(call_date)
    best: tuple[int, dict[str, Any]] | None = None
    for candidate in candidates:
        report_date = candidate.get("date")
        if not report_date:
            continue
        try:
            gap = abs((parse_date(str(report_date)) - target_date).days)
        except ValueError:
            continue
        if gap > MAX_DATE_GAP_DAYS:
            continue
        if best is None or gap < best[0]:
            best = (gap, candidate)
    return best[1] if best else None


def write_raw_json(symbol: str, payload: list[dict[str, Any]]) -> None:
    RAW_JSON_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_JSON_DIR / f"{symbol}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_matches_csv(rows: list[dict[str, Any]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with MATCHES_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    api_key = load_api_key()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    wb = load_workbook(WORKBOOK_PATH)
    ws = wb[SHEET_NAME]
    headers = get_headers(ws)
    workbook_rows = iter_target_rows(ws, headers)

    rows_by_symbol: dict[str, list[WorkbookRow]] = {}
    for row in workbook_rows:
        rows_by_symbol.setdefault(row.ticker, []).append(row)

    symbols = sorted(rows_by_symbol)
    session = requests.Session()
    match_rows: list[dict[str, Any]] = []

    processed_symbols = 0
    for symbol in symbols:
        try:
            payload = fetch_symbol_data(session, api_key, symbol)
        except Exception as exc:
            for row in rows_by_symbol[symbol]:
                match_rows.append(
                    {
                        "ticker": row.ticker,
                        "fiscal_year": row.fiscal_year,
                        "fiscal_quarter": row.fiscal_quarter,
                        "call_date": row.call_date,
                        "matched_report_date": "",
                        "date_gap_days": "",
                        "eps_actual": "",
                        "eps_estimate": "",
                        "eps_surprise_pct": "",
                        "revenue_actual": "",
                        "revenue_estimate": "",
                        "revenue_surprise_pct": "",
                        "match_found": "No",
                        "error": str(exc),
                    }
                )
            print(f"Skipping {symbol}: {exc}")
            continue

        write_raw_json(symbol, payload)

        for row in rows_by_symbol[symbol]:
            match = select_best_match(row.call_date, payload)
            eps_actual = match.get("epsActual") if match else None
            eps_estimate = match.get("epsEstimated") if match else None
            rev_actual = match.get("revenueActual") if match else None
            rev_estimate = match.get("revenueEstimated") if match else None
            eps_surprise_pct = compute_surprise_pct(eps_actual, eps_estimate)
            rev_surprise_pct = compute_surprise_pct(rev_actual, rev_estimate)

            ws.cell(row=row.row_number, column=headers["EPS Actual"]).value = eps_actual
            ws.cell(row=row.row_number, column=headers["EPS Estimate"]).value = eps_estimate
            ws.cell(row=row.row_number, column=headers["EPS Surprise %"]).value = eps_surprise_pct
            ws.cell(row=row.row_number, column=headers["Revenue Actual"]).value = rev_actual
            ws.cell(row=row.row_number, column=headers["Revenue Estimate"]).value = rev_estimate
            ws.cell(row=row.row_number, column=headers["Revenue Surprise %"]).value = rev_surprise_pct

            report_date = match.get("date") if match else ""
            date_gap_days = ""
            if match and report_date:
                date_gap_days = abs(
                    (parse_date(str(report_date)) - parse_date(row.call_date)).days
                )

            match_rows.append(
                {
                    "ticker": row.ticker,
                    "fiscal_year": row.fiscal_year,
                    "fiscal_quarter": row.fiscal_quarter,
                    "call_date": row.call_date,
                    "matched_report_date": report_date,
                    "date_gap_days": date_gap_days,
                    "eps_actual": eps_actual,
                    "eps_estimate": eps_estimate,
                    "eps_surprise_pct": eps_surprise_pct,
                    "revenue_actual": rev_actual,
                    "revenue_estimate": rev_estimate,
                    "revenue_surprise_pct": rev_surprise_pct,
                    "match_found": "Yes" if match else "No",
                    "error": "",
                }
            )

        processed_symbols += 1
        if processed_symbols % CHECKPOINT_EVERY_SYMBOLS == 0:
            wb.save(WORKBOOK_PATH)
            write_matches_csv(match_rows)
            print(f"Checkpoint saved after {processed_symbols} symbols")

        time.sleep(REQUEST_SLEEP_SECONDS)

    wb.save(WORKBOOK_PATH)
    write_matches_csv(match_rows)
    print(f"Updated workbook: {WORKBOOK_PATH}")
    print(f"Wrote match log: {MATCHES_CSV}")
    print(f"Wrote raw symbol responses to: {RAW_JSON_DIR}")


if __name__ == "__main__":
    main()
