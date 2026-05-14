#!/usr/bin/env python3
"""Build the final modeling dataset by merging workbook outcomes with text features."""

from __future__ import annotations

import csv
import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / ".vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

from openpyxl import load_workbook


WORKBOOK_PATH = ROOT / "data" / "Big_Tech_Earnings_Call_Analysis_Template.xlsx"
DEFAULT_TEXT_FEATURES_PATH = ROOT / "outputs" / "text_features" / "text_features_v9.csv"
DEFAULT_OUTPUT_PATH = ROOT / "outputs" / "modeling_dataset_v9.csv"
SHEET_NAME = "Call Data Template"

KEY_FIELDS = ["ticker", "fiscal_year", "fiscal_quarter", "call_date"]

WORKBOOK_FIELDS = [
    "Observation ID",
    "Include in Model?",
    "Company",
    "Ticker",
    "Fiscal Year",
    "Fiscal Quarter",
    "Earnings Date",
    "Call Date",
    "Earnings Time",
    "Price Data Source",
    "EPS Actual",
    "EPS Estimate",
    "EPS Surprise %",
    "Revenue Actual",
    "Revenue Estimate",
    "Revenue Surprise %",
    "Guidance Direction",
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
    "Calendar Year",
    "Calendar Quarter",
    "Calendar Year-Quarter",
    "In Sample (2023-01-01 to 2026-03-31)?",
]


def normalize_value(value):
    if value is None:
        return ""
    return value


def workbook_key(row: dict[str, object]) -> tuple[str, str, str, str]:
    return (
        str(row["Ticker"]),
        str(row["Fiscal Year"]),
        str(row["Fiscal Quarter"]).replace("Q", ""),
        str(row["Call Date"]),
    )


def text_key(row: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        row["ticker"],
        row["fiscal_year"],
        row["fiscal_quarter"],
        row["call_date"],
    )


def read_workbook_rows() -> list[dict[str, object]]:
    wb = load_workbook(WORKBOOK_PATH, read_only=True, data_only=True)
    ws = wb[SHEET_NAME]
    headers = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1))]
    rows: list[dict[str, object]] = []
    for values in ws.iter_rows(min_row=2, values_only=True):
        row = dict(zip(headers, values))
        if row.get("Ticker") is None or row.get("Call Date") is None:
            continue
        rows.append(row)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the final modeling dataset from workbook + text features.")
    parser.add_argument("--text-features", type=Path, default=DEFAULT_TEXT_FEATURES_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args()


def read_text_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def build_dataset(text_features_path: Path) -> list[dict[str, object]]:
    workbook_rows = read_workbook_rows()
    text_rows = read_text_rows(text_features_path)
    text_map = {text_key(row): row for row in text_rows}
    dataset: list[dict[str, object]] = []

    for wb_row in workbook_rows:
        key = workbook_key(wb_row)
        text_row = text_map.get(key)
        if text_row is None:
            continue

        merged: dict[str, object] = {}
        for field in WORKBOOK_FIELDS:
            merged[field] = normalize_value(wb_row.get(field))
        for field, value in text_row.items():
            if field in KEY_FIELDS:
                continue
            merged[field] = value
        dataset.append(merged)

    return dataset


def write_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    rows = build_dataset(args.text_features)
    write_csv(rows, args.output)
    print(f"Wrote {args.output} with {len(rows)} rows")


if __name__ == "__main__":
    main()
