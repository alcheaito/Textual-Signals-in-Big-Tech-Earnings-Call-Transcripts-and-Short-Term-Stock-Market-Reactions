#!/usr/bin/env python3
"""Add event, surprise, and interaction features to the modeling dataset."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / ".vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

import pandas as pd


INPUT_PATH = ROOT / "outputs" / "modeling_dataset_v3.csv"
OUTPUT_PATH = ROOT / "outputs" / "modeling_dataset_v4.csv"


def normalize_earnings_time(value: str) -> str:
    text = str(value).strip().lower()
    if "after" in text:
        return "after_market"
    if "before" in text:
        return "before_market"
    return "unknown"


def add_binary_flags(df: pd.DataFrame) -> pd.DataFrame:
    df["event_timing_bucket"] = df["Earnings Time"].apply(normalize_earnings_time)
    df["after_market_flag"] = (df["event_timing_bucket"] == "after_market").astype(int)
    df["before_market_flag"] = (df["event_timing_bucket"] == "before_market").astype(int)
    df["unknown_timing_flag"] = (df["event_timing_bucket"] == "unknown").astype(int)

    df["eps_beat_flag"] = (df["EPS Surprise %"] > 0).astype(int)
    df["eps_miss_flag"] = (df["EPS Surprise %"] < 0).astype(int)
    df["revenue_beat_flag"] = (df["Revenue Surprise %"] > 0).astype(int)
    df["revenue_miss_flag"] = (df["Revenue Surprise %"] < 0).astype(int)
    df["dual_beat_flag"] = ((df["eps_beat_flag"] == 1) & (df["revenue_beat_flag"] == 1)).astype(int)
    df["any_miss_flag"] = ((df["eps_miss_flag"] == 1) | (df["revenue_miss_flag"] == 1)).astype(int)
    df["mixed_surprise_flag"] = (
        ((df["eps_beat_flag"] == 1) & (df["revenue_miss_flag"] == 1))
        | ((df["eps_miss_flag"] == 1) & (df["revenue_beat_flag"] == 1))
    ).astype(int)
    return df


def add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    interaction_pairs = [
        ("qa_compound", "EPS Surprise %", "qa_compound_x_eps_surprise"),
        ("qa_compound", "Revenue Surprise %", "qa_compound_x_revenue_surprise"),
        ("qa_minus_prepared_compound", "EPS Surprise %", "qa_minus_prepared_x_eps_surprise"),
        ("qa_minus_prepared_compound", "Revenue Surprise %", "qa_minus_prepared_x_revenue_surprise"),
        ("qa_compound", "after_market_flag", "qa_compound_x_after_market"),
        ("qa_minus_prepared_compound", "after_market_flag", "qa_minus_prepared_x_after_market"),
        ("qa_compound", "any_miss_flag", "qa_compound_x_any_miss"),
        ("qa_minus_prepared_compound", "any_miss_flag", "qa_minus_prepared_x_any_miss"),
        ("qa_compound", "dual_beat_flag", "qa_compound_x_dual_beat"),
        ("qa_minus_prepared_compound", "dual_beat_flag", "qa_minus_prepared_x_dual_beat"),
    ]

    for left, right, output in interaction_pairs:
        df[output] = df[left] * df[right]

    return df


def main() -> None:
    df = pd.read_csv(INPUT_PATH)

    numeric_fields = [
        "EPS Surprise %",
        "Revenue Surprise %",
        "qa_compound",
        "qa_minus_prepared_compound",
    ]
    for field in numeric_fields:
        df[field] = pd.to_numeric(df[field], errors="coerce")

    df = add_binary_flags(df)
    df = add_interactions(df)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {OUTPUT_PATH} with {len(df)} rows")


if __name__ == "__main__":
    main()
