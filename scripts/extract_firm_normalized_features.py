#!/usr/bin/env python3
"""Build within-firm normalized text features using only prior call history."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = ROOT / "outputs" / "text_features" / "text_features_v8.csv"
OUTPUT_DIR = ROOT / "outputs" / "text_features" / "layers"
OUTPUT_PATH = OUTPUT_DIR / "10_firm_normalized_features.csv"

KEY_FIELDS = ["ticker", "fiscal_year", "fiscal_quarter", "call_date"]
RAW_FEATURES = [
    "prepared_compound",
    "qa_compound",
    "qa_minus_prepared_compound",
    "qa_share_of_words",
    "total_word_count",
]


def read_rows() -> list[dict[str, str]]:
    with INPUT_PATH.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: (row["ticker"], row["call_date"], row["fiscal_year"], row["fiscal_quarter"]))
    return rows


def to_float(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def sample_std(values: list[float], center: float) -> float:
    if len(values) < 2:
        return 0.0
    variance = sum((value - center) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance)


def build_rows() -> list[dict[str, str | int | float]]:
    source_rows = read_rows()
    history: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    output_rows: list[dict[str, str | int | float]] = []

    for row in source_rows:
        ticker = row["ticker"]
        output: dict[str, str | int | float] = {field: row[field] for field in KEY_FIELDS}
        output["firm_prior_call_count"] = len(history[ticker]["qa_compound"])

        total_word_count = to_float(row.get("total_word_count", ""))
        derived_values = {
            "prepared_compound": to_float(row.get("prepared_compound", "")),
            "qa_compound": to_float(row.get("qa_compound", "")),
            "qa_minus_prepared_compound": to_float(row.get("qa_minus_prepared_compound", "")),
            "qa_share_of_words": to_float(row.get("qa_share_of_words", "")),
            "log_total_word_count": math.log(total_word_count) if total_word_count and total_word_count > 0 else None,
        }

        for feature_name, current_value in derived_values.items():
            prior_values = history[ticker][feature_name]
            prior_mean = mean(prior_values) if prior_values else None
            prior_std = sample_std(prior_values, prior_mean) if prior_values and prior_mean is not None else 0.0

            output[f"{feature_name}_firm_prior_mean"] = round(prior_mean, 6) if prior_mean is not None else ""
            output[f"{feature_name}_firm_prior_std"] = round(prior_std, 6) if prior_values else ""

            if current_value is None or prior_mean is None:
                output[f"{feature_name}_firm_delta"] = ""
                output[f"{feature_name}_firm_zscore"] = ""
            else:
                delta = current_value - prior_mean
                output[f"{feature_name}_firm_delta"] = round(delta, 6)
                if prior_std > 0:
                    output[f"{feature_name}_firm_zscore"] = round(delta / prior_std, 6)
                else:
                    output[f"{feature_name}_firm_zscore"] = ""

            if current_value is not None:
                history[ticker][feature_name].append(current_value)

        output_rows.append(output)

    return output_rows


def write_csv(rows: list[dict[str, str | int | float]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rows = build_rows()
    write_csv(rows)
    print(f"Wrote {OUTPUT_PATH} with {len(rows)} rows")


if __name__ == "__main__":
    main()
