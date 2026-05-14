#!/usr/bin/env python3
"""Build quarter-over-quarter change features from merged text features."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs" / "text_features"
LAYERS_DIR = OUTPUT_DIR / "layers"
INPUT_PATH = OUTPUT_DIR / "text_features_v1.csv"
OUTPUT_PATH = LAYERS_DIR / "03_temporal_change_features.csv"

KEY_FIELDS = ["ticker", "fiscal_year", "fiscal_quarter", "call_date"]
DATE_FMT = "%Y-%m-%d"

NUMERIC_FIELDS = [
    "prepared_word_count",
    "qa_word_count",
    "total_word_count",
    "qa_share_of_words",
    "prepared_share_of_words",
    "prepared_compound",
    "qa_compound",
    "total_compound",
    "qa_minus_prepared_compound",
    "prepared_pos",
    "qa_pos",
    "total_pos",
    "prepared_neg",
    "qa_neg",
    "total_neg",
    "prepared_chunk_count",
    "qa_chunk_count",
    "total_chunk_count",
    "qa_question_turns",
    "qa_answer_turns",
]

PCT_CHANGE_FIELDS = [
    "prepared_word_count",
    "qa_word_count",
    "total_word_count",
    "qa_share_of_words",
    "prepared_compound",
    "qa_compound",
    "total_compound",
    "qa_minus_prepared_compound",
    "qa_question_turns",
    "qa_answer_turns",
]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def to_float(row: dict[str, str], field: str) -> float:
    return float(row[field])


def to_date(value: str) -> datetime:
    return datetime.strptime(value, DATE_FMT)


def pct_change(current: float, prior: float) -> float:
    if prior == 0:
        return 0.0
    return (current - prior) / prior


def safe_round(value: float) -> float:
    return round(value, 6)


def build_temporal_rows(rows: list[dict[str, str]]) -> list[dict[str, str | int | float]]:
    sorted_rows = sorted(
        rows,
        key=lambda row: (
            row["ticker"],
            row["call_date"],
            int(row["fiscal_year"]),
            int(row["fiscal_quarter"]),
        ),
    )

    prior_by_ticker: dict[str, dict[str, str | int]] = {}
    temporal_rows: list[dict[str, str | int | float]] = []

    for row in sorted_rows:
        ticker = row["ticker"]
        prior = prior_by_ticker.get(ticker)

        output: dict[str, str | int | float] = {field: row[field] for field in KEY_FIELDS}
        output["company_name"] = row["company_name"]
        output["has_prior_call"] = 1 if prior else 0

        if prior is None:
            output["prior_call_date"] = ""
            output["days_since_prior_call"] = ""
            output["call_sequence_number"] = 1
            for field in NUMERIC_FIELDS:
                output[f"{field}_delta"] = ""
            for field in PCT_CHANGE_FIELDS:
                output[f"{field}_pct_change"] = ""
        else:
            current_date = to_date(row["call_date"])
            prior_date = to_date(str(prior["call_date"]))
            output["prior_call_date"] = prior["call_date"]
            output["days_since_prior_call"] = (current_date - prior_date).days
            output["call_sequence_number"] = int(prior["_call_sequence_number"]) + 1

            for field in NUMERIC_FIELDS:
                current_value = to_float(row, field)
                prior_value = float(prior[field])
                output[f"{field}_delta"] = safe_round(current_value - prior_value)

            for field in PCT_CHANGE_FIELDS:
                current_value = to_float(row, field)
                prior_value = float(prior[field])
                output[f"{field}_pct_change"] = safe_round(pct_change(current_value, prior_value))

        row_with_seq = dict(row)
        row_with_seq["_call_sequence_number"] = output["call_sequence_number"]
        prior_by_ticker[ticker] = row_with_seq
        temporal_rows.append(output)

    return temporal_rows


def write_csv(rows: list[dict[str, str | int | float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rows = read_rows(INPUT_PATH)
    temporal_rows = build_temporal_rows(rows)
    write_csv(temporal_rows, OUTPUT_PATH)
    print(f"Wrote {OUTPUT_PATH} with {len(temporal_rows)} rows")


if __name__ == "__main__":
    main()
