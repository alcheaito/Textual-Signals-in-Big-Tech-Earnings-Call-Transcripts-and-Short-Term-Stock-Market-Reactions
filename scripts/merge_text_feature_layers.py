#!/usr/bin/env python3
"""Merge one or more text feature layers into one modeling table."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs" / "text_features"
LAYERS_DIR = OUTPUT_DIR / "layers"
DEFAULT_BASIC_PATH = OUTPUT_DIR / "basic_text_features.csv"
DEFAULT_LAYER_PATHS = [
    LAYERS_DIR / "02_sentiment_features.csv",
    LAYERS_DIR / "03_temporal_change_features.csv",
    LAYERS_DIR / "04_dictionary_features.csv",
    LAYERS_DIR / "05_qa_structure_features.csv",
    LAYERS_DIR / "06_section_divergence_features.csv",
    LAYERS_DIR / "07_early_qa_features.csv",
    LAYERS_DIR / "08_qa_alignment_features.csv",
    LAYERS_DIR / "09_guidance_features.csv",
    LAYERS_DIR / "10_firm_normalized_features.csv",
]
DEFAULT_MERGED_PATH = OUTPUT_DIR / "text_features_v9.csv"

KEY_FIELDS = ["ticker", "fiscal_year", "fiscal_quarter", "call_date"]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def make_key(row: dict[str, str]) -> tuple[str, str, str, str]:
    return tuple(row[field] for field in KEY_FIELDS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge text feature layers into one table.")
    parser.add_argument("--basic", type=Path, default=DEFAULT_BASIC_PATH)
    parser.add_argument(
        "--layer",
        type=Path,
        action="append",
        dest="layers",
        help="Additional layer CSVs to merge. If omitted, the default known layers are used.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_MERGED_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    basic_rows = read_rows(args.basic)
    merged_rows: list[dict[str, str]] = [dict(row) for row in basic_rows]
    layers = args.layers if args.layers else DEFAULT_LAYER_PATHS

    for layer_path in layers:
        layer_rows = read_rows(layer_path)
        layer_map = {make_key(row): row for row in layer_rows}
        next_rows: list[dict[str, str]] = []

        for row in merged_rows:
            key = make_key(row)
            layer = layer_map.get(key)
            if layer is None:
                continue
            merged = dict(row)
            for field, value in layer.items():
                if field in KEY_FIELDS:
                    continue
                merged[field] = value
            next_rows.append(merged)

        merged_rows = next_rows

    fieldnames = list(merged_rows[0].keys()) if merged_rows else []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(merged_rows)

    print(f"Wrote {args.output} with {len(merged_rows)} rows")


if __name__ == "__main__":
    main()
