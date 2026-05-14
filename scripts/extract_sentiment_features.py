#!/usr/bin/env python3
"""Build first-pass sentiment features from prepared remarks and Q&A files."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / ".vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from extract_basic_text_features import clean_text, iter_section_pairs


OUTPUT_DIR = ROOT / "outputs" / "text_features" / "layers"
DEFAULT_OUTPUT_PATH = OUTPUT_DIR / "02_sentiment_features.csv"
WORD_RE = re.compile(r"\b[\w']+\b")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def label_from_compound(compound: float) -> str:
    if compound >= 0.05:
        return "positive"
    if compound <= -0.05:
        return "negative"
    return "neutral"


def score_text(analyzer: SentimentIntensityAnalyzer, text: str) -> dict[str, float | str]:
    scores = analyzer.polarity_scores(text)
    scores = {key: round(value, 6) for key, value in scores.items()}
    scores["label"] = label_from_compound(float(scores["compound"]))
    return scores


def count_words(text: str) -> int:
    return len(WORD_RE.findall(text))


def split_into_chunks(text: str, max_words: int = 120) -> list[str]:
    sentences = [segment.strip() for segment in SENTENCE_SPLIT_RE.split(text) if segment.strip()]
    if not sentences:
        return [text] if text.strip() else []

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for sentence in sentences:
        sentence_words = count_words(sentence)
        if current and current_words + sentence_words > max_words:
            chunks.append(" ".join(current).strip())
            current = [sentence]
            current_words = sentence_words
        else:
            current.append(sentence)
            current_words += sentence_words

    if current:
        chunks.append(" ".join(current).strip())

    return chunks


def aggregate_chunk_scores(
    analyzer: SentimentIntensityAnalyzer, text: str
) -> dict[str, float | str | int]:
    chunks = split_into_chunks(text)
    if not chunks:
        return {
            "compound": 0.0,
            "pos": 0.0,
            "neu": 0.0,
            "neg": 0.0,
            "label": "neutral",
            "chunk_count": 0,
        }

    weighted_totals = {"compound": 0.0, "pos": 0.0, "neu": 0.0, "neg": 0.0}
    total_weight = 0

    for chunk in chunks:
        chunk_weight = max(count_words(chunk), 1)
        chunk_scores = analyzer.polarity_scores(chunk)
        for key in weighted_totals:
            weighted_totals[key] += chunk_scores[key] * chunk_weight
        total_weight += chunk_weight

    aggregated = {
        key: round(weighted_totals[key] / total_weight, 6) if total_weight else 0.0
        for key in weighted_totals
    }
    aggregated["label"] = label_from_compound(float(aggregated["compound"]))
    aggregated["chunk_count"] = len(chunks)
    return aggregated


def build_row(pair, analyzer: SentimentIntensityAnalyzer) -> dict[str, str | int | float]:
    prepared_raw = pair.prepared_path.read_text(encoding="utf-8")
    qa_raw = pair.qa_path.read_text(encoding="utf-8")

    prepared_clean = clean_text(prepared_raw, "prepared_remarks")
    qa_clean = clean_text(qa_raw, "qa")
    total_clean = f"{prepared_clean} {qa_clean}".strip()

    prepared_scores = aggregate_chunk_scores(analyzer, prepared_clean)
    qa_scores = aggregate_chunk_scores(analyzer, qa_clean)
    total_scores = aggregate_chunk_scores(analyzer, total_clean)

    return {
        "company_folder": pair.company_folder,
        "company_name": pair.company_name,
        "ticker": pair.ticker,
        "fiscal_year": pair.fiscal_year,
        "fiscal_quarter": pair.fiscal_quarter,
        "call_date": pair.call_date,
        "prepared_compound": prepared_scores["compound"],
        "prepared_pos": prepared_scores["pos"],
        "prepared_neu": prepared_scores["neu"],
        "prepared_neg": prepared_scores["neg"],
        "prepared_label": prepared_scores["label"],
        "prepared_chunk_count": prepared_scores["chunk_count"],
        "qa_compound": qa_scores["compound"],
        "qa_pos": qa_scores["pos"],
        "qa_neu": qa_scores["neu"],
        "qa_neg": qa_scores["neg"],
        "qa_label": qa_scores["label"],
        "qa_chunk_count": qa_scores["chunk_count"],
        "total_compound": total_scores["compound"],
        "total_pos": total_scores["pos"],
        "total_neu": total_scores["neu"],
        "total_neg": total_scores["neg"],
        "total_label": total_scores["label"],
        "total_chunk_count": total_scores["chunk_count"],
        "qa_minus_prepared_compound": round(
            float(qa_scores["compound"]) - float(prepared_scores["compound"]), 6
        ),
        "qa_minus_prepared_pos": round(
            float(qa_scores["pos"]) - float(prepared_scores["pos"]), 6
        ),
        "qa_minus_prepared_neg": round(
            float(qa_scores["neg"]) - float(prepared_scores["neg"]), 6
        ),
    }


def select_pairs(start: int, limit: int | None) -> list:
    pairs = iter_section_pairs()
    if start < 0:
        raise ValueError("start must be non-negative")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive when provided")
    selected = pairs[start:] if limit is None else pairs[start : start + limit]
    return selected


def write_csv(rows: list[dict[str, str | int | float]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract first-pass transcript sentiment features in controllable batches."
    )
    parser.add_argument("--start", type=int, default=0, help="0-based starting row index")
    parser.add_argument("--limit", type=int, default=None, help="Number of rows to process")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="CSV output path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pairs = select_pairs(args.start, args.limit)
    analyzer = SentimentIntensityAnalyzer()

    rows = [build_row(pair, analyzer) for pair in pairs]
    write_csv(rows, args.output)
    end_index = args.start + len(rows) - 1 if rows else args.start
    print(
        f"Wrote {args.output} with {len(rows)} rows "
        f"(source rows {args.start} to {end_index})"
    )


if __name__ == "__main__":
    main()
