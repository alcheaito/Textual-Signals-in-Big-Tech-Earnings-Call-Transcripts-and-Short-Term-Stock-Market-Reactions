#!/usr/bin/env python3
"""Build question-answer alignment and evasiveness features from Q&A exchanges."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / ".vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from extract_basic_text_features import clean_text, iter_section_pairs
from extract_early_qa_features import build_exchanges
from extract_qa_structure_features import extract_management_speakers, extract_speaker_blocks
from extract_sentiment_features import count_words

OUTPUT_DIR = ROOT / "outputs" / "text_features" / "layers"
OUTPUT_PATH = OUTPUT_DIR / "08_qa_alignment_features.csv"


def safe_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return round(numerator / denominator, 6)


def text_cosine(left: str, right: str) -> float:
    if not left.strip() or not right.strip():
        return 0.0
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform([left, right])
    return round(float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0]), 6)


def exchange_metrics(exchange: dict[str, str]) -> dict[str, float | int]:
    question_text = exchange["question_text"]
    answer_text = exchange["answer_text"]
    question_words = count_words(question_text)
    answer_words = count_words(answer_text)
    overlap_cosine = text_cosine(question_text, answer_text)
    return {
        "question_words": question_words,
        "answer_words": answer_words,
        "answer_to_question_word_ratio": safe_ratio(answer_words, question_words),
        "question_answer_cosine": overlap_cosine,
        "question_answer_divergence": round(1.0 - overlap_cosine, 6),
    }


def aggregate_window(exchanges: list[dict[str, str]], count: int) -> dict[str, float | int]:
    window = exchanges[:count]
    if not window:
        return {
            "exchange_count": 0,
            "avg_cosine": 0.0,
            "min_cosine": 0.0,
            "max_cosine": 0.0,
            "avg_divergence": 0.0,
            "avg_answer_to_question_ratio": 0.0,
            "long_answer_low_alignment_count": 0,
        }

    metrics = [exchange_metrics(exchange) for exchange in window]
    cosines = [float(metric["question_answer_cosine"]) for metric in metrics]
    divergences = [float(metric["question_answer_divergence"]) for metric in metrics]
    ratios = [float(metric["answer_to_question_word_ratio"]) for metric in metrics]
    low_alignment_flags = [
        1
        for metric in metrics
        if float(metric["answer_to_question_word_ratio"]) >= 2.0 and float(metric["question_answer_cosine"]) <= 0.15
    ]

    return {
        "exchange_count": len(window),
        "avg_cosine": round(sum(cosines) / len(cosines), 6),
        "min_cosine": round(min(cosines), 6),
        "max_cosine": round(max(cosines), 6),
        "avg_divergence": round(sum(divergences) / len(divergences), 6),
        "avg_answer_to_question_ratio": round(sum(ratios) / len(ratios), 6),
        "long_answer_low_alignment_count": len(low_alignment_flags),
    }


def build_rows() -> list[dict[str, str | int | float]]:
    rows: list[dict[str, str | int | float]] = []
    for pair in iter_section_pairs():
        prepared_raw = pair.prepared_path.read_text(encoding="utf-8")
        qa_raw = pair.qa_path.read_text(encoding="utf-8")
        management_speakers = extract_management_speakers(prepared_raw)
        qa_blocks = extract_speaker_blocks(qa_raw)
        exchanges = build_exchanges(qa_blocks, management_speakers)

        first_exchange = exchange_metrics(exchanges[0]) if exchanges else {
            "question_words": 0,
            "answer_words": 0,
            "answer_to_question_word_ratio": 0.0,
            "question_answer_cosine": 0.0,
            "question_answer_divergence": 0.0,
        }
        first_three = aggregate_window(exchanges, 3)
        full_window = aggregate_window(exchanges, len(exchanges))

        rows.append(
            {
                "company_folder": pair.company_folder,
                "company_name": pair.company_name,
                "ticker": pair.ticker,
                "fiscal_year": pair.fiscal_year,
                "fiscal_quarter": pair.fiscal_quarter,
                "call_date": pair.call_date,
                "qa_alignment_exchange_count_total": len(exchanges),
                "qa_alignment_first_question_words": first_exchange["question_words"],
                "qa_alignment_first_answer_words": first_exchange["answer_words"],
                "qa_alignment_first_answer_to_question_ratio": first_exchange["answer_to_question_word_ratio"],
                "qa_alignment_first_cosine": first_exchange["question_answer_cosine"],
                "qa_alignment_first_divergence": first_exchange["question_answer_divergence"],
                "qa_alignment_first_three_exchange_count": first_three["exchange_count"],
                "qa_alignment_first_three_avg_cosine": first_three["avg_cosine"],
                "qa_alignment_first_three_min_cosine": first_three["min_cosine"],
                "qa_alignment_first_three_max_cosine": first_three["max_cosine"],
                "qa_alignment_first_three_avg_divergence": first_three["avg_divergence"],
                "qa_alignment_first_three_avg_answer_to_question_ratio": first_three["avg_answer_to_question_ratio"],
                "qa_alignment_first_three_long_answer_low_alignment_count": first_three["long_answer_low_alignment_count"],
                "qa_alignment_full_avg_cosine": full_window["avg_cosine"],
                "qa_alignment_full_min_cosine": full_window["min_cosine"],
                "qa_alignment_full_max_cosine": full_window["max_cosine"],
                "qa_alignment_full_avg_divergence": full_window["avg_divergence"],
                "qa_alignment_full_avg_answer_to_question_ratio": full_window["avg_answer_to_question_ratio"],
                "qa_alignment_full_long_answer_low_alignment_count": full_window["long_answer_low_alignment_count"],
            }
        )

    return rows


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
