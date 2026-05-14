#!/usr/bin/env python3
"""Build early Q&A exchange features from the first analyst questions and management answers."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / ".vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from extract_basic_text_features import clean_text, iter_section_pairs
from extract_qa_structure_features import extract_management_speakers, extract_speaker_blocks
from extract_sentiment_features import count_words, score_text

OUTPUT_DIR = ROOT / "outputs" / "text_features" / "layers"
OUTPUT_PATH = OUTPUT_DIR / "07_early_qa_features.csv"


def safe_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return round(numerator / denominator, 6)


def collapse_blocks(blocks: list[dict[str, str]]) -> str:
    cleaned = [clean_text(block["text"], "qa") for block in blocks if block.get("text")]
    return " ".join(text for text in cleaned if text).strip()


def build_exchanges(
    qa_blocks: list[dict[str, str]],
    management_speakers: set[str],
) -> list[dict[str, str]]:
    exchanges: list[dict[str, str]] = []
    current_question: dict[str, str] | None = None
    current_answer_blocks: list[dict[str, str]] = []

    def flush_exchange() -> None:
        nonlocal current_question, current_answer_blocks
        if current_question is None:
            return
        answer_text = collapse_blocks(current_answer_blocks)
        exchanges.append(
            {
                "analyst": current_question["speaker"],
                "question_text": clean_text(current_question["text"], "qa"),
                "answer_text": answer_text,
            }
        )
        current_question = None
        current_answer_blocks = []

    for block in qa_blocks:
        speaker = block["speaker"]
        if speaker.lower() == "operator":
            continue
        if speaker in management_speakers:
            if current_question is not None:
                current_answer_blocks.append(block)
            continue

        flush_exchange()
        current_question = block

    flush_exchange()
    return exchanges


def aggregate_exchange_window(
    exchanges: list[dict[str, str]],
    count: int,
    analyzer: SentimentIntensityAnalyzer,
) -> dict[str, int | float]:
    window = exchanges[:count]
    question_text = " ".join(exchange["question_text"] for exchange in window if exchange["question_text"]).strip()
    answer_text = " ".join(exchange["answer_text"] for exchange in window if exchange["answer_text"]).strip()
    question_words = count_words(question_text)
    answer_words = count_words(answer_text)
    dialogue_words = question_words + answer_words
    question_marks = question_text.count("?")
    answer_question_marks = answer_text.count("?")
    question_compound = float(score_text(analyzer, question_text)["compound"]) if question_text else 0.0
    answer_compound = float(score_text(analyzer, answer_text)["compound"]) if answer_text else 0.0

    return {
        "exchange_count": len(window),
        "question_words": question_words,
        "answer_words": answer_words,
        "question_marks": question_marks,
        "answer_question_marks": answer_question_marks,
        "question_compound": round(question_compound, 6),
        "answer_compound": round(answer_compound, 6),
        "answer_minus_question_compound": round(answer_compound - question_compound, 6),
        "analyst_word_share": safe_ratio(question_words, dialogue_words),
        "management_word_share": safe_ratio(answer_words, dialogue_words),
    }


def build_rows() -> list[dict[str, str | int | float]]:
    analyzer = SentimentIntensityAnalyzer()
    rows: list[dict[str, str | int | float]] = []

    for pair in iter_section_pairs():
        prepared_raw = pair.prepared_path.read_text(encoding="utf-8")
        qa_raw = pair.qa_path.read_text(encoding="utf-8")

        management_speakers = extract_management_speakers(prepared_raw)
        qa_blocks = extract_speaker_blocks(qa_raw)
        exchanges = build_exchanges(qa_blocks, management_speakers)
        first_exchange = aggregate_exchange_window(exchanges, 1, analyzer)
        first_three = aggregate_exchange_window(exchanges, 3, analyzer)

        rows.append(
            {
                "company_folder": pair.company_folder,
                "company_name": pair.company_name,
                "ticker": pair.ticker,
                "fiscal_year": pair.fiscal_year,
                "fiscal_quarter": pair.fiscal_quarter,
                "call_date": pair.call_date,
                "early_qa_exchange_count_total": len(exchanges),
                "early_qa_first_exchange_count": first_exchange["exchange_count"],
                "early_qa_first_question_words": first_exchange["question_words"],
                "early_qa_first_answer_words": first_exchange["answer_words"],
                "early_qa_first_question_marks": first_exchange["question_marks"],
                "early_qa_first_answer_question_marks": first_exchange["answer_question_marks"],
                "early_qa_first_question_compound": first_exchange["question_compound"],
                "early_qa_first_answer_compound": first_exchange["answer_compound"],
                "early_qa_first_answer_minus_question_compound": first_exchange["answer_minus_question_compound"],
                "early_qa_first_analyst_word_share": first_exchange["analyst_word_share"],
                "early_qa_first_management_word_share": first_exchange["management_word_share"],
                "early_qa_first_three_exchange_count": first_three["exchange_count"],
                "early_qa_first_three_question_words": first_three["question_words"],
                "early_qa_first_three_answer_words": first_three["answer_words"],
                "early_qa_first_three_question_marks": first_three["question_marks"],
                "early_qa_first_three_answer_question_marks": first_three["answer_question_marks"],
                "early_qa_first_three_question_compound": first_three["question_compound"],
                "early_qa_first_three_answer_compound": first_three["answer_compound"],
                "early_qa_first_three_answer_minus_question_compound": first_three["answer_minus_question_compound"],
                "early_qa_first_three_analyst_word_share": first_three["analyst_word_share"],
                "early_qa_first_three_management_word_share": first_three["management_word_share"],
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
