#!/usr/bin/env python3
"""Build richer Q&A structure features from transcript speaker patterns."""

from __future__ import annotations

import csv
import re
import statistics
from collections import Counter
from pathlib import Path

from extract_basic_text_features import (
    NOISE_PATTERNS,
    PAGE_RE,
    TIMESTAMP_RE,
    URL_RE,
    WHITESPACE_RE,
    WORD_RE,
    clean_text,
    iter_section_pairs,
)


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs" / "text_features" / "layers"
OUTPUT_PATH = OUTPUT_DIR / "05_qa_structure_features.csv"

SPEAKER_LINE_RE = re.compile(r"^[A-Z][A-Za-z.'’\-]+(?:\s+[A-Z][A-Za-z.'’\-]+){0,4}$")
OPERATOR_PROMPT_RE = re.compile(
    r"(our first question|our next question|next question|comes from|go to .* with|take our .* question from)",
    re.I,
)
ANALYST_FIRM_RE = re.compile(
    r"(?:from|is)\s+([A-Z][A-Za-z.'’\-]+(?:\s+[A-Z][A-Za-z.'’\-]+){0,4})\s+(?:with|from)\s+([A-Z][A-Za-z0-9&.'’\- ]+)",
    re.I,
)


def clean_line(line: str) -> str:
    text = URL_RE.sub(" ", line)
    text = TIMESTAMP_RE.sub(" ", text)
    text = PAGE_RE.sub(" ", text)
    for pattern in NOISE_PATTERNS:
        text = re.sub(pattern, " ", text, flags=re.I)
    text = WHITESPACE_RE.sub(" ", text)
    return text.strip()


def is_speaker_line(line: str) -> bool:
    line = clean_line(line)
    if not line or len(line) > 60:
        return False
    if line.lower() in {"question-and-answer session", "operator"}:
        return True
    return bool(SPEAKER_LINE_RE.match(line))


def extract_speaker_blocks(raw_text: str) -> list[dict[str, str]]:
    blocks: list[dict[str, str]] = []
    current_speaker: str | None = None
    current_lines: list[str] = []

    for raw_line in raw_text.splitlines():
        line = clean_line(raw_line)
        if not line:
            continue
        if is_speaker_line(line):
            if current_speaker and current_lines:
                blocks.append({"speaker": current_speaker, "text": " ".join(current_lines).strip()})
            current_speaker = line
            current_lines = []
            continue
        if current_speaker is None:
            continue
        current_lines.append(line)

    if current_speaker and current_lines:
        blocks.append({"speaker": current_speaker, "text": " ".join(current_lines).strip()})

    return blocks


def extract_management_speakers(prepared_raw: str) -> set[str]:
    blocks = extract_speaker_blocks(prepared_raw)
    speakers = {
        block["speaker"]
        for block in blocks
        if block["speaker"].lower() not in {"operator", "question-and-answer session"}
    }
    return speakers


def count_words(text: str) -> int:
    return len(WORD_RE.findall(text))


def safe_mean(values: list[int]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / len(values), 6)


def safe_median(values: list[int]) -> float:
    if not values:
        return 0.0
    return round(float(statistics.median(values)), 6)


def safe_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return round(numerator / denominator, 6)


def hhi_from_counts(counts: Counter[str]) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return round(sum((count / total) ** 2 for count in counts.values()), 6)


def build_rows() -> list[dict[str, str | int | float]]:
    rows: list[dict[str, str | int | float]] = []

    for pair in iter_section_pairs():
        prepared_raw = pair.prepared_path.read_text(encoding="utf-8")
        qa_raw = pair.qa_path.read_text(encoding="utf-8")

        management_speakers = extract_management_speakers(prepared_raw)
        qa_blocks = extract_speaker_blocks(qa_raw)

        analyst_word_counts: list[int] = []
        management_word_counts: list[int] = []
        analyst_question_marks: list[int] = []
        analyst_names: list[str] = []
        analyst_block_counts: Counter[str] = Counter()
        operator_prompt_count = 0

        for block in qa_blocks:
            speaker = block["speaker"]
            text = clean_text(block["text"], "qa")
            words = count_words(text)
            question_marks = text.count("?")

            if speaker.lower() == "operator":
                if OPERATOR_PROMPT_RE.search(text):
                    operator_prompt_count += 1
                    match = ANALYST_FIRM_RE.search(text)
                    if match:
                        analyst_names.append(match.group(1).strip())
                continue

            if speaker in management_speakers:
                management_word_counts.append(words)
            else:
                analyst_word_counts.append(words)
                analyst_question_marks.append(question_marks)
                analyst_names.append(speaker)
                analyst_block_counts[speaker] += 1

        unique_analysts = sorted({name for name in analyst_names if name.lower() != "operator"})
        analyst_total_words = sum(analyst_word_counts)
        management_total_words = sum(management_word_counts)
        total_dialogue_words = analyst_total_words + management_total_words

        rows.append(
            {
                "company_folder": pair.company_folder,
                "company_name": pair.company_name,
                "ticker": pair.ticker,
                "fiscal_year": pair.fiscal_year,
                "fiscal_quarter": pair.fiscal_quarter,
                "call_date": pair.call_date,
                "qa_unique_analyst_count": len(unique_analysts),
                "qa_operator_prompt_count": operator_prompt_count,
                "qa_analyst_block_count": len(analyst_word_counts),
                "qa_management_block_count": len(management_word_counts),
                "qa_analyst_total_words": analyst_total_words,
                "qa_management_total_words": management_total_words,
                "qa_avg_question_words": safe_mean(analyst_word_counts),
                "qa_median_question_words": safe_median(analyst_word_counts),
                "qa_max_question_words": max(analyst_word_counts) if analyst_word_counts else 0,
                "qa_avg_answer_words": safe_mean(management_word_counts),
                "qa_median_answer_words": safe_median(management_word_counts),
                "qa_max_answer_words": max(management_word_counts) if management_word_counts else 0,
                "qa_avg_question_marks_per_question": safe_mean(analyst_question_marks),
                "qa_total_question_marks_in_questions": sum(analyst_question_marks),
                "qa_analyst_to_management_word_ratio": safe_ratio(analyst_total_words, management_total_words),
                "qa_management_to_analyst_word_ratio": safe_ratio(management_total_words, analyst_total_words),
                "qa_analyst_share_of_dialogue_words": safe_ratio(analyst_total_words, total_dialogue_words),
                "qa_management_share_of_dialogue_words": safe_ratio(management_total_words, total_dialogue_words),
                "qa_analyst_concentration_hhi": hhi_from_counts(analyst_block_counts),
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
