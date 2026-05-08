#!/usr/bin/env python3
"""Build a first-pass text feature table from prepared remarks and Q&A files."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPTS_ROOT = ROOT / "data" / "transcripts"
OUTPUT_DIR = ROOT / "outputs" / "text_features"
OUTPUT_PATH = OUTPUT_DIR / "basic_text_features.csv"


SECTION_FILENAME_RE = re.compile(
    r"^(?P<ticker>[A-Z]+)-(?P<fiscal_year>\d{4})-Q(?P<fiscal_quarter>[1-4])_(?P<call_date>\d{4}-\d{2}-\d{2})_(?P<section>prepared_remarks|qa)\.txt$"
)

URL_RE = re.compile(r"https?://\S+")
TIMESTAMP_RE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{2},\s+\d{1,2}:\d{2}\s+[AP]M\b")
PAGE_RE = re.compile(r"\b\d{1,3}/\d{1,3}\b")
WHITESPACE_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"\b[\w']+\b")
SENTENCE_RE = re.compile(r"[.!?]+")
QUESTION_LINE_RE = re.compile(r"^(Q\s*-|Our first question|Our next question|Next question|Question-and-Answer Session)", re.I)
ANSWER_LINE_RE = re.compile(r"^(A\s*-|Operator$)", re.I)

NOISE_PATTERNS = [
    r"Read more current .* analysis and news",
    r"View all earnings call transcripts",
    r"Comments \(\d+\)",
    r"\bSort by\b",
    r"\bNewest\b",
    r"If you type a company or ETF ticker symbol.*",
]


@dataclass
class SectionPair:
    company_folder: str
    company_name: str
    ticker: str
    fiscal_year: int
    fiscal_quarter: int
    call_date: str
    prepared_path: Path
    qa_path: Path


def company_name_from_folder(folder: Path) -> str:
    name = folder.name.split("_", 1)[1]
    return name.replace("_", " ")


def trim_prepared_text(text: str) -> str:
    match = re.search(r"(?m)^Operator\s*$", text)
    if match:
        return text[match.start() :]
    return text


def trim_qa_text(text: str) -> str:
    for pattern in [
        r"(?m)^Question-and-Answer Session\s*$",
        r"(?m)^Q\s*-",
        r"(?m)^Our first question",
    ]:
        match = re.search(pattern, text, flags=re.I)
        if match:
            return text[match.start() :]
    return text


def clean_text(text: str, section: str) -> str:
    if section == "prepared_remarks":
        text = trim_prepared_text(text)
    elif section == "qa":
        text = trim_qa_text(text)

    text = URL_RE.sub(" ", text)
    text = TIMESTAMP_RE.sub(" ", text)
    text = PAGE_RE.sub(" ", text)
    for pattern in NOISE_PATTERNS:
        text = re.sub(pattern, " ", text, flags=re.I)
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = WHITESPACE_RE.sub(" ", text)
    return text.strip()


def count_words(text: str) -> int:
    return len(WORD_RE.findall(text))


def count_sentences(text: str) -> int:
    return len(SENTENCE_RE.findall(text))


def avg_word_length(text: str) -> float:
    words = WORD_RE.findall(text)
    if not words:
        return 0.0
    return round(sum(len(word) for word in words) / len(words), 4)


def line_based_turn_counts(text: str) -> tuple[int, int]:
    question_turns = 0
    answer_turns = 0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if QUESTION_LINE_RE.search(line):
            question_turns += 1
        elif ANSWER_LINE_RE.search(line):
            answer_turns += 1
    return question_turns, answer_turns


def iter_section_pairs() -> list[SectionPair]:
    pairs: dict[tuple[str, int, int, str], dict[str, Path]] = {}
    company_meta: dict[tuple[str, int, int, str], tuple[str, str]] = {}

    for path in sorted(TRANSCRIPTS_ROOT.rglob("*_prepared_remarks.txt")):
        match = SECTION_FILENAME_RE.match(path.name)
        if not match:
            continue
        key = (
            match.group("ticker"),
            int(match.group("fiscal_year")),
            int(match.group("fiscal_quarter")),
            match.group("call_date"),
        )
        pairs.setdefault(key, {})["prepared_remarks"] = path
        company_meta[key] = (path.parents[1].name, company_name_from_folder(path.parents[1]))

    for path in sorted(TRANSCRIPTS_ROOT.rglob("*_qa.txt")):
        match = SECTION_FILENAME_RE.match(path.name)
        if not match:
            continue
        key = (
            match.group("ticker"),
            int(match.group("fiscal_year")),
            int(match.group("fiscal_quarter")),
            match.group("call_date"),
        )
        pairs.setdefault(key, {})["qa"] = path
        company_meta[key] = (path.parents[1].name, company_name_from_folder(path.parents[1]))

    results: list[SectionPair] = []
    for key, section_map in sorted(pairs.items()):
        prepared_path = section_map.get("prepared_remarks")
        qa_path = section_map.get("qa")
        if prepared_path is None or qa_path is None:
            continue
        folder_name, company_name = company_meta[key]
        ticker, fiscal_year, fiscal_quarter, call_date = key
        results.append(
            SectionPair(
                company_folder=folder_name,
                company_name=company_name,
                ticker=ticker,
                fiscal_year=fiscal_year,
                fiscal_quarter=fiscal_quarter,
                call_date=call_date,
                prepared_path=prepared_path,
                qa_path=qa_path,
            )
        )
    return results


def build_rows() -> list[dict[str, str | int | float]]:
    rows: list[dict[str, str | int | float]] = []
    for pair in iter_section_pairs():
        prepared_raw = pair.prepared_path.read_text(encoding="utf-8")
        qa_raw = pair.qa_path.read_text(encoding="utf-8")

        prepared_clean = clean_text(prepared_raw, "prepared_remarks")
        qa_clean = clean_text(qa_raw, "qa")
        total_clean = f"{prepared_clean} {qa_clean}".strip()

        prepared_words = count_words(prepared_clean)
        qa_words = count_words(qa_clean)
        total_words = prepared_words + qa_words

        prepared_sentences = count_sentences(prepared_clean)
        qa_sentences = count_sentences(qa_clean)
        total_sentences = prepared_sentences + qa_sentences

        qa_question_turns, qa_answer_turns = line_based_turn_counts(qa_raw)

        rows.append(
            {
                "company_folder": pair.company_folder,
                "company_name": pair.company_name,
                "ticker": pair.ticker,
                "fiscal_year": pair.fiscal_year,
                "fiscal_quarter": pair.fiscal_quarter,
                "call_date": pair.call_date,
                "prepared_path": str(pair.prepared_path.relative_to(ROOT)),
                "qa_path": str(pair.qa_path.relative_to(ROOT)),
                "prepared_char_count": len(prepared_clean),
                "qa_char_count": len(qa_clean),
                "total_char_count": len(total_clean),
                "prepared_word_count": prepared_words,
                "qa_word_count": qa_words,
                "total_word_count": total_words,
                "prepared_sentence_count": prepared_sentences,
                "qa_sentence_count": qa_sentences,
                "total_sentence_count": total_sentences,
                "qa_share_of_words": round(qa_words / total_words, 6) if total_words else 0.0,
                "prepared_share_of_words": round(prepared_words / total_words, 6) if total_words else 0.0,
                "prepared_avg_word_length": avg_word_length(prepared_clean),
                "qa_avg_word_length": avg_word_length(qa_clean),
                "total_avg_word_length": avg_word_length(total_clean),
                "prepared_question_marks": prepared_clean.count("?"),
                "qa_question_marks": qa_clean.count("?"),
                "qa_question_turns": qa_question_turns,
                "qa_answer_turns": qa_answer_turns,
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
    print(f"Wrote {OUTPUT_PATH}")
    print(f"Rows: {len(rows)}")


if __name__ == "__main__":
    main()
