#!/usr/bin/env python3
"""Extract text from saved transcript PDFs and split prepared remarks vs Q&A."""

from __future__ import annotations

import argparse
import csv
import re
import sys
import unicodedata
from pathlib import Path
from typing import Iterable, Optional

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / ".vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

from pypdf import PdfReader


TRANSCRIPTS_ROOT = ROOT / "data" / "transcripts"

ACTUAL_QA_PATTERNS = [
    r"\bQuestion-and-Answer Session\b",
    r"\bOperator,\s*may we have the first question\b",
    r"\bWe will go ahead and take our first question\b",
    r"\bOur first question comes from\b",
    r"\bYour first question comes from\b",
    r"\bFirst question comes from\b",
]

INTRO_ONLY_PATTERNS = [
    r"\bA question-and-answer session will follow the formal presentation\b",
    r"\bAfter that,\s*we['’]ll open the call to questions from analysts\b",
]

MIN_FULL_TRANSCRIPT_PAGES = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=["AAPL", "MSFT"],
        help="Ticker folders to process, e.g. AAPL MSFT",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be written without creating files.",
    )
    parser.add_argument(
        "--write-audit",
        action="store_true",
        help="Write a transcript_split_audit.csv file in each company folder.",
    )
    return parser.parse_args()


def company_folder_for_ticker(ticker: str) -> Optional[Path]:
    matches = sorted(TRANSCRIPTS_ROOT.glob(f"{ticker.upper()}_*"))
    return matches[0] if matches else None


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r", "\n")
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl")
    text = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_text(pdf_path: Path) -> tuple[str, int]:
    reader = PdfReader(str(pdf_path))
    text_parts = []
    for page in reader.pages:
        text_parts.append(page.extract_text() or "")
    text = normalize_text("\n".join(text_parts))
    return text, len(reader.pages)


def find_qa_start(text: str) -> Optional[int]:
    # Some transcripts, especially Tesla, begin Q&A quite early in the document.
    # Keep a small floor so we don't split on the title block, but don't force the
    # marker too deep into the text.
    min_offset = max(int(len(text) * 0.05), 300)
    candidates: list[int] = []
    for pattern in ACTUAL_QA_PATTERNS:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            if match.start() >= min_offset:
                candidates.append(match.start())
    if candidates:
        return min(candidates)
    # Netflix often starts directly with submitted analyst questions very early in
    # the transcript, so fall back to the earliest real marker after a small title
    # block instead of requiring the general minimum offset above.
    for pattern in ACTUAL_QA_PATTERNS:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match and match.start() >= 120:
            return match.start()
    return None


def split_sections(text: str) -> tuple[str, str]:
    qa_start = find_qa_start(text)
    if qa_start is None:
        return text.strip(), ""
    prepared = text[:qa_start].strip()
    qa = text[qa_start:].strip()
    return prepared, qa


def write_text(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def classify_pdf(raw_text: str, page_count: int, has_qa: bool) -> str:
    if page_count < MIN_FULL_TRANSCRIPT_PAGES:
        if any(re.search(pattern, raw_text, flags=re.IGNORECASE) for pattern in INTRO_ONLY_PATTERNS):
            return "incomplete_pdf_capture"
        if not has_qa:
            return "short_pdf_no_qa"
    if not has_qa:
        return "no_qa_marker_found"
    return "split"


def process_pdf(pdf_path: Path, dry_run: bool) -> dict[str, str | int]:
    raw_text, page_count = extract_pdf_text(pdf_path)
    prepared, qa = split_sections(raw_text)

    stem = pdf_path.stem.replace("_raw_transcript", "")
    raw_txt = pdf_path.with_name(f"{stem}_raw_transcript.txt")
    prepared_txt = pdf_path.with_name(f"{stem}_prepared_remarks.txt")
    qa_txt = pdf_path.with_name(f"{stem}_qa.txt")

    status = classify_pdf(raw_text, page_count, bool(qa))
    print(f"{pdf_path.name}: {status}")

    if not dry_run and status == "split":
        write_text(raw_txt, raw_text)
        write_text(prepared_txt, prepared)
        write_text(qa_txt, qa)

    return {
        "file_name": pdf_path.name,
        "pages": page_count,
        "status": status,
        "prepared_chars": len(prepared),
        "qa_chars": len(qa),
    }


def write_audit(company_folder: Path, rows: list[dict[str, str | int]]) -> None:
    audit_path = company_folder / "transcript_split_audit.csv"
    with audit_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["file_name", "pages", "status", "prepared_chars", "qa_chars"],
        )
        writer.writeheader()
        writer.writerows(rows)


def iter_target_pdfs(company_folder: Path) -> Iterable[Path]:
    for pdf_path in sorted(company_folder.rglob("*_raw_transcript.pdf")):
        yield pdf_path


def main() -> None:
    args = parse_args()

    for ticker in args.tickers:
        company_folder = company_folder_for_ticker(ticker)
        if company_folder is None:
            print(f"Skipping {ticker}: folder not found.")
            continue

        print(f"\nProcessing {ticker} in {company_folder.relative_to(ROOT)}")
        audit_rows = []
        for pdf_path in iter_target_pdfs(company_folder):
            audit_rows.append(process_pdf(pdf_path, args.dry_run))
        if args.write_audit:
            write_audit(company_folder, audit_rows)


if __name__ == "__main__":
    main()
