#!/usr/bin/env python3
"""Extract transcript-based guidance direction features from prepared remarks."""

from __future__ import annotations

import csv
import re
from pathlib import Path

from extract_basic_text_features import clean_text, iter_section_pairs


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs" / "text_features" / "layers"
OUTPUT_PATH = OUTPUT_DIR / "09_guidance_features.csv"

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

RAISED_PATTERNS = [
    re.compile(r"\b(raising|raised|raise)\b[^.]{0,80}\b(guidance|outlook|forecast)\b", re.I),
    re.compile(r"\b(guidance|outlook|forecast)\b[^.]{0,60}\b(raising|raised|raise)\b", re.I),
    re.compile(r"\bnow expect\b[^.]{0,120}\b(up from|higher than|above|versus|vs\.?|previously|prior|guided)\b", re.I),
]

LOWERED_PATTERNS = [
    re.compile(r"\b(lowering|lowered|reduce|reduced|cut|cuts)\b[^.]{0,80}\b(guidance|outlook|forecast)\b", re.I),
    re.compile(r"\b(guidance|outlook|forecast)\b[^.]{0,60}\b(lowering|lowered|reduce|reduced|cut|cuts)\b", re.I),
    re.compile(r"\bnow expect\b[^.]{0,120}\b(lower than|below|down from|versus|vs\.?|previously|prior|guided)\b", re.I),
]

MAINTAINED_PATTERNS = [
    re.compile(r"\b(maintaining|maintained|maintain|reaffirm|reaffirming|reiterat(?:e|ed|ing)|unchanged)\b[^.]{0,90}\b(guidance|outlook|forecast)\b", re.I),
    re.compile(r"\bunchanged from (our )?(prior )?guidance\b", re.I),
    re.compile(r"\breaffirm (our )?(full year|fiscal year|annual)?[^.]{0,60}\b(guidance|outlook|forecast)\b", re.I),
]

PROVIDED_PATTERNS = [
    re.compile(r"\b(guidance|outlook|forecast)\b", re.I),
    re.compile(r"\bwe expect\b[^.]{0,180}\b(revenue|margin|eps|earnings|cash flow|operating margin|tax rate|capex|growth|arr|bookings|sales)\b", re.I),
]

IGNORE_SENTENCE_PATTERNS = [
    re.compile(r"forward-looking statements", re.I),
    re.compile(r"guidance range we provided", re.I),
    re.compile(r"at the (high|midpoint|low) end of (our )?guidance range", re.I),
    re.compile(r"raise your question", re.I),
    re.compile(r"raised .* corporate bonds", re.I),
    re.compile(r"raised .* cash", re.I),
]


def split_sentences(text: str) -> list[str]:
    return [segment.strip() for segment in SENTENCE_SPLIT_RE.split(text) if segment.strip()]


def classify_guidance(text: str) -> tuple[str, str, str]:
    cleaned = clean_text(text, "prepared_remarks")
    sentences = [
        sentence
        for sentence in split_sentences(cleaned)
        if not any(pattern.search(sentence) for pattern in IGNORE_SENTENCE_PATTERNS)
    ]
    corpus = " ".join(sentences)

    for pattern in RAISED_PATTERNS:
        match = pattern.search(corpus)
        if match:
            snippet = corpus[max(0, match.start() - 120) : match.end() + 200].strip()
            return "Raised", "high", snippet

    for pattern in LOWERED_PATTERNS:
        match = pattern.search(corpus)
        if match:
            snippet = corpus[max(0, match.start() - 120) : match.end() + 200].strip()
            return "Lowered", "high", snippet

    for sentence in sentences:
        for pattern in MAINTAINED_PATTERNS:
            if pattern.search(sentence):
                return "Maintained", "medium", sentence[:360]

    for sentence in sentences:
        for pattern in PROVIDED_PATTERNS:
            if pattern.search(sentence):
                return "Provided", "low", sentence[:360]

    return "Unclear", "low", ""


def build_rows() -> list[dict[str, str | int]]:
    rows: list[dict[str, str | int]] = []
    for pair in iter_section_pairs():
        prepared_raw = pair.prepared_path.read_text(encoding="utf-8", errors="ignore")
        direction, confidence, evidence = classify_guidance(prepared_raw)
        rows.append(
            {
                "company_folder": pair.company_folder,
                "company_name": pair.company_name,
                "ticker": pair.ticker,
                "fiscal_year": pair.fiscal_year,
                "fiscal_quarter": pair.fiscal_quarter,
                "call_date": pair.call_date,
                "guidance_direction_transcript": direction,
                "guidance_confidence_transcript": confidence,
                "guidance_evidence_transcript": evidence,
                "guidance_known_flag": 0 if direction == "Unclear" else 1,
                "guidance_explicit_direction_flag": 1 if direction in {"Raised", "Lowered", "Maintained"} else 0,
                "guidance_raised_flag": 1 if direction == "Raised" else 0,
                "guidance_lowered_flag": 1 if direction == "Lowered" else 0,
                "guidance_maintained_flag": 1 if direction == "Maintained" else 0,
                "guidance_provided_flag": 1 if direction == "Provided" else 0,
            }
        )
    return rows


def write_csv(rows: list[dict[str, str | int]]) -> None:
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
