#!/usr/bin/env python3
"""Build prepared-remarks vs Q&A divergence features for each call."""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / ".vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

import nltk
from nltk import pos_tag
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from extract_basic_text_features import clean_text, iter_section_pairs


OUTPUT_DIR = ROOT / "outputs" / "text_features" / "layers"
OUTPUT_PATH = OUTPUT_DIR / "06_section_divergence_features.csv"
WORD_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9']+\b")
NLTK_DATA_DIR = VENDOR / "nltk_data"

if NLTK_DATA_DIR.exists():
    nltk.data.path.insert(0, str(NLTK_DATA_DIR))

LEMMATIZER = WordNetLemmatizer()
STOPWORDS = {
    "operator", "question", "answer", "session", "fiscal", "quarter", "year",
    "earnings", "conference", "call", "transcript", "good", "morning", "afternoon",
    "thank", "thanks", "please", "yeah", "look", "looking", "okay", "great",
}


def treebank_to_wordnet(tag: str) -> str:
    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("N"):
        return wordnet.NOUN
    if tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def normalize_tokens(text: str) -> list[str]:
    raw_tokens = [token.lower() for token in WORD_RE.findall(text)]
    tagged = pos_tag(raw_tokens)
    tokens: list[str] = []
    for token, tag in tagged:
        lemma = LEMMATIZER.lemmatize(token, treebank_to_wordnet(tag))
        if len(lemma) <= 2 or lemma in STOPWORDS:
            continue
        tokens.append(lemma)
    return tokens


def safe_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return round(numerator / denominator, 6)


def cosine_pair(prepared_text: str, qa_text: str) -> float:
    vectorizer = TfidfVectorizer(
        min_df=1,
        max_df=1.0,
        ngram_range=(1, 2),
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9']+\b",
    )
    matrix = vectorizer.fit_transform([prepared_text, qa_text])
    return round(float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0]), 6)


def build_rows() -> list[dict[str, str | int | float]]:
    rows: list[dict[str, str | int | float]] = []
    for index, pair in enumerate(iter_section_pairs(), start=1):
        prepared_raw = pair.prepared_path.read_text(encoding="utf-8")
        qa_raw = pair.qa_path.read_text(encoding="utf-8")

        prepared_clean = clean_text(prepared_raw, "prepared_remarks")
        qa_clean = clean_text(qa_raw, "qa")

        prepared_tokens = normalize_tokens(prepared_clean)
        qa_tokens = normalize_tokens(qa_clean)

        prepared_set = set(prepared_tokens)
        qa_set = set(qa_tokens)
        shared = prepared_set & qa_set
        union = prepared_set | qa_set
        cosine_sim = cosine_pair(prepared_clean, qa_clean)

        rows.append(
            {
                "company_folder": pair.company_folder,
                "company_name": pair.company_name,
                "ticker": pair.ticker,
                "fiscal_year": pair.fiscal_year,
                "fiscal_quarter": pair.fiscal_quarter,
                "call_date": pair.call_date,
                "prepared_unique_token_count": len(prepared_set),
                "qa_unique_token_count": len(qa_set),
                "shared_unique_token_count": len(shared),
                "union_unique_token_count": len(union),
                "section_jaccard_similarity": safe_ratio(len(shared), len(union)),
                "section_overlap_prepared_share": safe_ratio(len(shared), len(prepared_set)),
                "section_overlap_qa_share": safe_ratio(len(shared), len(qa_set)),
                "section_unique_prepared_share": safe_ratio(len(prepared_set - qa_set), len(prepared_set)),
                "section_unique_qa_share": safe_ratio(len(qa_set - prepared_set), len(qa_set)),
                "section_cosine_similarity": cosine_sim,
                "section_cosine_divergence": round(1.0 - cosine_sim, 6),
            }
        )

        if index % 25 == 0:
            print(f"Processed {index} divergence rows...", flush=True)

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
