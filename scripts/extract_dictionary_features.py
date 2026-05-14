#!/usr/bin/env python3
"""Build interpretable dictionary-style language features from transcript sections."""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / ".vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

import nltk
from nltk import pos_tag
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer

from extract_basic_text_features import clean_text, iter_section_pairs


OUTPUT_DIR = ROOT / "outputs" / "text_features" / "layers"
OUTPUT_PATH = OUTPUT_DIR / "04_dictionary_features.csv"
WORD_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9']+\b")
NLTK_DATA_DIR = VENDOR / "nltk_data"

if NLTK_DATA_DIR.exists():
    nltk.data.path.insert(0, str(NLTK_DATA_DIR))

LEMMATIZER = WordNetLemmatizer()

DICTIONARIES = {
    "uncertainty": {
        "uncertain", "uncertainty", "risk", "volatile", "volatility", "challenge",
        "pressure", "cautious", "headwind", "constraint", "softness", "difficult",
        "unknown", "complex", "variability", "sensitive",
    },
    "forward_looking": {
        "expect", "outlook", "guidance", "forecast", "anticipate", "plan", "target",
        "believe", "confidence", "confident", "future", "pipeline", "opportunity",
        "momentum", "visibility", "roadmap",
    },
    "demand": {
        "demand", "customer", "consumer", "order", "booking", "book", "backlog",
        "purchase", "adoption", "consumption", "traffic", "usage", "seat", "subscriber",
    },
    "supply": {
        "supply", "inventory", "capacity", "manufacturing", "production", "shipment",
        "shipping", "logistic", "fulfillment", "leadtime", "component", "fab", "foundry",
    },
    "profitability": {
        "margin", "profit", "profitability", "cost", "expense", "opex", "pricing",
        "efficiency", "leverage", "cashflow", "cash", "gross", "operating",
    },
    "ai_innovation": {
        "ai", "artificial", "intelligence", "model", "copilot", "agent", "automation",
        "gpu", "inference", "training", "platform", "innovation", "technology", "software",
    },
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
    normalized = [
        LEMMATIZER.lemmatize(token, treebank_to_wordnet(tag))
        for token, tag in tagged
        if len(token) > 2
    ]
    return normalized


def dictionary_counts(tokens: list[str]) -> dict[str, int]:
    counts = {}
    token_counts = Counter(tokens)
    for name, terms in DICTIONARIES.items():
        counts[name] = sum(token_counts[term] for term in terms)
    return counts


def safe_share(count: int, total: int) -> float:
    if total == 0:
        return 0.0
    return round(count / total, 6)


def build_rows() -> list[dict[str, str | int | float]]:
    rows: list[dict[str, str | int | float]] = []

    for index, pair in enumerate(iter_section_pairs(), start=1):
        prepared_raw = pair.prepared_path.read_text(encoding="utf-8")
        qa_raw = pair.qa_path.read_text(encoding="utf-8")

        prepared_clean = clean_text(prepared_raw, "prepared_remarks")
        qa_clean = clean_text(qa_raw, "qa")

        prepared_tokens = normalize_tokens(prepared_clean)
        qa_tokens = normalize_tokens(qa_clean)
        total_tokens = prepared_tokens + qa_tokens

        prepared_counts = dictionary_counts(prepared_tokens)
        qa_counts = dictionary_counts(qa_tokens)
        total_counts = dictionary_counts(total_tokens)

        row: dict[str, str | int | float] = {
            "company_folder": pair.company_folder,
            "company_name": pair.company_name,
            "ticker": pair.ticker,
            "fiscal_year": pair.fiscal_year,
            "fiscal_quarter": pair.fiscal_quarter,
            "call_date": pair.call_date,
            "prepared_dictionary_token_count": len(prepared_tokens),
            "qa_dictionary_token_count": len(qa_tokens),
            "total_dictionary_token_count": len(total_tokens),
        }

        for name in DICTIONARIES:
            p_count = prepared_counts[name]
            q_count = qa_counts[name]
            t_count = total_counts[name]
            p_share = safe_share(p_count, len(prepared_tokens))
            q_share = safe_share(q_count, len(qa_tokens))
            t_share = safe_share(t_count, len(total_tokens))

            row[f"prepared_{name}_count"] = p_count
            row[f"qa_{name}_count"] = q_count
            row[f"total_{name}_count"] = t_count
            row[f"prepared_{name}_share"] = p_share
            row[f"qa_{name}_share"] = q_share
            row[f"total_{name}_share"] = t_share
            row[f"qa_minus_prepared_{name}_share"] = round(q_share - p_share, 6)

        rows.append(row)

        if index % 25 == 0:
            print(f"Processed {index} transcript rows...", flush=True)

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
