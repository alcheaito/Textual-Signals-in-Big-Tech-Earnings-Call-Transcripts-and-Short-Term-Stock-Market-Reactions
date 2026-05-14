#!/usr/bin/env python3
"""Extract section-level FinBERT sentiment features from prepared remarks and Q&A."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / ".vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

import run_qa_tfidf_event_models as event_models


INPUT_PATH = ROOT / "outputs" / "modeling_dataset_v10.csv"
OUTPUT_DIR = ROOT / "outputs" / "finbert"
FEATURE_PATH = OUTPUT_DIR / "finbert_features.csv"
MERGED_PATH = ROOT / "outputs" / "modeling_dataset_v11.csv"
MODEL_NAME = "ProsusAI/finbert"
CHUNK_WORDS = 180
CHECKPOINT_EVERY = 25


def chunk_text(text: str, words_per_chunk: int = CHUNK_WORDS) -> list[str]:
    words = text.split()
    if not words:
        return []
    return [" ".join(words[i:i + words_per_chunk]) for i in range(0, len(words), words_per_chunk)]


def weighted_average(rows: Iterable[dict[str, float]]) -> dict[str, float]:
    total_weight = 0.0
    accum = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
    for row in rows:
        weight = row["weight"]
        total_weight += weight
        accum["positive"] += row["positive"] * weight
        accum["negative"] += row["negative"] * weight
        accum["neutral"] += row["neutral"] * weight
    if total_weight == 0:
        return {k: math.nan for k in ["positive", "negative", "neutral", "compound"]}
    pos = accum["positive"] / total_weight
    neg = accum["negative"] / total_weight
    neu = accum["neutral"] / total_weight
    return {
        "positive": pos,
        "negative": neg,
        "neutral": neu,
        "compound": pos - neg,
    }


def build_classifier():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    device = 0 if torch.backends.mps.is_available() else -1
    return pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        top_k=None,
        truncation=True,
        max_length=512,
        device=device,
    )


def score_section(classifier, raw_text: str) -> dict[str, float]:
    cleaned = raw_text.strip()
    chunks = chunk_text(cleaned)
    if not chunks:
        return {
            "chunk_count": 0,
            "positive": math.nan,
            "negative": math.nan,
            "neutral": math.nan,
            "compound": math.nan,
        }

    predictions = classifier(chunks, batch_size=8)
    weighted_rows = []
    for chunk, pred in zip(chunks, predictions):
        by_label = {entry["label"].lower(): float(entry["score"]) for entry in pred}
        weighted_rows.append(
            {
                "weight": len(chunk.split()),
                "positive": by_label.get("positive", 0.0),
                "negative": by_label.get("negative", 0.0),
                "neutral": by_label.get("neutral", 0.0),
            }
        )
    averaged = weighted_average(weighted_rows)
    return {
        "chunk_count": len(chunks),
        "positive": averaged["positive"],
        "negative": averaged["negative"],
        "neutral": averaged["neutral"],
        "compound": averaged["compound"],
    }


def load_text(path_value: str, section: str) -> str:
    path = ROOT / str(path_value)
    return event_models.clean_text(path.read_text(encoding="utf-8"), section)


def checkpoint(feature_rows: list[dict[str, object]], merged_base: pd.DataFrame) -> None:
    feature_df = pd.DataFrame(feature_rows)
    feature_df.to_csv(FEATURE_PATH, index=False)
    merged = merged_base.merge(feature_df, on="Observation ID", how="left")
    merged.to_csv(MERGED_PATH, index=False)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT_PATH)
    existing = {}
    if FEATURE_PATH.exists():
        existing_df = pd.read_csv(FEATURE_PATH)
        existing = {row["Observation ID"]: row for _, row in existing_df.iterrows()}

    classifier = build_classifier()
    feature_rows: list[dict[str, object]] = list(existing.values())
    seen = set(existing)

    for idx, row in df.iterrows():
        obs_id = row["Observation ID"]
        if obs_id in seen:
            continue
        prepared_text = load_text(row["prepared_path"], "prepared")
        qa_text = load_text(row["qa_path"], "qa")
        prepared = score_section(classifier, prepared_text)
        qa = score_section(classifier, qa_text)

        feature_rows.append(
            {
                "Observation ID": obs_id,
                "prepared_finbert_positive": prepared["positive"],
                "prepared_finbert_negative": prepared["negative"],
                "prepared_finbert_neutral": prepared["neutral"],
                "prepared_finbert_compound": prepared["compound"],
                "prepared_finbert_chunk_count": prepared["chunk_count"],
                "qa_finbert_positive": qa["positive"],
                "qa_finbert_negative": qa["negative"],
                "qa_finbert_neutral": qa["neutral"],
                "qa_finbert_compound": qa["compound"],
                "qa_finbert_chunk_count": qa["chunk_count"],
                "qa_minus_prepared_finbert_compound": (
                    qa["compound"] - prepared["compound"]
                    if not math.isnan(qa["compound"]) and not math.isnan(prepared["compound"])
                    else math.nan
                ),
                "qa_minus_prepared_finbert_positive": (
                    qa["positive"] - prepared["positive"]
                    if not math.isnan(qa["positive"]) and not math.isnan(prepared["positive"])
                    else math.nan
                ),
                "qa_minus_prepared_finbert_negative": (
                    qa["negative"] - prepared["negative"]
                    if not math.isnan(qa["negative"]) and not math.isnan(prepared["negative"])
                    else math.nan
                ),
            }
        )
        seen.add(obs_id)

        if len(seen) % CHECKPOINT_EVERY == 0:
            checkpoint(feature_rows, df)
            print(f"Checkpointed {len(seen)} rows", flush=True)

    checkpoint(feature_rows, df)
    print(f"Wrote {FEATURE_PATH}")
    print(f"Wrote {MERGED_PATH}")


if __name__ == "__main__":
    main()
