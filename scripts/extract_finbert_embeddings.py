#!/usr/bin/env python3
"""Extract Q&A FinBERT embeddings as an optional secondary experiment."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / ".vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

import run_qa_tfidf_event_models as event_models


INPUT_PATH = ROOT / "outputs" / "modeling_dataset_v11.csv"
OUTPUT_DIR = ROOT / "outputs" / "finbert_embeddings"
FEATURE_PATH = OUTPUT_DIR / "finbert_qa_embeddings.csv"
MERGED_PATH = ROOT / "outputs" / "modeling_dataset_v12.csv"
MODEL_NAME = "ProsusAI/finbert"
LOCAL_MODEL_PATH = Path("/Users/alcheaito/.cache/huggingface/hub/models--ProsusAI--finbert/snapshots/4556d13015211d73dccd3fdd39d39232506f3e43")
CHUNK_WORDS = 180
CHECKPOINT_EVERY = 25


def chunk_text(text: str, words_per_chunk: int = CHUNK_WORDS) -> list[str]:
    words = text.split()
    if not words:
        return []
    return [" ".join(words[i:i + words_per_chunk]) for i in range(0, len(words), words_per_chunk)]


def load_text(path_value: str) -> str:
    path = ROOT / str(path_value)
    return event_models.clean_text(path.read_text(encoding="utf-8"), "qa")


def build_model():
    model_source = LOCAL_MODEL_PATH if LOCAL_MODEL_PATH.exists() else MODEL_NAME
    tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=True)
    model = AutoModel.from_pretrained(model_source, local_files_only=True)
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device


@torch.no_grad()
def embed_chunk(tokenizer, model, device, text: str) -> tuple[np.ndarray, int]:
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True,
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}
    output = model(**encoded)
    hidden = output.last_hidden_state[0]
    mask = encoded["attention_mask"][0].bool()
    hidden = hidden[mask]
    if hidden.shape[0] <= 2:
        pooled = hidden.mean(dim=0)
        token_count = int(hidden.shape[0])
    else:
        pooled = hidden[1:-1].mean(dim=0)
        token_count = int(hidden.shape[0] - 2)
    return pooled.detach().cpu().numpy().astype(np.float32), token_count


def embed_text(tokenizer, model, device, text: str) -> tuple[np.ndarray, int]:
    chunks = chunk_text(text)
    if not chunks:
        return np.full((768,), np.nan, dtype=np.float32), 0
    vectors = []
    weights = []
    for chunk in chunks:
        vec, token_count = embed_chunk(tokenizer, model, device, chunk)
        if token_count <= 0:
            continue
        vectors.append(vec)
        weights.append(token_count)
    if not vectors:
        return np.full((768,), np.nan, dtype=np.float32), 0
    stacked = np.vstack(vectors)
    weights_arr = np.array(weights, dtype=np.float32)
    averaged = np.average(stacked, axis=0, weights=weights_arr)
    return averaged.astype(np.float32), len(vectors)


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
        existing = {row["Observation ID"]: row.to_dict() for _, row in existing_df.iterrows()}

    tokenizer, model, device = build_model()
    print(f"Device set to use {device}", flush=True)

    feature_rows: list[dict[str, object]] = list(existing.values())
    seen = set(existing)

    for _, row in df.iterrows():
        obs_id = row["Observation ID"]
        if obs_id in seen:
            continue

        qa_text = load_text(row["qa_path"])
        embedding, chunk_count = embed_text(tokenizer, model, device, qa_text)
        feature_row = {
            "Observation ID": obs_id,
            "qa_finbert_embedding_chunk_count": chunk_count,
        }
        for i, value in enumerate(embedding):
            feature_row[f"qa_finbert_emb_{i:03d}"] = float(value) if not math.isnan(float(value)) else math.nan
        feature_rows.append(feature_row)
        seen.add(obs_id)

        if len(seen) % CHECKPOINT_EVERY == 0:
            checkpoint(feature_rows, df)
            print(f"Checkpointed {len(seen)} rows", flush=True)

    checkpoint(feature_rows, df)
    print(f"Wrote {FEATURE_PATH}")
    print(f"Wrote {MERGED_PATH}")


if __name__ == "__main__":
    main()
