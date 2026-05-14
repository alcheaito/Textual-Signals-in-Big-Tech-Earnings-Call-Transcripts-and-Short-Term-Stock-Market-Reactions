#!/usr/bin/env python3
"""Tune the classification threshold for the current best FinBERT-enhanced model."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / ".vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline

import run_finbert_models as finbert_models
import run_qa_tfidf_event_models as event_models


OUTPUT_DIR = ROOT / "outputs" / "models" / "finbert_threshold_tuning_v1"
SUMMARY_PATH = OUTPUT_DIR / "finbert_threshold_tuning_summary.json"
REPORT_PATH = OUTPUT_DIR / "finbert_threshold_tuning_report.md"
PRED_PATH = OUTPUT_DIR / "finbert_threshold_tuning_predictions.csv"


def chronological_train_val_test_split(df: pd.DataFrame, test_fraction: float = 0.2, val_fraction_within_train: float = 0.2):
    n = len(df)
    test_start = math.floor(n * (1 - test_fraction))
    trainval = df.iloc[:test_start].copy()
    test_df = df.iloc[test_start:].copy()
    val_start = math.floor(len(trainval) * (1 - val_fraction_within_train))
    train_df = trainval.iloc[:val_start].copy()
    val_df = trainval.iloc[val_start:].copy()
    return train_df, val_df, test_df


def build_model() -> Pipeline:
    numeric_features, text_fields = finbert_models.spec_setup("numeric_plus_qa_tfidf_plus_guidance_highconf_plus_finbert")
    return Pipeline(
        steps=[
            ("preprocessor", event_models.make_preprocessor(numeric_features, text_fields)),
            ("model", LogisticRegression(max_iter=3000, random_state=42)),
        ]
    )


def evaluate(y_true: pd.Series, prob: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (prob >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
    }


def main() -> None:
    df = finbert_models.load_dataset()
    numeric_features, text_fields = finbert_models.spec_setup("numeric_plus_qa_tfidf_plus_guidance_highconf_plus_finbert")
    df = df.dropna(subset=[event_models.TARGET_CLASSIFICATION])
    train_df, val_df, test_df = chronological_train_val_test_split(df)

    X_train = train_df[[*numeric_features, *text_fields]]
    X_val = val_df[[*numeric_features, *text_fields]]
    X_test = test_df[[*numeric_features, *text_fields]]
    y_train = train_df[event_models.TARGET_CLASSIFICATION].astype(int)
    y_val = val_df[event_models.TARGET_CLASSIFICATION].astype(int)
    y_test = test_df[event_models.TARGET_CLASSIFICATION].astype(int)

    model = build_model()
    model.fit(X_train, y_train)

    val_prob = model.predict_proba(X_val)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]

    thresholds = np.arange(0.30, 0.71, 0.01)
    val_results = [evaluate(y_val, val_prob, threshold) for threshold in thresholds]
    best_val = max(val_results, key=lambda row: (row["accuracy"], row["balanced_accuracy"], row["f1"], -abs(row["threshold"] - 0.5)))

    default_test = evaluate(y_test, test_prob, 0.50)
    tuned_test = evaluate(y_test, test_prob, best_val["threshold"])

    summary = {
        "row_count": int(len(df)),
        "train_row_count": int(len(train_df)),
        "validation_row_count": int(len(val_df)),
        "test_row_count": int(len(test_df)),
        "train_end_date": str(train_df[event_models.DATE_FIELD].max().date()),
        "validation_start_date": str(val_df[event_models.DATE_FIELD].min().date()),
        "validation_end_date": str(val_df[event_models.DATE_FIELD].max().date()),
        "test_start_date": str(test_df[event_models.DATE_FIELD].min().date()),
        "roc_auc_test": float(roc_auc_score(y_test, test_prob)),
        "best_validation_threshold": float(best_val["threshold"]),
        "validation_metrics_at_best_threshold": best_val,
        "default_threshold_test_metrics": default_test,
        "tuned_threshold_test_metrics": tuned_test,
    }

    prediction_df = test_df[["Observation ID", "Ticker", "Fiscal Year", "Fiscal Quarter", event_models.DATE_FIELD]].copy()
    prediction_df["y_true"] = y_test.values
    prediction_df["prob_positive"] = test_prob
    prediction_df["pred_default_050"] = (test_prob >= 0.50).astype(int)
    prediction_df["pred_tuned"] = (test_prob >= best_val["threshold"]).astype(int)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    prediction_df.to_csv(PRED_PATH, index=False)

    lines = [
        "# FinBERT Threshold Tuning Report",
        "",
        "This report tunes the classification cutoff for the current best Q&A TF-IDF + high-confidence guidance + FinBERT sentiment model using a chronological validation window, then evaluates the tuned threshold on the held-out test window.",
        "",
        f"- Best validation threshold: {best_val['threshold']:.2f}",
        f"- Held-out ROC AUC (unchanged by threshold): {summary['roc_auc_test']:.4f}",
        "",
        "## Default Threshold (0.50) on Test",
        f"- Accuracy: {default_test['accuracy']:.4f}",
        f"- Balanced accuracy: {default_test['balanced_accuracy']:.4f}",
        f"- F1: {default_test['f1']:.4f}",
        f"- Precision: {default_test['precision']:.4f}",
        f"- Recall: {default_test['recall']:.4f}",
        "",
        f"## Tuned Threshold ({best_val['threshold']:.2f}) on Test",
        f"- Accuracy: {tuned_test['accuracy']:.4f}",
        f"- Balanced accuracy: {tuned_test['balanced_accuracy']:.4f}",
        f"- F1: {tuned_test['f1']:.4f}",
        f"- Precision: {tuned_test['precision']:.4f}",
        f"- Recall: {tuned_test['recall']:.4f}",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
