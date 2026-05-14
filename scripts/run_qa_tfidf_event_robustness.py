#!/usr/bin/env python3
"""Run rolling time-split robustness checks for the best Q&A classification models."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / ".vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline

import run_qa_tfidf_event_models as event_models


OUTPUT_DIR = ROOT / "outputs" / "models" / "qa_tfidf_event_robustness_v1"
SUMMARY_PATH = OUTPUT_DIR / "qa_tfidf_event_robustness_summary.json"
REPORT_PATH = OUTPUT_DIR / "qa_tfidf_event_robustness_report.md"
DETAIL_PATH = OUTPUT_DIR / "qa_tfidf_event_robustness_details.csv"

SPECS = [
    "numeric_plus_qa_tfidf",
    "numeric_plus_qa_tfidf_plus_event_features",
]


def load_model_df() -> pd.DataFrame:
    df = event_models.load_dataset()
    feature_union = set()
    for spec_name in SPECS:
        numeric_features, text_fields = event_models.spec_setup(spec_name)
        feature_union.update(numeric_features)
        feature_union.update(text_fields)

    required = [
        "Observation ID",
        "Ticker",
        "Fiscal Year",
        "Fiscal Quarter",
        event_models.DATE_FIELD,
        event_models.TARGET_CLASSIFICATION,
        "EPS Surprise %",
        "Revenue Surprise %",
        *feature_union,
    ]
    required = list(dict.fromkeys(required))
    model_df = df[required].copy()
    model_df = model_df.dropna(
        subset=[
            event_models.TARGET_CLASSIFICATION,
            "EPS Surprise %",
            "Revenue Surprise %",
        ]
    )
    model_df = model_df.sort_values(
        [event_models.DATE_FIELD, "Ticker", "Fiscal Year", "Fiscal Quarter"]
    ).reset_index(drop=True)
    return model_df


def make_splits(df: pd.DataFrame, initial_train_fraction: float = 0.5, test_fraction: float = 0.125) -> list[tuple[int, int]]:
    total_rows = len(df)
    train_end = math.floor(total_rows * initial_train_fraction)
    test_size = math.floor(total_rows * test_fraction)
    splits: list[tuple[int, int]] = []

    while train_end + test_size <= total_rows:
        splits.append((train_end, train_end + test_size))
        train_end += test_size

    return splits


def run_spec_on_split(df: pd.DataFrame, spec_name: str, train_end: int, test_end: int) -> dict:
    numeric_features, text_fields = event_models.spec_setup(spec_name)
    feature_names = [*numeric_features, *text_fields]

    train_df = df.iloc[:train_end].copy()
    test_df = df.iloc[train_end:test_end].copy()

    X_train = train_df[feature_names]
    y_train = train_df[event_models.TARGET_CLASSIFICATION].astype(int)
    X_test = test_df[feature_names]
    y_test = test_df[event_models.TARGET_CLASSIFICATION].astype(int)

    model = Pipeline(
        steps=[
            ("preprocessor", event_models.make_preprocessor(numeric_features, text_fields)),
            ("model", LogisticRegression(max_iter=3000, random_state=42)),
        ]
    )
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    preds = model.predict(X_test)

    return {
        "spec_name": spec_name,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_end_date": str(train_df[event_models.DATE_FIELD].max().date()),
        "test_start_date": str(test_df[event_models.DATE_FIELD].min().date()),
        "test_end_date": str(test_df[event_models.DATE_FIELD].max().date()),
        "accuracy": float(accuracy_score(y_test, preds)),
        "roc_auc": float(roc_auc_score(y_test, probs)),
        "positive_rate_test": float(y_test.mean()),
    }


def summarize(results: list[dict]) -> dict:
    df = pd.DataFrame(results)
    summary = {"splits": []}
    for spec_name in SPECS:
        sub = df[df["spec_name"] == spec_name]
        summary["splits"].append(
            {
                "spec_name": spec_name,
                "mean_accuracy": float(sub["accuracy"].mean()),
                "mean_roc_auc": float(sub["roc_auc"].mean()),
                "min_roc_auc": float(sub["roc_auc"].min()),
                "max_roc_auc": float(sub["roc_auc"].max()),
                "num_splits": int(len(sub)),
            }
        )

    pivot = df.pivot(index=["train_end_date", "test_start_date", "test_end_date"], columns="spec_name", values="roc_auc").reset_index()
    if len(SPECS) == 2:
        base_col, event_col = SPECS
        pivot["event_minus_base_roc_auc"] = pivot[event_col] - pivot[base_col]
        summary["event_advantage"] = {
            "mean_roc_auc_lift": float(pivot["event_minus_base_roc_auc"].mean()),
            "splits_with_positive_lift": int((pivot["event_minus_base_roc_auc"] > 0).sum()),
            "total_splits": int(len(pivot)),
        }
    return summary


def main() -> None:
    df = load_model_df()
    splits = make_splits(df)
    results: list[dict] = []

    for split_number, (train_end, test_end) in enumerate(splits, start=1):
        print(f"Running split {split_number}: train={train_end}, test={test_end-train_end}", flush=True)
        for spec_name in SPECS:
            print(f"  Spec: {spec_name}", flush=True)
            results.append(run_spec_on_split(df, spec_name, train_end, test_end))

    summary = summarize(results)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(results).to_csv(DETAIL_PATH, index=False)

    lines = [
        "# Q&A Event Robustness Report",
        "",
        "This report compares the plain Q&A TF-IDF classifier with the event-enhanced Q&A TF-IDF classifier across rolling chronological splits.",
        "",
    ]
    for item in summary["splits"]:
        lines.extend(
            [
                f"## {item['spec_name']}",
                f"- Mean accuracy: {item['mean_accuracy']:.4f}",
                f"- Mean ROC AUC: {item['mean_roc_auc']:.4f}",
                f"- Min ROC AUC: {item['min_roc_auc']:.4f}",
                f"- Max ROC AUC: {item['max_roc_auc']:.4f}",
                f"- Number of splits: {item['num_splits']}",
                "",
            ]
        )

    if "event_advantage" in summary:
        advantage = summary["event_advantage"]
        lines.extend(
            [
                "## Event Model Lift",
                f"- Mean ROC AUC lift: {advantage['mean_roc_auc_lift']:.4f}",
                f"- Splits with positive lift: {advantage['splits_with_positive_lift']} of {advantage['total_splits']}",
                "",
            ]
        )

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
