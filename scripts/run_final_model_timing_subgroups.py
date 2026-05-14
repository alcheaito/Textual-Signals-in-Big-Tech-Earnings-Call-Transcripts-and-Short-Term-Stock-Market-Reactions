#!/usr/bin/env python3
"""Evaluate final model variants separately on before-market and after-market calls."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / ".vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline

import run_finbert_models as finbert_models
import run_finbert_pruned_models as pruned_models
import run_qa_tfidf_event_models as event_models


OUTPUT_DIR = ROOT / "outputs" / "models" / "final_timing_subgroups_v1"
SUMMARY_PATH = OUTPUT_DIR / "final_timing_subgroups_summary.json"
REPORT_PATH = OUTPUT_DIR / "final_timing_subgroups_report.md"


def build_model(numeric_features: list[str], text_fields: list[str]) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", event_models.make_preprocessor(numeric_features, text_fields)),
            ("model", LogisticRegression(max_iter=3000, random_state=42)),
        ]
    )


def evaluate(y_true: pd.Series, prob: pd.Series, threshold: float = 0.5) -> dict[str, float]:
    pred = (prob >= threshold).astype(int)
    return {
        "row_count": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, prob)) if y_true.nunique() > 1 else float("nan"),
    }


def run_spec(df: pd.DataFrame, spec_name: str, numeric_features: list[str], text_fields: list[str]) -> dict:
    train_df, test_df = finbert_models.chronological_split(df)
    X_train = train_df[[*numeric_features, *text_fields]]
    X_test = test_df[[*numeric_features, *text_fields]]
    y_train = train_df[event_models.TARGET_CLASSIFICATION].astype(int)
    y_test = test_df[event_models.TARGET_CLASSIFICATION].astype(int)

    model = build_model(numeric_features, text_fields)
    model.fit(X_train, y_train)
    test_prob = model.predict_proba(X_test)[:, 1]

    eval_df = test_df[["Observation ID", "Earnings Time"]].copy()
    eval_df["y_true"] = y_test.values
    eval_df["prob_positive"] = test_prob
    eval_df["timing_group"] = eval_df["Earnings Time"].fillna("").str.lower().map(
        lambda x: "before_market" if "before" in x else ("after_market" if "after" in x else "other")
    )

    subgroup_metrics = {}
    for group_name, group_df in eval_df.groupby("timing_group"):
        if len(group_df) < 2:
            continue
        subgroup_metrics[group_name] = evaluate(group_df["y_true"], group_df["prob_positive"])

    overall = evaluate(eval_df["y_true"], eval_df["prob_positive"])
    return {
        "spec_name": spec_name,
        "train_row_count": int(len(train_df)),
        "test_row_count": int(len(test_df)),
        "train_end_date": str(train_df[event_models.DATE_FIELD].max().date()),
        "test_start_date": str(test_df[event_models.DATE_FIELD].min().date()),
        "overall": overall,
        "timing_subgroups": subgroup_metrics,
    }


def main() -> None:
    df = finbert_models.load_dataset()
    summaries = []
    summaries.append(
        run_spec(
            df,
            "full_finbert_winner",
            finbert_models.BASE_FEATURES + finbert_models.HIGH_CONF_GUIDANCE_FEATURES + finbert_models.FINBERT_FEATURES,
            [event_models.QA_TEXT_FIELD],
        )
    )
    summaries.append(
        run_spec(
            df,
            "pruned_hybrid_finbert",
            pruned_models.PRUNED_HYBRID,
            [event_models.QA_TEXT_FIELD],
        )
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    lines = [
        "# Final Timing Subgroup Report",
        "",
        "This report evaluates the final classification candidates separately on before-market and after-market calls within the held-out test period.",
        "",
    ]
    for summary in summaries:
        lines.extend(
            [
                f"## {summary['spec_name']}",
                f"- Overall accuracy: {summary['overall']['accuracy']:.4f}",
                f"- Overall ROC AUC: {summary['overall']['roc_auc']:.4f}",
            ]
        )
        for group_name, metrics in summary["timing_subgroups"].items():
            lines.extend(
                [
                    f"### {group_name}",
                    f"- Rows: {metrics['row_count']}",
                    f"- Accuracy: {metrics['accuracy']:.4f}",
                    f"- Balanced accuracy: {metrics['balanced_accuracy']:.4f}",
                    f"- F1: {metrics['f1']:.4f}",
                    f"- Precision: {metrics['precision']:.4f}",
                    f"- Recall: {metrics['recall']:.4f}",
                    f"- ROC AUC: {metrics['roc_auc']:.4f}",
                ]
            )
        lines.append("")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
