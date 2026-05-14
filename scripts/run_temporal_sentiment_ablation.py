#!/usr/bin/env python3
"""Test whether quarter-over-quarter sentiment changes add value beyond static sentiment."""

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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.pipeline import Pipeline

import run_qa_tfidf_event_models as event_models


INPUT_PATH = ROOT / "outputs" / "modeling_dataset_v4.csv"
OUTPUT_DIR = ROOT / "outputs" / "models" / "temporal_sentiment_ablation_v1"
SUMMARY_PATH = OUTPUT_DIR / "temporal_sentiment_ablation_summary.json"
REPORT_PATH = OUTPUT_DIR / "temporal_sentiment_ablation_report.md"
PRED_PATH = OUTPUT_DIR / "temporal_sentiment_ablation_predictions.csv"

STATIC_FEATURES = [
    "Pre Return 1D",
    "Pre Return 3D",
    "Pre Return 5D",
    "EPS Surprise %",
    "Revenue Surprise %",
    "prepared_compound",
    "qa_compound",
    "qa_minus_prepared_compound",
    "qa_share_of_words",
    "log_total_word_count",
]

TEMPORAL_SENTIMENT_FEATURES = [
    "has_prior_call",
    "prepared_compound_delta",
    "qa_compound_delta",
    "qa_minus_prepared_compound_delta",
]


def load_dataset() -> pd.DataFrame:
    df = event_models.load_dataset()
    required = [
        "Observation ID",
        "Ticker",
        "Fiscal Year",
        "Fiscal Quarter",
        event_models.DATE_FIELD,
        event_models.TARGET_CLASSIFICATION,
        event_models.TARGET_REGRESSION,
        *STATIC_FEATURES,
        *TEMPORAL_SENTIMENT_FEATURES,
        event_models.QA_TEXT_FIELD,
    ]
    required = list(dict.fromkeys(required))
    df = df[required].copy()
    df = df.dropna(subset=[event_models.TARGET_CLASSIFICATION, event_models.TARGET_REGRESSION, "EPS Surprise %", "Revenue Surprise %"])
    return df.sort_values([event_models.DATE_FIELD, "Ticker", "Fiscal Year", "Fiscal Quarter"]).reset_index(drop=True)


def chronological_split(df: pd.DataFrame, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_idx = math.floor(len(df) * (1 - test_fraction))
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


def spec_setup(spec_name: str) -> tuple[list[str], list[str]]:
    if spec_name == "numeric_static_sentiment":
        return STATIC_FEATURES, []
    if spec_name == "numeric_static_plus_temporal_sentiment":
        return STATIC_FEATURES + TEMPORAL_SENTIMENT_FEATURES, []
    if spec_name == "numeric_plus_qa_tfidf_static_sentiment":
        return STATIC_FEATURES, [event_models.QA_TEXT_FIELD]
    if spec_name == "numeric_plus_qa_tfidf_static_plus_temporal_sentiment":
        return STATIC_FEATURES + TEMPORAL_SENTIMENT_FEATURES, [event_models.QA_TEXT_FIELD]
    raise ValueError(spec_name)


def run_spec(df: pd.DataFrame, spec_name: str) -> tuple[dict, list[dict]]:
    numeric_features, text_fields = spec_setup(spec_name)
    feature_names = [*numeric_features, *text_fields]
    train_df, test_df = chronological_split(df)

    X_train = train_df[feature_names]
    X_test = test_df[feature_names]
    y_train_cls = train_df[event_models.TARGET_CLASSIFICATION].astype(int)
    y_test_cls = test_df[event_models.TARGET_CLASSIFICATION].astype(int)
    y_train_reg = train_df[event_models.TARGET_REGRESSION].astype(float)
    y_test_reg = test_df[event_models.TARGET_REGRESSION].astype(float)

    logistic = Pipeline(
        steps=[
            ("preprocessor", event_models.make_preprocessor(numeric_features, text_fields)),
            ("model", LogisticRegression(max_iter=3000, random_state=42)),
        ]
    )
    ridge = Pipeline(
        steps=[
            ("preprocessor", event_models.make_preprocessor(numeric_features, text_fields)),
            ("model", Ridge(alpha=1.0, random_state=42)),
        ]
    )

    logistic.fit(X_train, y_train_cls)
    ridge.fit(X_train, y_train_reg)

    cls_pred = logistic.predict(X_test)
    cls_prob = logistic.predict_proba(X_test)[:, 1]
    reg_pred = ridge.predict(X_test)

    summary = {
        "spec_name": spec_name,
        "row_count": int(len(df)),
        "train_row_count": int(len(train_df)),
        "test_row_count": int(len(test_df)),
        "train_end_date": str(train_df[event_models.DATE_FIELD].max().date()),
        "test_start_date": str(test_df[event_models.DATE_FIELD].min().date()),
        "numeric_features": numeric_features,
        "text_fields": text_fields,
        "classification": {
            "accuracy": float(accuracy_score(y_test_cls, cls_pred)),
            "roc_auc": float(roc_auc_score(y_test_cls, cls_prob)),
        },
        "regression": {
            "r2": float(r2_score(y_test_reg, reg_pred)),
            "rmse": float(mean_squared_error(y_test_reg, reg_pred) ** 0.5),
            "mae": float(mean_absolute_error(y_test_reg, reg_pred)),
        },
    }

    pred_rows = []
    for (_, row), cls_hat, cls_p, reg_hat in zip(test_df.iterrows(), cls_pred, cls_prob, reg_pred):
        pred_rows.append(
            {
                "spec_name": spec_name,
                "Observation ID": row["Observation ID"],
                "Call Date": str(row[event_models.DATE_FIELD].date()),
                "actual_binary_label": int(row[event_models.TARGET_CLASSIFICATION]),
                "predicted_binary_label": int(cls_hat),
                "predicted_positive_probability": float(cls_p),
                "actual_abnormal_return_1d": float(row[event_models.TARGET_REGRESSION]),
                "predicted_abnormal_return_1d": float(reg_hat),
            }
        )

    return summary, pred_rows


def main() -> None:
    df = load_dataset()
    spec_names = [
        "numeric_static_sentiment",
        "numeric_static_plus_temporal_sentiment",
        "numeric_plus_qa_tfidf_static_sentiment",
        "numeric_plus_qa_tfidf_static_plus_temporal_sentiment",
    ]

    summaries = []
    pred_rows = []
    for spec_name in spec_names:
        print(f"Running spec: {spec_name}", flush=True)
        summary, spec_pred_rows = run_spec(df, spec_name)
        summaries.append(summary)
        pred_rows.extend(spec_pred_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    pd.DataFrame(pred_rows).to_csv(PRED_PATH, index=False)

    lines = [
        "# Temporal Sentiment Ablation Report",
        "",
        "This report tests whether quarter-over-quarter sentiment changes add incremental value beyond static sentiment levels.",
        "",
    ]
    for summary in summaries:
        lines.extend(
            [
                f"## {summary['spec_name']}",
                f"- Classification accuracy: {summary['classification']['accuracy']:.4f}",
                f"- Classification ROC AUC: {summary['classification']['roc_auc']:.4f}",
                f"- Regression R^2: {summary['regression']['r2']:.4f}",
                f"- Regression RMSE: {summary['regression']['rmse']:.4f}",
                f"- Regression MAE: {summary['regression']['mae']:.4f}",
                "",
            ]
        )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
