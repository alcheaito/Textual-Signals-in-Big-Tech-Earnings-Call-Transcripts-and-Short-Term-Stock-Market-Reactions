#!/usr/bin/env python3
"""Test Q&A alignment and evasiveness features on top of the strongest Q&A TF-IDF model."""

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


INPUT_PATH = ROOT / "outputs" / "modeling_dataset_v7.csv"
OUTPUT_DIR = ROOT / "outputs" / "models" / "qa_tfidf_alignment_v1"
SUMMARY_PATH = OUTPUT_DIR / "qa_tfidf_alignment_summary.json"
REPORT_PATH = OUTPUT_DIR / "qa_tfidf_alignment_report.md"
TOP_FEATURES_PATH = OUTPUT_DIR / "qa_tfidf_alignment_top_features.csv"
PRED_PATH = OUTPUT_DIR / "qa_tfidf_alignment_predictions.csv"

BASE_FEATURES = event_models.NUMERIC_BASELINE_WITH_SURPRISE
ALIGNMENT_FEATURES = [
    "qa_alignment_exchange_count_total",
    "qa_alignment_first_question_words",
    "qa_alignment_first_answer_words",
    "qa_alignment_first_answer_to_question_ratio",
    "qa_alignment_first_cosine",
    "qa_alignment_first_divergence",
    "qa_alignment_first_three_exchange_count",
    "qa_alignment_first_three_avg_cosine",
    "qa_alignment_first_three_min_cosine",
    "qa_alignment_first_three_max_cosine",
    "qa_alignment_first_three_avg_divergence",
    "qa_alignment_first_three_avg_answer_to_question_ratio",
    "qa_alignment_first_three_long_answer_low_alignment_count",
    "qa_alignment_full_avg_cosine",
    "qa_alignment_full_min_cosine",
    "qa_alignment_full_max_cosine",
    "qa_alignment_full_avg_divergence",
    "qa_alignment_full_avg_answer_to_question_ratio",
    "qa_alignment_full_long_answer_low_alignment_count",
]


def load_qa_text(row: pd.Series) -> str:
    path = ROOT / str(row["qa_path"])
    return event_models.clean_text(path.read_text(encoding="utf-8"), "qa")


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(INPUT_PATH)
    df[event_models.DATE_FIELD] = pd.to_datetime(df[event_models.DATE_FIELD])
    numeric_fields = BASE_FEATURES + ALIGNMENT_FEATURES + [
        event_models.TARGET_CLASSIFICATION,
        event_models.TARGET_REGRESSION,
    ]
    for field in numeric_fields:
        if field in df.columns:
            df[field] = pd.to_numeric(df[field], errors="coerce")
    if "log_total_word_count" not in df.columns and "total_word_count" in df.columns:
        df["log_total_word_count"] = pd.to_numeric(df["total_word_count"], errors="coerce").clip(lower=1).map(__import__("math").log)
    df[event_models.QA_TEXT_FIELD] = df.apply(load_qa_text, axis=1)
    df = df.dropna(subset=[event_models.TARGET_CLASSIFICATION, event_models.TARGET_REGRESSION, "EPS Surprise %", "Revenue Surprise %"])
    return df.sort_values([event_models.DATE_FIELD, "Ticker", "Fiscal Year", "Fiscal Quarter"]).reset_index(drop=True)


def chronological_split(df: pd.DataFrame, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_idx = math.floor(len(df) * (1 - test_fraction))
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


def spec_setup(spec_name: str) -> tuple[list[str], list[str]]:
    if spec_name == "numeric_plus_qa_tfidf":
        return BASE_FEATURES, [event_models.QA_TEXT_FIELD]
    if spec_name == "numeric_plus_qa_tfidf_plus_alignment":
        return BASE_FEATURES + ALIGNMENT_FEATURES, [event_models.QA_TEXT_FIELD]
    raise ValueError(spec_name)


def run_spec(df: pd.DataFrame, spec_name: str) -> tuple[dict, list[dict], list[dict]]:
    numeric_features, text_fields = spec_setup(spec_name)
    train_df, test_df = chronological_split(df)
    X_train = train_df[[*numeric_features, *text_fields]]
    X_test = test_df[[*numeric_features, *text_fields]]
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

    feature_names = event_models.get_feature_names(logistic.named_steps["preprocessor"], numeric_features, text_fields)
    logistic_coef = logistic.named_steps["model"].coef_[0]
    ridge_coef = ridge.named_steps["model"].coef_
    coef_rows = []
    for feature, log_coef, reg_coef in zip(feature_names, logistic_coef, ridge_coef):
        coef_rows.append(
            {
                "spec_name": spec_name,
                "feature": feature,
                "logistic_coef": float(log_coef),
                "ridge_coef": float(reg_coef),
            }
        )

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

    return summary, coef_rows, pred_rows


def main() -> None:
    df = load_dataset()
    summaries = []
    coef_rows = []
    pred_rows = []
    for spec_name in ["numeric_plus_qa_tfidf", "numeric_plus_qa_tfidf_plus_alignment"]:
        print(f"Running spec: {spec_name}", flush=True)
        summary, spec_coef_rows, spec_pred_rows = run_spec(df, spec_name)
        summaries.append(summary)
        coef_rows.extend(spec_coef_rows)
        pred_rows.extend(spec_pred_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    pd.DataFrame(coef_rows).to_csv(TOP_FEATURES_PATH, index=False)
    pd.DataFrame(pred_rows).to_csv(PRED_PATH, index=False)

    lines = [
        "# Q&A TF-IDF Plus Alignment Report",
        "",
        "This report tests whether question-answer alignment and evasiveness features add value on top of the strongest Q&A TF-IDF model.",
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
