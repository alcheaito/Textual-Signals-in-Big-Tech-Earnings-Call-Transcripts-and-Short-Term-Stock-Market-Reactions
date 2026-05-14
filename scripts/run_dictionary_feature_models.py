#!/usr/bin/env python3
"""Compare baseline numeric models with interpretable dictionary-style features."""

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
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


INPUT_PATH = ROOT / "outputs" / "modeling_dataset_v2.csv"
OUTPUT_DIR = ROOT / "outputs" / "models" / "dictionary_features_v1"
SUMMARY_PATH = OUTPUT_DIR / "dictionary_model_summary.json"
REPORT_PATH = OUTPUT_DIR / "dictionary_model_report.md"
COEF_PATH = OUTPUT_DIR / "dictionary_model_coefficients.csv"
PRED_PATH = OUTPUT_DIR / "dictionary_model_predictions.csv"

TARGET_CLASSIFICATION = "Binary Label 1D"
TARGET_REGRESSION = "Abnormal Return 1D"
DATE_FIELD = "Call Date"

BASE_FEATURES = [
    "Pre Return 1D",
    "Pre Return 3D",
    "Pre Return 5D",
    "prepared_compound",
    "qa_compound",
    "qa_minus_prepared_compound",
    "prepared_compound_delta",
    "qa_compound_delta",
    "qa_minus_prepared_compound_delta",
    "qa_share_of_words",
    "log_total_word_count",
    "has_prior_call",
]

SURPRISE_FEATURES = [
    "EPS Surprise %",
    "Revenue Surprise %",
]

DICTIONARY_CATEGORIES = [
    "uncertainty",
    "forward_looking",
    "demand",
    "supply",
    "profitability",
    "ai_innovation",
]

DICTIONARY_SHARE_FEATURES = [
    f"{prefix}_{category}_share"
    for category in DICTIONARY_CATEGORIES
    for prefix in ("prepared", "qa", "qa_minus_prepared")
]

DICTIONARY_TOTAL_SHARE_FEATURES = [
    f"total_{category}_share"
    for category in DICTIONARY_CATEGORIES
]


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(INPUT_PATH)
    df[DATE_FIELD] = pd.to_datetime(df[DATE_FIELD])

    numeric_fields = (
        BASE_FEATURES
        + SURPRISE_FEATURES
        + DICTIONARY_SHARE_FEATURES
        + DICTIONARY_TOTAL_SHARE_FEATURES
        + [TARGET_CLASSIFICATION, TARGET_REGRESSION]
    )
    for field in numeric_fields:
        if field in df.columns:
            df[field] = pd.to_numeric(df[field], errors="coerce")
    if "log_total_word_count" not in df.columns and "total_word_count" in df.columns:
        df["log_total_word_count"] = np.log(pd.to_numeric(df["total_word_count"], errors="coerce").clip(lower=1))
    return df


def chronological_split(df: pd.DataFrame, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_sorted = df.sort_values([DATE_FIELD, "Ticker", "Fiscal Year", "Fiscal Quarter"]).reset_index(drop=True)
    split_idx = math.floor(len(df_sorted) * (1 - test_fraction))
    train_df = df_sorted.iloc[:split_idx].copy()
    test_df = df_sorted.iloc[split_idx:].copy()
    return train_df, test_df


def make_preprocessor(feature_names: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                feature_names,
            )
        ]
    )


def run_spec(df: pd.DataFrame, spec_name: str, feature_names: list[str]) -> tuple[dict, list[dict], list[dict]]:
    required = feature_names + [
        TARGET_CLASSIFICATION,
        TARGET_REGRESSION,
        DATE_FIELD,
        "Observation ID",
        "Ticker",
        "Fiscal Year",
        "Fiscal Quarter",
    ]
    spec_df = df[required].copy()
    spec_df = spec_df.dropna(subset=[TARGET_CLASSIFICATION, TARGET_REGRESSION])
    spec_df = spec_df.dropna(subset=SURPRISE_FEATURES)

    train_df, test_df = chronological_split(spec_df)

    X_train = train_df[feature_names]
    X_test = test_df[feature_names]
    y_train_cls = train_df[TARGET_CLASSIFICATION].astype(int)
    y_test_cls = test_df[TARGET_CLASSIFICATION].astype(int)
    y_train_reg = train_df[TARGET_REGRESSION].astype(float)
    y_test_reg = test_df[TARGET_REGRESSION].astype(float)

    logistic = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(feature_names)),
            ("model", LogisticRegression(max_iter=2500, random_state=42)),
        ]
    )
    linear = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(feature_names)),
            ("model", LinearRegression()),
        ]
    )

    logistic.fit(X_train, y_train_cls)
    linear.fit(X_train, y_train_reg)

    cls_pred = logistic.predict(X_test)
    cls_prob = logistic.predict_proba(X_test)[:, 1]
    reg_pred = linear.predict(X_test)

    roc_auc = roc_auc_score(y_test_cls, cls_prob) if len(set(y_test_cls)) > 1 else None
    rmse = float(np.sqrt(mean_squared_error(y_test_reg, reg_pred)))

    summary = {
        "spec_name": spec_name,
        "row_count": int(len(spec_df)),
        "train_row_count": int(len(train_df)),
        "test_row_count": int(len(test_df)),
        "train_end_date": str(train_df[DATE_FIELD].max().date()),
        "test_start_date": str(test_df[DATE_FIELD].min().date()),
        "feature_names": feature_names,
        "classification": {
            "accuracy": float(accuracy_score(y_test_cls, cls_pred)),
            "roc_auc": float(roc_auc) if roc_auc is not None else None,
            "positive_rate_test": float(y_test_cls.mean()),
        },
        "regression": {
            "r2": float(r2_score(y_test_reg, reg_pred)),
            "rmse": rmse,
            "mae": float(mean_absolute_error(y_test_reg, reg_pred)),
        },
    }

    logistic_coef = logistic.named_steps["model"].coef_[0]
    linear_coef = linear.named_steps["model"].coef_
    coef_rows = []
    for feature, log_coef, lin_coef in zip(feature_names, logistic_coef, linear_coef):
        coef_rows.append(
            {
                "spec_name": spec_name,
                "feature": feature,
                "logistic_coef": float(log_coef),
                "linear_coef": float(lin_coef),
            }
        )

    pred_rows = []
    for (_, row), cls_hat, cls_p, reg_hat in zip(test_df.iterrows(), cls_pred, cls_prob, reg_pred):
        pred_rows.append(
            {
                "spec_name": spec_name,
                "Observation ID": row["Observation ID"],
                "Call Date": str(row[DATE_FIELD].date()),
                "actual_binary_label": int(row[TARGET_CLASSIFICATION]),
                "predicted_binary_label": int(cls_hat),
                "predicted_positive_probability": float(cls_p),
                "actual_abnormal_return_1d": float(row[TARGET_REGRESSION]),
                "predicted_abnormal_return_1d": float(reg_hat),
            }
        )

    return summary, coef_rows, pred_rows


def write_outputs(summaries: list[dict], coef_rows: list[dict], pred_rows: list[dict]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    pd.DataFrame(coef_rows).to_csv(COEF_PATH, index=False)
    pd.DataFrame(pred_rows).to_csv(PRED_PATH, index=False)

    lines = [
        "# Dictionary Feature Model Report",
        "",
        "This report compares the surprise-control numeric baseline with interpretable dictionary-style language feature specifications.",
        "",
    ]
    for summary in summaries:
        lines.extend(
            [
                f"## {summary['spec_name']}",
                "",
                f"- Rows: {summary['row_count']}",
                f"- Train rows: {summary['train_row_count']}",
                f"- Test rows: {summary['test_row_count']}",
                f"- Train end date: {summary['train_end_date']}",
                f"- Test start date: {summary['test_start_date']}",
                f"- Classification accuracy: {summary['classification']['accuracy']:.4f}",
                f"- Classification ROC AUC: {summary['classification']['roc_auc']:.4f}" if summary["classification"]["roc_auc"] is not None else "- Classification ROC AUC: n/a",
                f"- Regression R^2: {summary['regression']['r2']:.4f}",
                f"- Regression RMSE: {summary['regression']['rmse']:.4f}",
                f"- Regression MAE: {summary['regression']['mae']:.4f}",
                "",
            ]
        )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    df = load_dataset()

    feature_sets = {
        "numeric_with_surprise": BASE_FEATURES + SURPRISE_FEATURES,
        "numeric_plus_dictionary_totals_with_surprise": BASE_FEATURES + SURPRISE_FEATURES + DICTIONARY_TOTAL_SHARE_FEATURES,
        "numeric_plus_dictionary_sections_with_surprise": BASE_FEATURES + SURPRISE_FEATURES + DICTIONARY_SHARE_FEATURES,
    }

    summaries = []
    coef_rows = []
    pred_rows = []
    for spec_name, feature_names in feature_sets.items():
        summary, spec_coef_rows, spec_pred_rows = run_spec(df, spec_name, feature_names)
        summaries.append(summary)
        coef_rows.extend(spec_coef_rows)
        pred_rows.extend(spec_pred_rows)

    write_outputs(summaries, coef_rows, pred_rows)
    print(f"Wrote {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
