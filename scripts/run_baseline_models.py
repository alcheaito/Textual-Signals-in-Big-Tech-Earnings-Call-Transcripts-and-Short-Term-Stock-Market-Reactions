#!/usr/bin/env python3
"""Run first-pass baseline models on the merged modeling dataset."""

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


INPUT_PATH = ROOT / "outputs" / "modeling_dataset_v1.csv"
OUTPUT_DIR = ROOT / "outputs" / "models" / "baseline_v1"
SUMMARY_PATH = OUTPUT_DIR / "baseline_model_summary.json"
REPORT_PATH = OUTPUT_DIR / "baseline_model_report.md"
COEF_PATH = OUTPUT_DIR / "baseline_model_coefficients.csv"
PRED_PATH = OUTPUT_DIR / "baseline_model_predictions.csv"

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
    "total_word_count",
    "has_prior_call",
]

SURPRISE_FEATURES = [
    "EPS Surprise %",
    "Revenue Surprise %",
]


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(INPUT_PATH)
    df[DATE_FIELD] = pd.to_datetime(df[DATE_FIELD])
    numeric_fields = BASE_FEATURES + SURPRISE_FEATURES + [TARGET_CLASSIFICATION, TARGET_REGRESSION]
    for field in numeric_fields:
        if field in df.columns:
            df[field] = pd.to_numeric(df[field], errors="coerce")
    df["log_total_word_count"] = np.log(df["total_word_count"].clip(lower=1))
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

    if spec_name.endswith("with_surprise"):
        spec_df = spec_df.dropna(subset=SURPRISE_FEATURES)

    train_df, test_df = chronological_split(spec_df)

    X_train = train_df[feature_names]
    X_test = test_df[feature_names]
    y_train_cls = train_df[TARGET_CLASSIFICATION].astype(int)
    y_test_cls = test_df[TARGET_CLASSIFICATION].astype(int)
    y_train_reg = train_df[TARGET_REGRESSION].astype(float)
    y_test_reg = test_df[TARGET_REGRESSION].astype(float)

    preprocessor = make_preprocessor(feature_names)

    logistic = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=2000, random_state=42)),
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

    coef_df = pd.DataFrame(coef_rows)
    coef_df.to_csv(COEF_PATH, index=False)

    pred_df = pd.DataFrame(pred_rows)
    pred_df.to_csv(PRED_PATH, index=False)

    lines = [
        "# Baseline Model Report",
        "",
        "This report summarizes the first-pass classification and regression models built from the merged modeling dataset.",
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
                f"- Classification ROC AUC: {summary['classification']['roc_auc']:.4f}" if summary['classification']['roc_auc'] is not None else "- Classification ROC AUC: n/a",
                f"- Regression R^2: {summary['regression']['r2']:.4f}",
                f"- Regression RMSE: {summary['regression']['rmse']:.4f}",
                f"- Regression MAE: {summary['regression']['mae']:.4f}",
                "",
            ]
        )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    df = load_dataset()
    df = df.rename(columns={"Observation ID": "Observation ID"})

    feature_sets = {
        "baseline_text_price_only": [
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
        ],
        "baseline_text_price_with_surprise": [
            "Pre Return 1D",
            "Pre Return 3D",
            "Pre Return 5D",
            "EPS Surprise %",
            "Revenue Surprise %",
            "prepared_compound",
            "qa_compound",
            "qa_minus_prepared_compound",
            "prepared_compound_delta",
            "qa_compound_delta",
            "qa_minus_prepared_compound_delta",
            "qa_share_of_words",
            "log_total_word_count",
            "has_prior_call",
        ],
    }

    summaries = []
    coef_rows = []
    pred_rows = []
    for spec_name, features in feature_sets.items():
        summary, coefs, preds = run_spec(df, spec_name, features)
        summaries.append(summary)
        coef_rows.extend(coefs)
        pred_rows.extend(preds)

    write_outputs(summaries, coef_rows, pred_rows)
    print(f"Wrote {SUMMARY_PATH}")
    print(f"Wrote {REPORT_PATH}")
    print(f"Wrote {COEF_PATH}")
    print(f"Wrote {PRED_PATH}")


if __name__ == "__main__":
    main()
