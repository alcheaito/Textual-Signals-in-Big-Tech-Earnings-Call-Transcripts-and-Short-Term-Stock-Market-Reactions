#!/usr/bin/env python3
"""Run placebo tests to check whether transcript text predicts pre-event returns it should not explain well."""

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


INPUT_PATH = ROOT / "outputs" / "modeling_dataset_v6.csv"
OUTPUT_DIR = ROOT / "outputs" / "models" / "placebo_falsification_v1"
SUMMARY_PATH = OUTPUT_DIR / "placebo_falsification_summary.json"
REPORT_PATH = OUTPUT_DIR / "placebo_falsification_report.md"
DETAILS_PATH = OUTPUT_DIR / "placebo_falsification_predictions.csv"

PLACEBO_CLASSIFICATION = "placebo_pre_return_1d_positive"
PLACEBO_REGRESSION = "Pre Return 1D"

NUMERIC_PLACEBO_BASELINE = [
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
]


def load_qa_text(row: pd.Series) -> str:
    path = ROOT / str(row["qa_path"])
    return event_models.clean_text(path.read_text(encoding="utf-8"), "qa")


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(INPUT_PATH)
    df[event_models.DATE_FIELD] = pd.to_datetime(df[event_models.DATE_FIELD])
    numeric_fields = NUMERIC_PLACEBO_BASELINE + [PLACEBO_REGRESSION]
    for field in numeric_fields:
        if field in df.columns:
            df[field] = pd.to_numeric(df[field], errors="coerce")
    if "log_total_word_count" not in df.columns and "total_word_count" in df.columns:
        df["log_total_word_count"] = pd.to_numeric(df["total_word_count"], errors="coerce").clip(lower=1).map(math.log)
    df[event_models.QA_TEXT_FIELD] = df.apply(load_qa_text, axis=1)
    df[PLACEBO_CLASSIFICATION] = (df[PLACEBO_REGRESSION] > 0).astype(int)
    df = df.dropna(subset=[PLACEBO_REGRESSION, "EPS Surprise %", "Revenue Surprise %"])
    return df.sort_values([event_models.DATE_FIELD, "Ticker", "Fiscal Year", "Fiscal Quarter"]).reset_index(drop=True)


def chronological_split(df: pd.DataFrame, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_idx = math.floor(len(df) * (1 - test_fraction))
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


def spec_setup(spec_name: str) -> tuple[list[str], list[str]]:
    if spec_name == "placebo_numeric_only":
        return NUMERIC_PLACEBO_BASELINE, []
    if spec_name == "placebo_numeric_plus_qa_tfidf":
        return NUMERIC_PLACEBO_BASELINE, [event_models.QA_TEXT_FIELD]
    raise ValueError(spec_name)


def run_spec(df: pd.DataFrame, spec_name: str) -> tuple[dict, list[dict]]:
    numeric_features, text_fields = spec_setup(spec_name)
    train_df, test_df = chronological_split(df)
    X_train = train_df[[*numeric_features, *text_fields]]
    X_test = test_df[[*numeric_features, *text_fields]]
    y_train_cls = train_df[PLACEBO_CLASSIFICATION].astype(int)
    y_test_cls = test_df[PLACEBO_CLASSIFICATION].astype(int)
    y_train_reg = train_df[PLACEBO_REGRESSION].astype(float)
    y_test_reg = test_df[PLACEBO_REGRESSION].astype(float)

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
        "classification": {
            "accuracy": float(accuracy_score(y_test_cls, cls_pred)),
            "roc_auc": float(roc_auc_score(y_test_cls, cls_prob)) if y_test_cls.nunique() > 1 else None,
            "positive_rate_test": float(y_test_cls.mean()),
        },
        "regression": {
            "r2": float(r2_score(y_test_reg, reg_pred)),
            "rmse": float(mean_squared_error(y_test_reg, reg_pred) ** 0.5),
            "mae": float(mean_absolute_error(y_test_reg, reg_pred)),
        },
    }

    prediction_rows = []
    for (_, row), cls_hat, cls_p, reg_hat in zip(test_df.iterrows(), cls_pred, cls_prob, reg_pred):
        prediction_rows.append(
            {
                "spec_name": spec_name,
                "Observation ID": row["Observation ID"],
                "Call Date": str(row[event_models.DATE_FIELD].date()),
                "actual_placebo_label": int(row[PLACEBO_CLASSIFICATION]),
                "predicted_placebo_label": int(cls_hat),
                "predicted_positive_probability": float(cls_p),
                "actual_pre_return_1d": float(row[PLACEBO_REGRESSION]),
                "predicted_pre_return_1d": float(reg_hat),
            }
        )

    return summary, prediction_rows


def write_outputs(summaries: list[dict], prediction_rows: list[dict]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    pd.DataFrame(prediction_rows).to_csv(DETAILS_PATH, index=False)

    lines = [
        "# Placebo / Falsification Tests",
        "",
        "This report checks whether the same transcript-text setup appears to predict a pre-event return target that it should not plausibly explain well.",
        "",
    ]
    for summary in summaries:
        lines.extend(
            [
                f"## {summary['spec_name']}",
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
    summaries = []
    prediction_rows = []
    for spec_name in ["placebo_numeric_only", "placebo_numeric_plus_qa_tfidf"]:
        print(f"Running spec: {spec_name}", flush=True)
        summary, spec_prediction_rows = run_spec(df, spec_name)
        summaries.append(summary)
        prediction_rows.extend(spec_prediction_rows)
    write_outputs(summaries, prediction_rows)
    print(f"Wrote {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
