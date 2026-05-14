#!/usr/bin/env python3
"""Test language-by-guidance interaction features on top of the Q&A plus guidance baseline."""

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


INPUT_PATH = ROOT / "outputs" / "modeling_dataset_v8.csv"
OUTPUT_DIR = ROOT / "outputs" / "models" / "guidance_interactions_v1"
SUMMARY_PATH = OUTPUT_DIR / "guidance_interactions_summary.json"
REPORT_PATH = OUTPUT_DIR / "guidance_interactions_report.md"
TOP_FEATURES_PATH = OUTPUT_DIR / "guidance_interactions_top_features.csv"

BASE_FEATURES = event_models.NUMERIC_BASELINE_WITH_SURPRISE + [
    "guidance_explicit_direction_flag",
    "guidance_raised_flag",
    "guidance_lowered_flag",
    "guidance_maintained_flag",
]

INTERACTION_FEATURES = [
    "qa_compound_x_guidance_lowered",
    "qa_compound_x_guidance_raised",
    "qa_compound_x_guidance_maintained",
    "qa_minus_prepared_x_guidance_lowered",
    "qa_minus_prepared_x_guidance_raised",
    "qa_minus_prepared_x_guidance_maintained",
]


def load_qa_text(row: pd.Series) -> str:
    path = ROOT / str(row["qa_path"])
    return event_models.clean_text(path.read_text(encoding="utf-8"), "qa")


def add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["qa_compound_x_guidance_lowered"] = df["qa_compound"] * df["guidance_lowered_flag"]
    df["qa_compound_x_guidance_raised"] = df["qa_compound"] * df["guidance_raised_flag"]
    df["qa_compound_x_guidance_maintained"] = df["qa_compound"] * df["guidance_maintained_flag"]
    df["qa_minus_prepared_x_guidance_lowered"] = df["qa_minus_prepared_compound"] * df["guidance_lowered_flag"]
    df["qa_minus_prepared_x_guidance_raised"] = df["qa_minus_prepared_compound"] * df["guidance_raised_flag"]
    df["qa_minus_prepared_x_guidance_maintained"] = df["qa_minus_prepared_compound"] * df["guidance_maintained_flag"]
    return df


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(INPUT_PATH)
    df[event_models.DATE_FIELD] = pd.to_datetime(df[event_models.DATE_FIELD])
    numeric_fields = BASE_FEATURES + [
        "qa_compound",
        "qa_minus_prepared_compound",
        event_models.TARGET_CLASSIFICATION,
        event_models.TARGET_REGRESSION,
    ]
    for field in numeric_fields:
        if field in df.columns:
            df[field] = pd.to_numeric(df[field], errors="coerce")
    if "log_total_word_count" not in df.columns and "total_word_count" in df.columns:
        df["log_total_word_count"] = pd.to_numeric(df["total_word_count"], errors="coerce").clip(lower=1).map(math.log)
    df = add_interactions(df)
    for field in INTERACTION_FEATURES:
        df[field] = pd.to_numeric(df[field], errors="coerce")
    df[event_models.QA_TEXT_FIELD] = df.apply(load_qa_text, axis=1)
    df = df.dropna(subset=[event_models.TARGET_CLASSIFICATION, event_models.TARGET_REGRESSION, "EPS Surprise %", "Revenue Surprise %"])
    return df.sort_values([event_models.DATE_FIELD, "Ticker", "Fiscal Year", "Fiscal Quarter"]).reset_index(drop=True)


def chronological_split(df: pd.DataFrame, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_idx = math.floor(len(df) * (1 - test_fraction))
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


def spec_setup(spec_name: str) -> tuple[list[str], list[str]]:
    if spec_name == "numeric_plus_qa_tfidf_plus_guidance":
        return BASE_FEATURES, [event_models.QA_TEXT_FIELD]
    if spec_name == "numeric_plus_qa_tfidf_plus_guidance_interactions":
        return BASE_FEATURES + INTERACTION_FEATURES, [event_models.QA_TEXT_FIELD]
    raise ValueError(spec_name)


def run_spec(df: pd.DataFrame, spec_name: str) -> tuple[dict, list[dict]]:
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
    return summary, coef_rows


def main() -> None:
    df = load_dataset()
    summaries = []
    coef_rows = []
    for spec_name in [
        "numeric_plus_qa_tfidf_plus_guidance",
        "numeric_plus_qa_tfidf_plus_guidance_interactions",
    ]:
        print(f"Running spec: {spec_name}", flush=True)
        summary, spec_coef_rows = run_spec(df, spec_name)
        summaries.append(summary)
        coef_rows.extend(spec_coef_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    pd.DataFrame(coef_rows).to_csv(TOP_FEATURES_PATH, index=False)

    lines = [
        "# Guidance Interaction Report",
        "",
        "This report tests whether Q&A language interacts with guidance direction on top of the Q&A plus guidance baseline.",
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
