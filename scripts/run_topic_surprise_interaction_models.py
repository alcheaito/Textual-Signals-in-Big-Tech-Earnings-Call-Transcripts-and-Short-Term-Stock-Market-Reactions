#!/usr/bin/env python3
"""Test topic-level surprise interactions on top of the strongest guidance-enhanced Q&A model."""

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


INPUT_PATH = ROOT / "outputs" / "modeling_dataset_v10.csv"
OUTPUT_DIR = ROOT / "outputs" / "models" / "topic_surprise_interactions_v1"
SUMMARY_PATH = OUTPUT_DIR / "topic_surprise_interactions_summary.json"
REPORT_PATH = OUTPUT_DIR / "topic_surprise_interactions_report.md"
TOP_FEATURES_PATH = OUTPUT_DIR / "topic_surprise_interactions_top_features.csv"

BASE_FEATURES = event_models.NUMERIC_BASELINE_WITH_SURPRISE
HIGH_CONF_GUIDANCE_FEATURES = [
    "guidance_highconf_explicit_direction_flag",
    "guidance_highconf_raised_flag",
    "guidance_highconf_lowered_flag",
    "guidance_highconf_maintained_flag",
]
TOPIC_INTERACTION_FEATURES = [
    "qa_demand_x_revenue_surprise",
    "qa_supply_x_revenue_surprise",
    "qa_profitability_x_eps_surprise",
    "qa_forward_looking_x_eps_surprise",
    "qa_ai_innovation_x_revenue_surprise",
    "qa_uncertainty_x_negative_eps_surprise",
    "qa_uncertainty_x_negative_revenue_surprise",
    "qa_minus_prepared_forward_looking_x_revenue_surprise",
]


def load_qa_text(row: pd.Series) -> str:
    path = ROOT / str(row["qa_path"])
    return event_models.clean_text(path.read_text(encoding="utf-8"), "qa")


def add_high_confidence_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    is_high = (df["guidance_confidence_transcript"].astype(str).str.lower() == "high").astype(int)
    df["guidance_highconf_explicit_direction_flag"] = df["guidance_explicit_direction_flag"] * is_high
    df["guidance_highconf_raised_flag"] = df["guidance_raised_flag"] * is_high
    df["guidance_highconf_lowered_flag"] = df["guidance_lowered_flag"] * is_high
    df["guidance_highconf_maintained_flag"] = df["guidance_maintained_flag"] * is_high
    return df


def add_topic_interactions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    eps = pd.to_numeric(df["EPS Surprise %"], errors="coerce")
    rev = pd.to_numeric(df["Revenue Surprise %"], errors="coerce")
    neg_eps = (eps < 0).astype(float)
    neg_rev = (rev < 0).astype(float)

    df["qa_demand_x_revenue_surprise"] = pd.to_numeric(df["qa_demand_share"], errors="coerce") * rev
    df["qa_supply_x_revenue_surprise"] = pd.to_numeric(df["qa_supply_share"], errors="coerce") * rev
    df["qa_profitability_x_eps_surprise"] = pd.to_numeric(df["qa_profitability_share"], errors="coerce") * eps
    df["qa_forward_looking_x_eps_surprise"] = pd.to_numeric(df["qa_forward_looking_share"], errors="coerce") * eps
    df["qa_ai_innovation_x_revenue_surprise"] = pd.to_numeric(df["qa_ai_innovation_share"], errors="coerce") * rev
    df["qa_uncertainty_x_negative_eps_surprise"] = pd.to_numeric(df["qa_uncertainty_share"], errors="coerce") * neg_eps
    df["qa_uncertainty_x_negative_revenue_surprise"] = pd.to_numeric(df["qa_uncertainty_share"], errors="coerce") * neg_rev
    df["qa_minus_prepared_forward_looking_x_revenue_surprise"] = (
        pd.to_numeric(df["qa_minus_prepared_forward_looking_share"], errors="coerce") * rev
    )
    return df


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(INPUT_PATH)
    df[event_models.DATE_FIELD] = pd.to_datetime(df[event_models.DATE_FIELD])
    df = add_high_confidence_flags(df)
    df = add_topic_interactions(df)
    numeric_fields = (
        BASE_FEATURES
        + HIGH_CONF_GUIDANCE_FEATURES
        + TOPIC_INTERACTION_FEATURES
        + [event_models.TARGET_CLASSIFICATION, event_models.TARGET_REGRESSION]
    )
    for field in numeric_fields:
        if field in df.columns:
            df[field] = pd.to_numeric(df[field], errors="coerce")
    if "log_total_word_count" not in df.columns and "total_word_count" in df.columns:
        df["log_total_word_count"] = pd.to_numeric(df["total_word_count"], errors="coerce").clip(lower=1).map(math.log)
    df[event_models.QA_TEXT_FIELD] = df.apply(load_qa_text, axis=1)
    df = df.dropna(subset=[event_models.TARGET_CLASSIFICATION, event_models.TARGET_REGRESSION, "EPS Surprise %", "Revenue Surprise %"])
    return df.sort_values([event_models.DATE_FIELD, "Ticker", "Fiscal Year", "Fiscal Quarter"]).reset_index(drop=True)


def chronological_split(df: pd.DataFrame, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_idx = math.floor(len(df) * (1 - test_fraction))
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


def spec_setup(spec_name: str) -> tuple[list[str], list[str]]:
    if spec_name == "numeric_plus_qa_tfidf_plus_guidance_highconf":
        return BASE_FEATURES + HIGH_CONF_GUIDANCE_FEATURES, [event_models.QA_TEXT_FIELD]
    if spec_name == "numeric_plus_qa_tfidf_plus_guidance_highconf_plus_topic_surprise":
        return BASE_FEATURES + HIGH_CONF_GUIDANCE_FEATURES + TOPIC_INTERACTION_FEATURES, [event_models.QA_TEXT_FIELD]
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
        "numeric_plus_qa_tfidf_plus_guidance_highconf",
        "numeric_plus_qa_tfidf_plus_guidance_highconf_plus_topic_surprise",
    ]:
        print(f"Running spec: {spec_name}", flush=True)
        summary, spec_coef_rows = run_spec(df, spec_name)
        summaries.append(summary)
        coef_rows.extend(spec_coef_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    pd.DataFrame(coef_rows).to_csv(TOP_FEATURES_PATH, index=False)

    lines = [
        "# Topic-Level Surprise Interaction Report",
        "",
        "This report compares the high-confidence guidance Q&A TF-IDF model with a topic-surprise interaction version using Q&A topical shares interacted with EPS and revenue surprise variables.",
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
