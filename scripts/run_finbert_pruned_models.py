#!/usr/bin/env python3
"""Light feature pruning on the FinBERT-enhanced winning classifier."""

from __future__ import annotations

import json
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

import run_finbert_models as finbert_models
import run_qa_tfidf_event_models as event_models


OUTPUT_DIR = ROOT / "outputs" / "models" / "finbert_pruned_v1"
SUMMARY_PATH = OUTPUT_DIR / "finbert_pruned_summary.json"
REPORT_PATH = OUTPUT_DIR / "finbert_pruned_report.md"

FULL_FEATURES = finbert_models.BASE_FEATURES + finbert_models.HIGH_CONF_GUIDANCE_FEATURES + finbert_models.FINBERT_FEATURES

PRUNED_CORE = [
    "Pre Return 1D",
    "Pre Return 3D",
    "Pre Return 5D",
    "EPS Surprise %",
    "Revenue Surprise %",
    "qa_share_of_words",
    "log_total_word_count",
    "has_prior_call",
    "guidance_highconf_raised_flag",
    "guidance_highconf_lowered_flag",
    "qa_finbert_negative",
    "qa_finbert_compound",
]

PRUNED_HYBRID = PRUNED_CORE + [
    "qa_minus_prepared_compound",
    "prepared_compound_delta",
    "prepared_compound",
    "prepared_finbert_negative",
]

PRUNED_MID20 = PRUNED_HYBRID + [
    "qa_minus_prepared_compound_delta",
    "qa_compound_delta",
    "guidance_highconf_explicit_direction_flag",
    "prepared_finbert_compound",
]


def spec_setup(spec_name: str) -> tuple[list[str], list[str]]:
    if spec_name == "full_finbert_winner":
        return FULL_FEATURES, [event_models.QA_TEXT_FIELD]
    if spec_name == "pruned_core_finbert":
        return PRUNED_CORE, [event_models.QA_TEXT_FIELD]
    if spec_name == "pruned_hybrid_finbert":
        return PRUNED_HYBRID, [event_models.QA_TEXT_FIELD]
    if spec_name == "pruned_mid20_finbert":
        return PRUNED_MID20, [event_models.QA_TEXT_FIELD]
    raise ValueError(spec_name)


def run_spec(df: pd.DataFrame, spec_name: str) -> dict:
    numeric_features, text_fields = spec_setup(spec_name)
    train_df, test_df = finbert_models.chronological_split(df)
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

    return {
        "spec_name": spec_name,
        "feature_count_numeric": len(numeric_features),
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


def main() -> None:
    df = finbert_models.load_dataset()
    summaries = []
    for spec_name in ["full_finbert_winner", "pruned_core_finbert", "pruned_hybrid_finbert", "pruned_mid20_finbert"]:
        print(f"Running spec: {spec_name}", flush=True)
        summaries.append(run_spec(df, spec_name))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    lines = [
        "# FinBERT Pruned Model Report",
        "",
        "This report compares the full FinBERT-enhanced winner against two lighter pruning variants.",
        "",
    ]
    for summary in summaries:
        lines.extend(
            [
                f"## {summary['spec_name']}",
                f"- Numeric feature count: {summary['feature_count_numeric']}",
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
