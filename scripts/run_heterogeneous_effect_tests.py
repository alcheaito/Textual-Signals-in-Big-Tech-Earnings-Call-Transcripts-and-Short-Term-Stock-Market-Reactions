#!/usr/bin/env python3
"""Test where Q&A text adds the most value across event-context subgroups."""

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
OUTPUT_DIR = ROOT / "outputs" / "models" / "heterogeneous_effects_v1"
SUMMARY_PATH = OUTPUT_DIR / "heterogeneous_effects_summary.json"
DETAILS_PATH = OUTPUT_DIR / "heterogeneous_effects_details.csv"
REPORT_PATH = OUTPUT_DIR / "heterogeneous_effects_report.md"

BASELINE_SPEC = "numeric_with_surprise"
TEXT_SPEC = "numeric_plus_qa_tfidf"

SUBGROUPS = [
    ("all_test_rows", lambda df: pd.Series([True] * len(df), index=df.index)),
    ("after_market", lambda df: df["after_market_flag"] == 1),
    ("before_market", lambda df: df["before_market_flag"] == 1),
    ("dual_beat", lambda df: df["dual_beat_flag"] == 1),
    ("any_miss", lambda df: df["any_miss_flag"] == 1),
    ("mixed_surprise", lambda df: df["mixed_surprise_flag"] == 1),
]


def normalize_earnings_time(value: str) -> str:
    text = str(value).strip().lower()
    if "after" in text:
        return "after_market"
    if "before" in text:
        return "before_market"
    return "unknown"


def load_qa_text(row: pd.Series) -> str:
    path = ROOT / str(row["qa_path"])
    return event_models.clean_text(path.read_text(encoding="utf-8"), "qa")


def add_event_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["event_timing_bucket"] = df["Earnings Time"].apply(normalize_earnings_time)
    df["after_market_flag"] = (df["event_timing_bucket"] == "after_market").astype(int)
    df["before_market_flag"] = (df["event_timing_bucket"] == "before_market").astype(int)
    df["eps_beat_flag"] = (df["EPS Surprise %"] > 0).astype(int)
    df["eps_miss_flag"] = (df["EPS Surprise %"] < 0).astype(int)
    df["revenue_beat_flag"] = (df["Revenue Surprise %"] > 0).astype(int)
    df["revenue_miss_flag"] = (df["Revenue Surprise %"] < 0).astype(int)
    df["dual_beat_flag"] = ((df["eps_beat_flag"] == 1) & (df["revenue_beat_flag"] == 1)).astype(int)
    df["any_miss_flag"] = ((df["eps_miss_flag"] == 1) | (df["revenue_miss_flag"] == 1)).astype(int)
    df["mixed_surprise_flag"] = (
        ((df["eps_beat_flag"] == 1) & (df["revenue_miss_flag"] == 1))
        | ((df["eps_miss_flag"] == 1) & (df["revenue_beat_flag"] == 1))
    ).astype(int)
    return df


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(INPUT_PATH)
    df[event_models.DATE_FIELD] = pd.to_datetime(df[event_models.DATE_FIELD])
    numeric_fields = event_models.NUMERIC_BASELINE_WITH_SURPRISE + [
        event_models.TARGET_CLASSIFICATION,
        event_models.TARGET_REGRESSION,
        "EPS Surprise %",
        "Revenue Surprise %",
    ]
    for field in set(numeric_fields):
        if field in df.columns:
            df[field] = pd.to_numeric(df[field], errors="coerce")
    if "log_total_word_count" not in df.columns and "total_word_count" in df.columns:
        df["log_total_word_count"] = pd.to_numeric(df["total_word_count"], errors="coerce").clip(lower=1).map(math.log)
    df[event_models.QA_TEXT_FIELD] = df.apply(load_qa_text, axis=1)
    df = add_event_flags(df)
    df = df.dropna(subset=[event_models.TARGET_CLASSIFICATION, event_models.TARGET_REGRESSION, "EPS Surprise %", "Revenue Surprise %"])
    return df.sort_values([event_models.DATE_FIELD, "Ticker", "Fiscal Year", "Fiscal Quarter"]).reset_index(drop=True)


def chronological_split(df: pd.DataFrame, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_idx = math.floor(len(df) * (1 - test_fraction))
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


def fit_predictions(df: pd.DataFrame, spec_name: str) -> pd.DataFrame:
    numeric_features, text_fields = event_models.spec_setup(spec_name)
    train_df, test_df = chronological_split(df)
    X_train = train_df[[*numeric_features, *text_fields]]
    X_test = test_df[[*numeric_features, *text_fields]]
    y_train_cls = train_df[event_models.TARGET_CLASSIFICATION].astype(int)
    y_train_reg = train_df[event_models.TARGET_REGRESSION].astype(float)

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

    result = test_df.copy()
    result["spec_name"] = spec_name
    result["predicted_binary_label"] = logistic.predict(X_test)
    result["predicted_positive_probability"] = logistic.predict_proba(X_test)[:, 1]
    result["predicted_abnormal_return_1d"] = ridge.predict(X_test)
    return result


def safe_roc_auc(actual: pd.Series, prob: pd.Series) -> float | None:
    if len(actual) < 2 or actual.nunique() < 2:
        return None
    return float(roc_auc_score(actual, prob))


def subgroup_metrics(df: pd.DataFrame, subgroup_name: str, mask: pd.Series) -> dict[str, object]:
    subset = df[mask].copy()
    if subset.empty:
        return {
            "subgroup": subgroup_name,
            "row_count": 0,
            "positive_rate": None,
            "accuracy": None,
            "roc_auc": None,
            "r2": None,
            "rmse": None,
            "mae": None,
        }

    y_cls = subset[event_models.TARGET_CLASSIFICATION].astype(int)
    y_reg = subset[event_models.TARGET_REGRESSION].astype(float)
    roc_auc = safe_roc_auc(y_cls, subset["predicted_positive_probability"])

    return {
        "subgroup": subgroup_name,
        "row_count": int(len(subset)),
        "positive_rate": float(y_cls.mean()),
        "accuracy": float(accuracy_score(y_cls, subset["predicted_binary_label"])),
        "roc_auc": roc_auc,
        "r2": float(r2_score(y_reg, subset["predicted_abnormal_return_1d"])) if len(subset) >= 2 else None,
        "rmse": float(mean_squared_error(y_reg, subset["predicted_abnormal_return_1d"]) ** 0.5) if len(subset) >= 1 else None,
        "mae": float(mean_absolute_error(y_reg, subset["predicted_abnormal_return_1d"])) if len(subset) >= 1 else None,
    }


def build_comparison_rows(predictions_by_spec: dict[str, pd.DataFrame]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    baseline_df = predictions_by_spec[BASELINE_SPEC]
    text_df = predictions_by_spec[TEXT_SPEC]

    detail_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for subgroup_name, mask_fn in SUBGROUPS:
        baseline_mask = mask_fn(baseline_df)
        text_mask = mask_fn(text_df)
        baseline_metrics = subgroup_metrics(baseline_df, subgroup_name, baseline_mask)
        text_metrics = subgroup_metrics(text_df, subgroup_name, text_mask)
        detail_rows.extend(
            [
                {"spec_name": BASELINE_SPEC, **baseline_metrics},
                {"spec_name": TEXT_SPEC, **text_metrics},
            ]
        )

        summary_rows.append(
            {
                "subgroup": subgroup_name,
                "row_count": text_metrics["row_count"],
                "baseline_accuracy": baseline_metrics["accuracy"],
                "text_accuracy": text_metrics["accuracy"],
                "accuracy_lift": (
                    None
                    if baseline_metrics["accuracy"] is None or text_metrics["accuracy"] is None
                    else float(text_metrics["accuracy"] - baseline_metrics["accuracy"])
                ),
                "baseline_roc_auc": baseline_metrics["roc_auc"],
                "text_roc_auc": text_metrics["roc_auc"],
                "roc_auc_lift": (
                    None
                    if baseline_metrics["roc_auc"] is None or text_metrics["roc_auc"] is None
                    else float(text_metrics["roc_auc"] - baseline_metrics["roc_auc"])
                ),
                "baseline_r2": baseline_metrics["r2"],
                "text_r2": text_metrics["r2"],
                "r2_lift": (
                    None
                    if baseline_metrics["r2"] is None or text_metrics["r2"] is None
                    else float(text_metrics["r2"] - baseline_metrics["r2"])
                ),
            }
        )

    return summary_rows, detail_rows


def write_outputs(summary_rows: list[dict[str, object]], detail_rows: list[dict[str, object]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    pd.DataFrame(detail_rows).to_csv(DETAILS_PATH, index=False)

    lines = [
        "# Heterogeneous Effect Tests",
        "",
        "This report compares the numeric surprise-control baseline with the plain Q&A TF-IDF model across event-context subgroups on the held-out chronological test window.",
        "",
    ]
    for row in summary_rows:
        lines.extend(
            [
                f"## {row['subgroup']}",
                f"- Rows: {row['row_count']}",
                f"- Baseline accuracy: {row['baseline_accuracy']:.4f}" if row["baseline_accuracy"] is not None else "- Baseline accuracy: n/a",
                f"- Text-model accuracy: {row['text_accuracy']:.4f}" if row["text_accuracy"] is not None else "- Text-model accuracy: n/a",
                f"- Accuracy lift: {row['accuracy_lift']:.4f}" if row["accuracy_lift"] is not None else "- Accuracy lift: n/a",
                f"- Baseline ROC AUC: {row['baseline_roc_auc']:.4f}" if row["baseline_roc_auc"] is not None else "- Baseline ROC AUC: n/a",
                f"- Text-model ROC AUC: {row['text_roc_auc']:.4f}" if row["text_roc_auc"] is not None else "- Text-model ROC AUC: n/a",
                f"- ROC AUC lift: {row['roc_auc_lift']:.4f}" if row["roc_auc_lift"] is not None else "- ROC AUC lift: n/a",
                f"- Baseline R^2: {row['baseline_r2']:.4f}" if row["baseline_r2"] is not None else "- Baseline R^2: n/a",
                f"- Text-model R^2: {row['text_r2']:.4f}" if row["text_r2"] is not None else "- Text-model R^2: n/a",
                f"- R^2 lift: {row['r2_lift']:.4f}" if row["r2_lift"] is not None else "- R^2 lift: n/a",
                "",
            ]
        )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    df = load_dataset()
    predictions_by_spec = {}
    for spec_name in [BASELINE_SPEC, TEXT_SPEC]:
        print(f"Running spec: {spec_name}", flush=True)
        predictions_by_spec[spec_name] = fit_predictions(df, spec_name)

    summary_rows, detail_rows = build_comparison_rows(predictions_by_spec)
    write_outputs(summary_rows, detail_rows)
    print(f"Wrote {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
