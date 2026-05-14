#!/usr/bin/env python3
"""Optional secondary experiment: add reduced Q&A FinBERT embeddings to the best model."""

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
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import run_qa_tfidf_event_models as event_models


INPUT_PATH = ROOT / "outputs" / "modeling_dataset_v12.csv"
OUTPUT_DIR = ROOT / "outputs" / "models" / "finbert_embeddings_v1"
SUMMARY_PATH = OUTPUT_DIR / "finbert_embeddings_summary.json"
REPORT_PATH = OUTPUT_DIR / "finbert_embeddings_report.md"

BASE_FEATURES = event_models.NUMERIC_BASELINE_WITH_SURPRISE
HIGH_CONF_GUIDANCE_FEATURES = [
    "guidance_highconf_explicit_direction_flag",
    "guidance_highconf_raised_flag",
    "guidance_highconf_lowered_flag",
    "guidance_highconf_maintained_flag",
]
FINBERT_SENTIMENT_FEATURES = [
    "prepared_finbert_compound",
    "qa_finbert_compound",
    "qa_minus_prepared_finbert_compound",
    "prepared_finbert_positive",
    "qa_finbert_positive",
    "prepared_finbert_negative",
    "qa_finbert_negative",
]
EMBEDDING_FEATURES = [f"qa_finbert_emb_{i:03d}" for i in range(768)]
EMBEDDING_META = ["qa_finbert_embedding_chunk_count"]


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


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(INPUT_PATH)
    df[event_models.DATE_FIELD] = pd.to_datetime(df[event_models.DATE_FIELD])
    df = add_high_confidence_flags(df)
    numeric_fields = (
        BASE_FEATURES
        + HIGH_CONF_GUIDANCE_FEATURES
        + FINBERT_SENTIMENT_FEATURES
        + EMBEDDING_META
        + EMBEDDING_FEATURES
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


def make_embedding_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=32, random_state=42)),
        ]
    )


def make_preprocessor(numeric_features: list[str], text_fields: list[str], embedding_features: list[str]) -> ColumnTransformer:
    transformers = []
    if numeric_features:
        transformers.append(("num", event_models.make_numeric_pipeline(), numeric_features))
    if embedding_features:
        transformers.append(("emb", make_embedding_pipeline(), embedding_features))
    for _ in text_fields:
        transformers.append(("qa_tfidf", event_models.make_tfidf_vectorizer(), event_models.QA_TEXT_FIELD))
    return ColumnTransformer(transformers=transformers)


def spec_setup(spec_name: str) -> tuple[list[str], list[str], list[str]]:
    if spec_name == "numeric_plus_qa_tfidf_plus_guidance_highconf_plus_finbert":
        return BASE_FEATURES + HIGH_CONF_GUIDANCE_FEATURES + FINBERT_SENTIMENT_FEATURES, [event_models.QA_TEXT_FIELD], []
    if spec_name == "numeric_plus_qa_tfidf_plus_guidance_highconf_plus_finbert_plus_embeddings":
        return BASE_FEATURES + HIGH_CONF_GUIDANCE_FEATURES + FINBERT_SENTIMENT_FEATURES + EMBEDDING_META, [event_models.QA_TEXT_FIELD], EMBEDDING_FEATURES
    raise ValueError(spec_name)


def run_spec(df: pd.DataFrame, spec_name: str) -> dict:
    numeric_features, text_fields, embedding_features = spec_setup(spec_name)
    train_df, test_df = chronological_split(df)
    X_train = train_df[[*numeric_features, *text_fields, *embedding_features]]
    X_test = test_df[[*numeric_features, *text_fields, *embedding_features]]
    y_train_cls = train_df[event_models.TARGET_CLASSIFICATION].astype(int)
    y_test_cls = test_df[event_models.TARGET_CLASSIFICATION].astype(int)
    y_train_reg = train_df[event_models.TARGET_REGRESSION].astype(float)
    y_test_reg = test_df[event_models.TARGET_REGRESSION].astype(float)

    logistic = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(numeric_features, text_fields, embedding_features)),
            ("model", LogisticRegression(max_iter=3000, random_state=42)),
        ]
    )
    ridge = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(numeric_features, text_fields, embedding_features)),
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
    df = load_dataset()
    summaries = []
    for spec_name in [
        "numeric_plus_qa_tfidf_plus_guidance_highconf_plus_finbert",
        "numeric_plus_qa_tfidf_plus_guidance_highconf_plus_finbert_plus_embeddings",
    ]:
        print(f"Running spec: {spec_name}", flush=True)
        summaries.append(run_spec(df, spec_name))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    lines = [
        "# FinBERT Embedding Report",
        "",
        "This report compares the FinBERT-enhanced main classifier with an optional secondary experiment that adds reduced Q&A FinBERT embeddings.",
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
