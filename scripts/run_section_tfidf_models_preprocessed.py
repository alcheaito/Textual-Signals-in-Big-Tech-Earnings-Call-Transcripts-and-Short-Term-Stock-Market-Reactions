#!/usr/bin/env python3
"""Run section TF-IDF comparison models with stronger preprocessing."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / ".vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

import numpy as np
import pandas as pd
import nltk
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from nltk import pos_tag
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer

from extract_basic_text_features import clean_text


INPUT_PATH = ROOT / "outputs" / "modeling_dataset_v1.csv"
OUTPUT_DIR = ROOT / "outputs" / "models" / "tfidf_sections_v2_preprocessed"
SUMMARY_PATH = OUTPUT_DIR / "section_tfidf_model_summary.json"
REPORT_PATH = OUTPUT_DIR / "section_tfidf_model_report.md"
TOP_FEATURES_PATH = OUTPUT_DIR / "section_tfidf_top_features.csv"
PRED_PATH = OUTPUT_DIR / "section_tfidf_model_predictions.csv"

TARGET_CLASSIFICATION = "Binary Label 1D"
TARGET_REGRESSION = "Abnormal Return 1D"
DATE_FIELD = "Call Date"
PREPARED_TEXT_FIELD = "prepared_text"
QA_TEXT_FIELD = "qa_text"

NUMERIC_BASELINE_WITH_SURPRISE = [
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
]

IDENTITY_STOPWORDS = {
    "aapl", "apple", "adbe", "adobe", "amat", "applied", "materials", "amd",
    "amzn", "amazon", "asml", "avgo", "broadcom", "crm", "salesforce",
    "crwd", "crowdstrike", "csco", "cisco", "ddog", "datadog", "googl",
    "google", "alphabet", "ibm", "intc", "intel", "intu", "intuit", "meta",
    "msft", "microsoft", "mu", "micron", "nflx", "netflix", "now",
    "servicenow", "nvda", "nvidia", "orcl", "oracle", "panw", "palo",
    "palantir", "pltr", "qcom", "qualcomm", "shop", "shopify", "snow",
    "snowflake", "tsla", "tesla", "tsm", "taiwan", "semiconductor",
    "uber", "technologies", "brian", "tim", "cook", "luca", "maestri",
    "satya", "nadella", "amy", "hood", "sundar", "pichai", "ruth", "porat",
    "mark", "zuckerberg", "susan", "li", "jensen", "huang", "andy", "jassy",
    "elon", "musk", "hock", "tan", "lisa", "su", "safra", "catz",
    "marc", "benioff", "shantanu", "narayen", "bill", "mcdermott", "nikesh",
    "arora", "george", "kurtz", "reed", "hastings", "ted", "sarandos",
    "dara", "khosrowshahi", "sridhar", "ramaswamy", "akash", "palkhiwala",
    "agentforce", "firefly", "youtube", "blackwell",
}

CUSTOM_STOPWORDS = {
    "operator", "question", "answer", "session", "instruction", "instructional",
    "fiscal", "quarter", "year", "earnings", "conference", "call", "transcript",
    "good", "morning", "afternoon", "thank", "thanks", "please", "yeah",
    "look", "looking", "okay", "ok", "great", "lot", "thing", "things",
    "sort", "kind", "going", "today", "right", "really", "got", "go",
}

DATE_PATTERN = re.compile(
    r"^(q[1-4]|20\d{2}|q[1-4]\s*20\d{2}|20\d{2}\s*earnings|earnings\s*20\d{2}|fy20\d{2})$",
    re.I,
)
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
NLTK_DATA_DIR = VENDOR / "nltk_data"

if NLTK_DATA_DIR.exists():
    nltk.data.path.insert(0, str(NLTK_DATA_DIR))

LEMMATIZER = WordNetLemmatizer()


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(INPUT_PATH)
    df[DATE_FIELD] = pd.to_datetime(df[DATE_FIELD])
    numeric_fields = NUMERIC_BASELINE_WITH_SURPRISE + [TARGET_CLASSIFICATION, TARGET_REGRESSION]
    for field in numeric_fields:
        if field in df.columns:
            df[field] = pd.to_numeric(df[field], errors="coerce")
    df["log_total_word_count"] = np.log(pd.to_numeric(df["total_word_count"], errors="coerce").clip(lower=1))
    df[PREPARED_TEXT_FIELD] = df.apply(load_prepared_text, axis=1)
    df[QA_TEXT_FIELD] = df.apply(load_qa_text, axis=1)
    return df


def load_prepared_text(row: pd.Series) -> str:
    path = ROOT / str(row["prepared_path"])
    return clean_text(path.read_text(encoding="utf-8"), "prepared_remarks")


def load_qa_text(row: pd.Series) -> str:
    path = ROOT / str(row["qa_path"])
    return clean_text(path.read_text(encoding="utf-8"), "qa")


def chronological_split(df: pd.DataFrame, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_sorted = df.sort_values([DATE_FIELD, "Ticker", "Fiscal Year", "Fiscal Quarter"]).reset_index(drop=True)
    split_idx = math.floor(len(df_sorted) * (1 - test_fraction))
    return df_sorted.iloc[:split_idx].copy(), df_sorted.iloc[split_idx:].copy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run section TF-IDF models with stronger preprocessing in controllable batches."
    )
    parser.add_argument(
        "--spec",
        action="append",
        dest="specs",
        help="Model spec to run. May be supplied multiple times. Defaults to all specs.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional chronological row limit for faster validation runs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory to write outputs into.",
    )
    return parser.parse_args()


def make_numeric_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("scaler", StandardScaler()),
        ]
    )


def treebank_to_wordnet(tag: str) -> str:
    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("N"):
        return wordnet.NOUN
    if tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def advanced_preprocessor(text: str) -> str:
    normalized = text.lower()
    tokens = TOKEN_PATTERN.findall(normalized)
    tagged = pos_tag(tokens)
    filtered = []
    for token, tag in tagged:
        if token in IDENTITY_STOPWORDS or token in CUSTOM_STOPWORDS:
            continue
        if DATE_PATTERN.match(token):
            continue
        if token.startswith("q") and len(token) <= 3:
            continue
        if token.isdigit():
            continue
        lemma = LEMMATIZER.lemmatize(token, treebank_to_wordnet(tag))
        if lemma in IDENTITY_STOPWORDS or lemma in CUSTOM_STOPWORDS:
            continue
        if len(lemma) <= 2:
            continue
        filtered.append(lemma)
    return " ".join(filtered)


def make_tfidf_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=1000,
        min_df=3,
        max_df=0.85,
        ngram_range=(1, 2),
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9']+\b",
        preprocessor=advanced_preprocessor,
        sublinear_tf=True,
    )


def spec_setup(spec_name: str) -> tuple[list[str], list[str]]:
    if spec_name == "numeric_with_surprise":
        return NUMERIC_BASELINE_WITH_SURPRISE, []
    if spec_name == "prepared_tfidf_only":
        return [], [PREPARED_TEXT_FIELD]
    if spec_name == "qa_tfidf_only":
        return [], [QA_TEXT_FIELD]
    if spec_name == "numeric_plus_prepared_tfidf":
        return NUMERIC_BASELINE_WITH_SURPRISE, [PREPARED_TEXT_FIELD]
    if spec_name == "numeric_plus_qa_tfidf":
        return NUMERIC_BASELINE_WITH_SURPRISE, [QA_TEXT_FIELD]
    if spec_name == "numeric_plus_prepared_and_qa_tfidf":
        return NUMERIC_BASELINE_WITH_SURPRISE, [PREPARED_TEXT_FIELD, QA_TEXT_FIELD]
    raise ValueError(f"Unknown spec: {spec_name}")


def make_preprocessor(numeric_features: list[str], text_fields: list[str]) -> ColumnTransformer:
    transformers = []
    if numeric_features:
        transformers.append(("num", make_numeric_pipeline(), numeric_features))
    for text_field in text_fields:
        prefix = "prepared_tfidf" if text_field == PREPARED_TEXT_FIELD else "qa_tfidf"
        transformers.append((prefix, make_tfidf_vectorizer(), text_field))
    return ColumnTransformer(transformers=transformers)


def get_feature_names(preprocessor: ColumnTransformer, numeric_features: list[str], text_fields: list[str]) -> list[str]:
    names: list[str] = []
    if numeric_features:
        names.extend(numeric_features)
    for text_field in text_fields:
        prefix = "prepared_tfidf" if text_field == PREPARED_TEXT_FIELD else "qa_tfidf"
        vec = preprocessor.named_transformers_[prefix]
        names.extend([f"{prefix}::{name}" for name in vec.get_feature_names_out()])
    return names


def run_spec(df: pd.DataFrame, spec_name: str) -> tuple[dict, list[dict], list[dict]]:
    numeric_features, text_fields = spec_setup(spec_name)
    required = [
        "Observation ID", "Ticker", "Fiscal Year", "Fiscal Quarter", DATE_FIELD,
        TARGET_CLASSIFICATION, TARGET_REGRESSION,
    ] + numeric_features + text_fields
    spec_df = df[required].copy()
    spec_df = spec_df.dropna(subset=[TARGET_CLASSIFICATION, TARGET_REGRESSION])
    if "numeric" in spec_name:
        spec_df = spec_df.dropna(subset=["EPS Surprise %", "Revenue Surprise %"])

    train_df, test_df = chronological_split(spec_df)
    y_train_cls = train_df[TARGET_CLASSIFICATION].astype(int)
    y_test_cls = test_df[TARGET_CLASSIFICATION].astype(int)
    y_train_reg = train_df[TARGET_REGRESSION].astype(float)
    y_test_reg = test_df[TARGET_REGRESSION].astype(float)

    X_train = train_df[[*numeric_features, *text_fields]]
    X_test = test_df[[*numeric_features, *text_fields]]

    logistic = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(numeric_features, text_fields)),
            ("model", LogisticRegression(max_iter=3000, random_state=42)),
        ]
    )
    ridge = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(numeric_features, text_fields)),
            ("model", Ridge(alpha=1.0, random_state=42)),
        ]
    )

    logistic.fit(X_train, y_train_cls)
    ridge.fit(X_train, y_train_reg)

    cls_pred = logistic.predict(X_test)
    cls_prob = logistic.predict_proba(X_test)[:, 1]
    reg_pred = ridge.predict(X_test)
    roc_auc = roc_auc_score(y_test_cls, cls_prob) if len(set(y_test_cls)) > 1 else None
    rmse = float(np.sqrt(mean_squared_error(y_test_reg, reg_pred)))

    summary = {
        "spec_name": spec_name,
        "row_count": int(len(spec_df)),
        "train_row_count": int(len(train_df)),
        "test_row_count": int(len(test_df)),
        "train_end_date": str(train_df[DATE_FIELD].max().date()),
        "test_start_date": str(test_df[DATE_FIELD].min().date()),
        "numeric_features": numeric_features,
        "text_fields": text_fields,
        "preprocessing_version": "wordnet_pos_lemmatization_v1",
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

    feature_names = get_feature_names(logistic.named_steps["preprocessor"], numeric_features, text_fields)
    logistic_coef = logistic.named_steps["model"].coef_[0]
    ridge_coef = ridge.named_steps["model"].coef_
    feature_rows = []
    for feature, log_coef, reg_coef in zip(feature_names, logistic_coef, ridge_coef):
        feature_rows.append(
            {
                "spec_name": spec_name,
                "feature": feature,
                "logistic_coef": float(log_coef),
                "ridge_coef": float(reg_coef),
                "abs_logistic_coef": abs(float(log_coef)),
                "abs_ridge_coef": abs(float(reg_coef)),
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

    return summary, feature_rows, pred_rows


def write_outputs(
    summaries: list[dict], feature_rows: list[dict], pred_rows: list[dict], output_dir: Path
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / SUMMARY_PATH.name
    report_path = output_dir / REPORT_PATH.name
    top_features_path = output_dir / TOP_FEATURES_PATH.name
    pred_path = output_dir / PRED_PATH.name

    summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    pd.DataFrame(feature_rows).to_csv(top_features_path, index=False)
    pd.DataFrame(pred_rows).to_csv(pred_path, index=False)

    lines = [
        "# Section TF-IDF Model Report",
        "",
        "This report compares prepared-remarks and Q&A TF-IDF models after a stronger preprocessing pass.",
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
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {summary_path}")
    print(f"Wrote {report_path}")
    print(f"Wrote {top_features_path}")
    print(f"Wrote {pred_path}")


def main() -> None:
    args = parse_args()
    df = load_dataset()
    all_specs = [
        "numeric_with_surprise",
        "prepared_tfidf_only",
        "qa_tfidf_only",
        "numeric_plus_prepared_tfidf",
        "numeric_plus_qa_tfidf",
        "numeric_plus_prepared_and_qa_tfidf",
    ]
    specs = args.specs if args.specs else all_specs
    if args.limit is not None:
        df = df.sort_values([DATE_FIELD, "Ticker", "Fiscal Year", "Fiscal Quarter"]).reset_index(drop=True)
        df = df.iloc[: args.limit].copy()
    summaries = []
    feature_rows = []
    pred_rows = []
    for spec in specs:
        summary, feats, preds = run_spec(df, spec)
        summaries.append(summary)
        feature_rows.extend(feats)
        pred_rows.extend(preds)

    write_outputs(summaries, feature_rows, pred_rows, args.output_dir)


if __name__ == "__main__":
    main()
