#!/usr/bin/env python3
"""Tune the strongest Q&A TF-IDF path with time-respecting validation."""

from __future__ import annotations

import json
import math
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / ".vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

import numpy as np
import pandas as pd
import nltk
from nltk import pos_tag
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from extract_basic_text_features import clean_text


INPUT_PATH = ROOT / "outputs" / "modeling_dataset_v3.csv"
OUTPUT_DIR = ROOT / "outputs" / "models" / "qa_tfidf_tuned_v1"
SUMMARY_PATH = OUTPUT_DIR / "qa_tfidf_tuned_summary.json"
REPORT_PATH = OUTPUT_DIR / "qa_tfidf_tuned_report.md"
PREDICTIONS_PATH = OUTPUT_DIR / "qa_tfidf_tuned_predictions.csv"

TARGET_CLASSIFICATION = "Binary Label 1D"
TARGET_REGRESSION = "Abnormal Return 1D"
DATE_FIELD = "Call Date"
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
warnings.filterwarnings(
    "ignore",
    message=r"Your stop_words may be inconsistent with your preprocessing.*",
    category=UserWarning,
)


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(INPUT_PATH)
    df[DATE_FIELD] = pd.to_datetime(df[DATE_FIELD])
    numeric_fields = NUMERIC_BASELINE_WITH_SURPRISE + [TARGET_CLASSIFICATION, TARGET_REGRESSION]
    for field in numeric_fields:
        if field in df.columns:
            df[field] = pd.to_numeric(df[field], errors="coerce")
    if "log_total_word_count" not in df.columns and "total_word_count" in df.columns:
        df["log_total_word_count"] = np.log(pd.to_numeric(df["total_word_count"], errors="coerce").clip(lower=1))
    df[QA_TEXT_FIELD] = df.apply(load_qa_text, axis=1)
    return df


def load_qa_text(row: pd.Series) -> str:
    path = ROOT / str(row["qa_path"])
    return clean_text(path.read_text(encoding="utf-8"), "qa")


def split_by_time(df: pd.DataFrame, test_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_sorted = df.sort_values([DATE_FIELD, "Ticker", "Fiscal Year", "Fiscal Quarter"]).reset_index(drop=True)
    split_idx = math.floor(len(df_sorted) * (1 - test_fraction))
    return df_sorted.iloc[:split_idx].copy(), df_sorted.iloc[split_idx:].copy()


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


def make_preprocessor() -> ColumnTransformer:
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
                NUMERIC_BASELINE_WITH_SURPRISE,
            ),
            ("qa_tfidf", make_tfidf_vectorizer(), QA_TEXT_FIELD),
        ]
    )


def build_classifier(config: dict) -> Pipeline:
    preprocessor = make_preprocessor()
    if config["model_type"] == "logistic":
        model = LogisticRegression(
            C=config["C"],
            penalty="l2",
            solver="liblinear",
            max_iter=4000,
            random_state=42,
        )
    elif config["model_type"] == "svm":
        model = LinearSVC(
            C=config["C"],
            random_state=42,
        )
    else:
        raise ValueError(config["model_type"])
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def build_regressor(alpha: float) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", make_preprocessor()),
            ("model", Ridge(alpha=alpha, random_state=42)),
        ]
    )


def classifier_scores(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model.named_steps["model"], "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def tune_classifier(train_df: pd.DataFrame) -> tuple[dict, dict]:
    subtrain_df, val_df = split_by_time(train_df, test_fraction=0.2)
    X_subtrain = subtrain_df[[*NUMERIC_BASELINE_WITH_SURPRISE, QA_TEXT_FIELD]]
    y_subtrain = subtrain_df[TARGET_CLASSIFICATION].astype(int)
    X_val = val_df[[*NUMERIC_BASELINE_WITH_SURPRISE, QA_TEXT_FIELD]]
    y_val = val_df[TARGET_CLASSIFICATION].astype(int)

    candidates = []
    for model_type in ("logistic", "svm"):
        for c_value in (0.1, 0.5, 1.0, 2.0):
            config = {"model_type": model_type, "C": c_value}
            print(f"Tuning classifier: {model_type} C={c_value}", flush=True)
            model = build_classifier(config)
            model.fit(X_subtrain, y_subtrain)
            scores = classifier_scores(model, X_val)
            preds = model.predict(X_val)
            roc_auc = roc_auc_score(y_val, scores)
            acc = accuracy_score(y_val, preds)
            candidates.append(
                {
                    "config": config,
                    "validation_roc_auc": float(roc_auc),
                    "validation_accuracy": float(acc),
                }
            )

    best = max(candidates, key=lambda item: (item["validation_roc_auc"], item["validation_accuracy"]))
    return best["config"], {"candidates": candidates, "subtrain_rows": len(subtrain_df), "validation_rows": len(val_df)}


def tune_regressor(train_df: pd.DataFrame) -> tuple[float, dict]:
    subtrain_df, val_df = split_by_time(train_df, test_fraction=0.2)
    X_subtrain = subtrain_df[[*NUMERIC_BASELINE_WITH_SURPRISE, QA_TEXT_FIELD]]
    y_subtrain = subtrain_df[TARGET_REGRESSION].astype(float)
    X_val = val_df[[*NUMERIC_BASELINE_WITH_SURPRISE, QA_TEXT_FIELD]]
    y_val = val_df[TARGET_REGRESSION].astype(float)

    candidates = []
    for alpha in (0.5, 1.0, 2.0, 4.0):
        print(f"Tuning regressor: alpha={alpha}", flush=True)
        model = build_regressor(alpha)
        model.fit(X_subtrain, y_subtrain)
        preds = model.predict(X_val)
        r2 = r2_score(y_val, preds)
        mae = mean_absolute_error(y_val, preds)
        candidates.append(
            {
                "alpha": alpha,
                "validation_r2": float(r2),
                "validation_mae": float(mae),
            }
        )

    best = max(candidates, key=lambda item: (item["validation_r2"], -item["validation_mae"]))
    return float(best["alpha"]), {"candidates": candidates, "subtrain_rows": len(subtrain_df), "validation_rows": len(val_df)}


def main() -> None:
    df = load_dataset()
    required = [
        "Observation ID", "Ticker", "Fiscal Year", "Fiscal Quarter", DATE_FIELD,
        TARGET_CLASSIFICATION, TARGET_REGRESSION, *NUMERIC_BASELINE_WITH_SURPRISE, QA_TEXT_FIELD,
    ]
    model_df = df[required].copy()
    model_df = model_df.dropna(subset=[TARGET_CLASSIFICATION, TARGET_REGRESSION, "EPS Surprise %", "Revenue Surprise %"])

    train_df, test_df = split_by_time(model_df, test_fraction=0.2)
    best_classifier_config, classifier_tuning = tune_classifier(train_df)
    best_alpha, regressor_tuning = tune_regressor(train_df)

    X_train = train_df[[*NUMERIC_BASELINE_WITH_SURPRISE, QA_TEXT_FIELD]]
    y_train_cls = train_df[TARGET_CLASSIFICATION].astype(int)
    y_train_reg = train_df[TARGET_REGRESSION].astype(float)
    X_test = test_df[[*NUMERIC_BASELINE_WITH_SURPRISE, QA_TEXT_FIELD]]
    y_test_cls = test_df[TARGET_CLASSIFICATION].astype(int)
    y_test_reg = test_df[TARGET_REGRESSION].astype(float)

    classifier = build_classifier(best_classifier_config)
    classifier.fit(X_train, y_train_cls)
    classifier_scores_test = classifier_scores(classifier, X_test)
    classifier_preds_test = classifier.predict(X_test)

    regressor = build_regressor(best_alpha)
    regressor.fit(X_train, y_train_reg)
    regressor_preds_test = regressor.predict(X_test)

    summary = {
        "row_count": int(len(model_df)),
        "train_row_count": int(len(train_df)),
        "test_row_count": int(len(test_df)),
        "train_end_date": str(train_df[DATE_FIELD].max().date()),
        "test_start_date": str(test_df[DATE_FIELD].min().date()),
        "best_classifier_config": best_classifier_config,
        "best_regression_alpha": best_alpha,
        "classifier_tuning": classifier_tuning,
        "regression_tuning": regressor_tuning,
        "classification": {
            "accuracy": float(accuracy_score(y_test_cls, classifier_preds_test)),
            "roc_auc": float(roc_auc_score(y_test_cls, classifier_scores_test)),
            "positive_rate_test": float(y_test_cls.mean()),
        },
        "regression": {
            "r2": float(r2_score(y_test_reg, regressor_preds_test)),
            "rmse": float(np.sqrt(mean_squared_error(y_test_reg, regressor_preds_test))),
            "mae": float(mean_absolute_error(y_test_reg, regressor_preds_test)),
        },
    }

    prediction_rows = []
    for (_, row), cls_pred, cls_score, reg_pred in zip(
        test_df.iterrows(), classifier_preds_test, classifier_scores_test, regressor_preds_test
    ):
        prediction_rows.append(
            {
                "Observation ID": row["Observation ID"],
                "Call Date": str(row[DATE_FIELD].date()),
                "actual_binary_label": int(row[TARGET_CLASSIFICATION]),
                "predicted_binary_label": int(cls_pred),
                "predicted_score": float(cls_score),
                "actual_abnormal_return_1d": float(row[TARGET_REGRESSION]),
                "predicted_abnormal_return_1d": float(reg_pred),
            }
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(prediction_rows).to_csv(PREDICTIONS_PATH, index=False)

    lines = [
        "# Tuned Q&A TF-IDF Report",
        "",
        "This report tunes the strongest lemmatized Q&A TF-IDF path using a time-respecting validation split inside the training window.",
        "",
        f"- Train rows: {summary['train_row_count']}",
        f"- Test rows: {summary['test_row_count']}",
        f"- Train end date: {summary['train_end_date']}",
        f"- Test start date: {summary['test_start_date']}",
        f"- Best classifier: {best_classifier_config['model_type']} (C={best_classifier_config['C']})",
        f"- Best regression alpha: {best_alpha}",
        f"- Test classification accuracy: {summary['classification']['accuracy']:.4f}",
        f"- Test classification ROC AUC: {summary['classification']['roc_auc']:.4f}",
        f"- Test regression R^2: {summary['regression']['r2']:.4f}",
        f"- Test regression RMSE: {summary['regression']['rmse']:.4f}",
        f"- Test regression MAE: {summary['regression']['mae']:.4f}",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
