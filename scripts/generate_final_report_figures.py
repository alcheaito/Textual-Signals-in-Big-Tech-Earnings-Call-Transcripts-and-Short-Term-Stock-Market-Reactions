#!/usr/bin/env python3
"""Generate final report tables and figures for the independent study."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / ".vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


OUTDIR = ROOT / "outputs" / "final_report_figures"
TABLE_PATH = OUTDIR / "final_model_comparison_table.csv"
TABLE_MD_PATH = OUTDIR / "final_model_comparison_table.md"
FIG1 = OUTDIR / "figure_1_classification_progress.png"
FIG2 = OUTDIR / "figure_2_prepared_vs_qa_sections.png"
FIG3 = OUTDIR / "figure_3_final_model_tradeoffs.png"
FIG4 = OUTDIR / "figure_4_placebo_vs_main.png"


def load_json(path: Path):
    return json.loads(path.read_text())


def save_markdown_table(df: pd.DataFrame, path: Path) -> None:
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    path.write_text("\n".join(lines), encoding="utf-8")


def short_name(spec: str) -> str:
    mapping = {
        "baseline_text_price_with_surprise": "Numeric baseline + surprise",
        "numeric_plus_qa_tfidf": "Q&A TF-IDF",
        "numeric_plus_qa_tfidf_plus_guidance_highconf": "Q&A TF-IDF + guidance",
        "numeric_plus_qa_tfidf_plus_guidance_highconf_plus_finbert": "Q&A TF-IDF + guidance + FinBERT",
        "full_finbert_winner": "Full FinBERT winner",
        "pruned_core_finbert": "Pruned core FinBERT",
        "pruned_hybrid_finbert": "Pruned hybrid FinBERT",
        "pruned_mid20_finbert": "Pruned mid-20 FinBERT",
        "placebo_numeric_plus_qa_tfidf": "Placebo: numeric + Q&A TF-IDF",
        "prepared_tfidf_only": "Prepared TF-IDF only",
        "qa_tfidf_only": "Q&A TF-IDF only",
        "numeric_plus_prepared_tfidf": "Numeric + prepared TF-IDF",
        "numeric_plus_qa_tfidf": "Numeric + Q&A TF-IDF",
        "numeric_plus_prepared_and_qa_tfidf": "Numeric + prepared + Q&A TF-IDF",
    }
    return mapping.get(spec, spec)


def build_comparison_table() -> pd.DataFrame:
    baseline = load_json(ROOT / "outputs" / "models" / "baseline_v1" / "baseline_model_summary.json")
    finbert = load_json(ROOT / "outputs" / "models" / "finbert_v1" / "finbert_summary.json")
    pruned = load_json(ROOT / "outputs" / "models" / "finbert_pruned_v1" / "finbert_pruned_summary.json")

    keep_specs = {
        "baseline_text_price_with_surprise": ("Baseline", "Main baseline with numeric controls and VADER-style sentiment"),
        "numeric_plus_qa_tfidf_plus_guidance_highconf": ("Intermediate", "Best pre-FinBERT guidance-enhanced model"),
        "numeric_plus_qa_tfidf_plus_guidance_highconf_plus_finbert": ("Final candidate", "Best raw-accuracy classifier"),
        "full_finbert_winner": ("Final candidate", "Same as main FinBERT winner"),
        "pruned_core_finbert": ("Final candidate", "Best regression-oriented pruned variant"),
        "pruned_hybrid_finbert": ("Final candidate", "Best ROC AUC classifier"),
        "pruned_mid20_finbert": ("Pruning check", "Middle pruning variant"),
    }

    rows = []
    for summary in baseline + finbert + pruned:
        spec = summary["spec_name"]
        if spec not in keep_specs:
            continue
        label, note = keep_specs[spec]
        rows.append(
            {
                "Stage": label,
                "Model": short_name(spec),
                "Accuracy": round(summary["classification"]["accuracy"], 4),
                "ROC AUC": round(summary["classification"]["roc_auc"], 4),
                "R2": round(summary["regression"]["r2"], 4),
                "Note": note,
            }
        )
    df = pd.DataFrame(rows)
    return df


def plot_classification_progress() -> None:
    baseline = load_json(ROOT / "outputs" / "models" / "baseline_v1" / "baseline_model_summary.json")
    finbert = load_json(ROOT / "outputs" / "models" / "finbert_v1" / "finbert_summary.json")
    pruned = load_json(ROOT / "outputs" / "models" / "finbert_pruned_v1" / "finbert_pruned_summary.json")

    source = {item["spec_name"]: item for item in baseline + finbert + pruned}
    sequence = [
        ("baseline_text_price_with_surprise", "Baseline"),
        ("numeric_plus_qa_tfidf_plus_guidance_highconf", "Guidance"),
        ("numeric_plus_qa_tfidf_plus_guidance_highconf_plus_finbert", "FinBERT"),
        ("pruned_hybrid_finbert", "Pruned hybrid"),
    ]

    x = list(range(len(sequence)))
    auc = [source[s]["classification"]["roc_auc"] for s, _ in sequence]
    acc = [source[s]["classification"]["accuracy"] for s, _ in sequence]
    labels = [label for _, label in sequence]

    plt.figure(figsize=(10, 5.8))
    plt.plot(x, auc, marker="o", linewidth=2.5, color="#154c79", label="ROC AUC")
    plt.plot(x, acc, marker="s", linewidth=2.5, color="#c56b1f", label="Accuracy")
    for xi, yi in zip(x, auc):
        plt.text(xi, yi + 0.004, f"{yi:.3f}", ha="center", va="bottom", fontsize=9, color="#154c79")
    for xi, yi in zip(x, acc):
        plt.text(xi, yi - 0.012, f"{yi:.3f}", ha="center", va="top", fontsize=9, color="#c56b1f")
    plt.xticks(x, labels)
    plt.ylim(0.60, 0.77)
    plt.ylabel("Held-out performance")
    plt.title("Classification Performance Improved Across the Final Modeling Stages")
    plt.legend(frameon=False, loc="lower right")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG1, dpi=220, bbox_inches="tight")
    plt.close()


def plot_prepared_vs_qa_sections() -> None:
    section = load_json(ROOT / "outputs" / "models" / "tfidf_sections_v1" / "section_tfidf_model_summary.json")
    wanted = {
        "numeric_with_surprise": "Numeric baseline",
        "numeric_plus_prepared_tfidf": "Numeric + prepared",
        "numeric_plus_qa_tfidf": "Numeric + Q&A",
        "numeric_plus_prepared_and_qa_tfidf": "Numeric + both",
    }
    rows = [item for item in section if item["spec_name"] in wanted]
    rows.sort(key=lambda r: list(wanted).index(r["spec_name"]))
    labels = [wanted[r["spec_name"]] for r in rows]
    auc = [r["classification"]["roc_auc"] for r in rows]
    r2 = [r["regression"]["r2"] for r in rows]

    x = range(len(labels))
    width = 0.36
    plt.figure(figsize=(10, 5.8))
    plt.bar([i - width/2 for i in x], auc, width=width, color="#1f6f8b", label="ROC AUC")
    plt.bar([i + width/2 for i in x], r2, width=width, color="#d98e04", label="R²")
    for i, y in enumerate(auc):
        plt.text(i - width/2, y + 0.004, f"{y:.3f}", ha="center", va="bottom", fontsize=9)
    for i, y in enumerate(r2):
        plt.text(i + width/2, y + 0.004, f"{y:.3f}", ha="center", va="bottom", fontsize=9)
    plt.xticks(list(x), labels)
    plt.ylim(0.0, 0.80)
    plt.ylabel("Held-out performance")
    plt.title("Prepared Remarks and Q&A Contributed Differently")
    plt.legend(frameon=False, loc="upper left")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG2, dpi=220, bbox_inches="tight")
    plt.close()


def plot_final_tradeoffs() -> None:
    pruned = load_json(ROOT / "outputs" / "models" / "finbert_pruned_v1" / "finbert_pruned_summary.json")
    labels = [short_name(item["spec_name"]) for item in pruned]
    auc = [item["classification"]["roc_auc"] for item in pruned]
    acc = [item["classification"]["accuracy"] for item in pruned]
    r2 = [item["regression"]["r2"] for item in pruned]
    sizes = [500 + 5000 * max(v, 0) for v in r2]
    colors = ["#1f6f8b", "#4f772d", "#c56b1f", "#7b2cbf"]

    plt.figure(figsize=(9.5, 6))
    for label, x, y, s, c in zip(labels, auc, acc, sizes, colors):
        plt.scatter(x, y, s=s, color=c, alpha=0.78, edgecolor="white", linewidth=1.2)
        plt.text(x + 0.0007, y + 0.0007, label, fontsize=9)
    plt.xlabel("ROC AUC")
    plt.ylabel("Accuracy")
    plt.title("Tradeoffs Among the Final FinBERT-Based Candidate Models")
    plt.grid(alpha=0.25)
    plt.xlim(0.726, 0.7485)
    plt.ylim(0.68, 0.7025)
    plt.tight_layout()
    plt.savefig(FIG3, dpi=220, bbox_inches="tight")
    plt.close()


def plot_placebo_vs_main() -> None:
    placebo = load_json(ROOT / "outputs" / "models" / "placebo_falsification_v1" / "placebo_falsification_summary.json")
    finbert = load_json(ROOT / "outputs" / "models" / "finbert_v1" / "finbert_summary.json")
    placebo_map = {item["spec_name"]: item for item in placebo}
    finbert_map = {item["spec_name"]: item for item in finbert}
    labels = ["Placebo pre-event", "Main post-event"]
    auc = [
        placebo_map["placebo_numeric_plus_qa_tfidf"]["classification"]["roc_auc"],
        finbert_map["numeric_plus_qa_tfidf_plus_guidance_highconf_plus_finbert"]["classification"]["roc_auc"],
    ]
    acc = [
        placebo_map["placebo_numeric_plus_qa_tfidf"]["classification"]["accuracy"],
        finbert_map["numeric_plus_qa_tfidf_plus_guidance_highconf_plus_finbert"]["classification"]["accuracy"],
    ]

    x = range(len(labels))
    width = 0.34
    plt.figure(figsize=(8.8, 5.8))
    plt.bar([i - width/2 for i in x], auc, width=width, color="#0f4c5c", label="ROC AUC")
    plt.bar([i + width/2 for i in x], acc, width=width, color="#e36414", label="Accuracy")
    for i, y in enumerate(auc):
        plt.text(i - width/2, y + 0.01, f"{y:.3f}", ha="center", va="bottom", fontsize=9)
    for i, y in enumerate(acc):
        plt.text(i + width/2, y + 0.01, f"{y:.3f}", ha="center", va="bottom", fontsize=9)
    plt.xticks(list(x), labels)
    plt.ylim(0.45, 0.80)
    plt.ylabel("Held-out performance")
    plt.title("The Transcript Signal Was Much Stronger for Post-Event Targets Than for the Placebo")
    plt.legend(frameon=False, loc="upper left")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG4, dpi=220, bbox_inches="tight")
    plt.close()


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    comparison_df = build_comparison_table()
    comparison_df.to_csv(TABLE_PATH, index=False)
    save_markdown_table(comparison_df, TABLE_MD_PATH)
    plot_classification_progress()
    plot_prepared_vs_qa_sections()
    plot_final_tradeoffs()
    plot_placebo_vs_main()
    print(f"Wrote {OUTDIR}")


if __name__ == "__main__":
    main()
