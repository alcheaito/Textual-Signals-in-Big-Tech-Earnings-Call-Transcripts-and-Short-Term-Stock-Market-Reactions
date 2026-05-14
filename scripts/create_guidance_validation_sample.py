#!/usr/bin/env python3
"""Create a stratified manual-validation sample for transcript-derived guidance labels."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = ROOT / "outputs" / "modeling_dataset_v8.csv"
OUTPUT_DIR = ROOT / "outputs" / "guidance_validation"
SAMPLE_PATH = OUTPUT_DIR / "guidance_validation_sample.csv"
SUMMARY_PATH = OUTPUT_DIR / "guidance_validation_summary.md"

SELECTED_IDS = [
    "MSFT-2026-Q1",
    "GOOGL-2025-Q3",
    "TSM-2025-Q3",
    "TSM-2025-Q4",
    "MU-2025-Q4",
    "MU-2026-Q1",
    "ORCL-2026-Q2",
    "ORCL-2026-Q3",
    "CRM-2026-Q2",
    "CRM-2026-Q3",
    "NOW-2025-Q3",
    "NOW-2025-Q4",
    "SNOW-2025-Q4",
    "PLTR-2025-Q2",
    "PLTR-2025-Q3",
    "CSCO-2026-Q1",
    "CRWD-2026-Q3",
    "CRWD-2026-Q4",
    "META-2022-Q4",
    "META-2023-Q2",
    "TSM-2024-Q1",
    "INTC-2025-Q2",
    "META-2023-Q4",
    "CRM-2025-Q1",
    "ADBE-2025-Q1",
    "INTU-2023-Q2",
    "GOOGL-2023-Q1",
    "AVGO-2024-Q2",
    "AMD-2024-Q1",
    "ASML-2023-Q2",
]

PROVISIONAL_REVIEW = {
    "MSFT-2026-Q1": ("Raised", "match", "Explicit upward FY26 growth expectation versus FY25."),
    "GOOGL-2025-Q3": ("Raised", "match", "CapEx expectation explicitly revised upward from prior estimate."),
    "TSM-2025-Q3": ("Raised", "match", "Lower expected margin dilution is a favorable upward revision."),
    "TSM-2025-Q4": ("Raised", "match", "Explicitly raised long-term AI accelerator revenue-growth forecast."),
    "MU-2025-Q4": ("Raised", "match", "Server-unit outlook revised upward from prior expectation."),
    "MU-2026-Q1": ("Raised", "match", "Server-unit outlook revised higher than previous call outlook."),
    "ORCL-2026-Q2": ("Raised", "match", "CapEx forecast revised upward versus after-Q1 forecast."),
    "ORCL-2026-Q3": ("Raised", "match", "Explicitly raising FY27 forecast."),
    "CRM-2026-Q2": ("Raised", "match", "Explicitly raising revenue / margin / cash-flow guidance."),
    "CRM-2026-Q3": ("Raised", "match", "Explicitly raising annual cash-flow guidance."),
    "NOW-2025-Q3": ("Raised", "match", "Direct statement that guidance is being raised again."),
    "NOW-2025-Q4": ("Unclear", "needs_check", "Snippet references previously raised guidance; current-raise evidence is not clear in snippet alone."),
    "SNOW-2025-Q4": ("Raised", "match", "Explicitly raising FY26 product revenue guidance."),
    "PLTR-2025-Q2": ("Raised", "match", "Explicitly raising full-year 2025 revenue guidance."),
    "PLTR-2025-Q3": ("Raised", "match", "Explicitly raising full-year 2025 revenue guidance again."),
    "CSCO-2026-Q1": ("Maintained", "mismatch", "Snippet says assumptions remain unchanged from prior guidance except tariff detail."),
    "CRWD-2026-Q3": ("Raised", "match", "Explicitly says FY26 revenue guidance was raised."),
    "CRWD-2026-Q4": ("Raised", "match", "Explicitly says FY27 ARR outlook is being raised."),
    "META-2022-Q4": ("Lowered", "match", "Explicitly lowered prior outlook range."),
    "META-2023-Q2": ("Lowered", "match", "Explicitly lowered prior forecast range."),
    "TSM-2024-Q1": ("Lowered", "match", "Explicitly lowered semiconductor-market forecast."),
    "INTC-2025-Q2": ("Lowered", "match", "Explicitly lowered CapEx guidance from beginning of year."),
    "META-2023-Q4": ("Maintained", "match", "Explicitly unchanged from prior outlook."),
    "CRM-2025-Q1": ("Maintained", "match", "Explicitly maintaining revenue guidance."),
    "ADBE-2025-Q1": ("Maintained", "match", "Explicitly reaffirming full-year guidance."),
    "INTU-2023-Q2": ("Maintained", "match", "Explicitly reaffirming fiscal guidance."),
    "GOOGL-2023-Q1": ("Raised", "match", "CapEx expectation revised upward relative to 2022 / prior discussion."),
    "AVGO-2024-Q2": ("Raised", "match", "Explicitly raising fiscal 2024 revenue guidance."),
    "AMD-2024-Q1": ("Raised", "match", "GPU revenue expectation revised upward from prior guidance."),
    "ASML-2023-Q2": ("Lowered", "mismatch", "Snippet revises expected growth down from prior communicated expectation."),
}


def load_rows() -> list[dict[str, str]]:
    with INPUT_PATH.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def build_sample(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    row_map = {row["Observation ID"]: row for row in rows}
    sample_rows: list[dict[str, str]] = []
    for obs_id in SELECTED_IDS:
        row = row_map[obs_id]
        provisional_label, provisional_status, note = PROVISIONAL_REVIEW[obs_id]
        sample_rows.append(
            {
                "Observation ID": obs_id,
                "Ticker": row["Ticker"],
                "Fiscal Year": row["Fiscal Year"],
                "Fiscal Quarter": row["Fiscal Quarter"],
                "Call Date": row["Call Date"],
                "Sample Stratum": "test_explicit_high" if row["Call Date"] >= "2025-07-31" else "training_explicit_stratified",
                "Extracted Guidance Label": row["guidance_direction_transcript"],
                "Extracted Confidence": row["guidance_confidence_transcript"],
                "Guidance Evidence Snippet": row["guidance_evidence_transcript"],
                "Provisional Manual Label": provisional_label,
                "Provisional Match Status": provisional_status,
                "Review Note": note,
            }
        )
    return sample_rows


def write_csv(rows: list[dict[str, str]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with SAMPLE_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(rows: list[dict[str, str]]) -> None:
    reviewed = [row for row in rows if row["Provisional Match Status"] in {"match", "mismatch"}]
    matches = sum(1 for row in reviewed if row["Provisional Match Status"] == "match")
    mismatches = sum(1 for row in reviewed if row["Provisional Match Status"] == "mismatch")
    needs_check = sum(1 for row in rows if row["Provisional Match Status"] == "needs_check")
    explicit_high = sum(1 for row in rows if row["Extracted Confidence"] == "high")
    lines = [
        "# Guidance Validation Sample",
        "",
        f"- Sample size: {len(rows)}",
        f"- High-confidence extracted labels in sample: {explicit_high}",
        f"- Provisional reviewed cases: {len(reviewed)}",
        f"- Provisional matches: {matches}",
        f"- Provisional mismatches: {mismatches}",
        f"- Needs additional source check: {needs_check}",
        (
            f"- Provisional agreement rate on reviewed cases: {matches / len(reviewed):.1%}"
            if reviewed
            else "- Provisional agreement rate on reviewed cases: n/a"
        ),
        "",
        "Notes:",
        "- This is a transcript-evidence-based provisional validation, not a filing-by-filing final audit.",
        "- The sample intentionally overweights explicit guidance-direction cases and held-out test-period observations because those matter most for the model branch.",
    ]
    SUMMARY_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    rows = load_rows()
    sample_rows = build_sample(rows)
    write_csv(sample_rows)
    write_summary(sample_rows)
    print(f"Wrote {SAMPLE_PATH}")
    print(f"Wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
