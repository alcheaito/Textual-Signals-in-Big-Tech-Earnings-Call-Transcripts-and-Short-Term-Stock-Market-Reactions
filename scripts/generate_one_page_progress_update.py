#!/usr/bin/env python3
"""Generate a one-page Word version of the independent study progress update."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / ".vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

from docx import Document
from docx.shared import Inches, Pt


OUTPUT_PATH = ROOT / "docs" / "progress_log" / "One_Page_Progress_Update_May_2026.docx"


def add_bullet(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(style="List Bullet")
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run(text)
    run.font.size = Pt(10)


def main() -> None:
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.6)
    section.bottom_margin = Inches(0.6)
    section.left_margin = Inches(0.7)
    section.right_margin = Inches(0.7)

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10)

    title = doc.add_paragraph()
    title.paragraph_format.space_after = Pt(6)
    run = title.add_run("Independent Study Progress Update")
    run.bold = True
    run.font.size = Pt(13)

    meta = [
        "Project title: Textual Signals in Big Tech Earnings Call Transcripts and Short-Term Stock Market Reactions",
        "Student: Al Cheaito",
        "Supervisor: Taha Havakhor",
        "Date: May 14, 2026",
    ]
    for line in meta:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.add_run(line)

    sections = [
        (
            "Project objective",
            "This independent study examines whether the language used in Big Tech earnings calls helps explain short-term stock market reactions after earnings announcements, with emphasis on both direction and magnitude while controlling for market and earnings-related information.",
        ),
        (
            "Data collection and preparation completed",
            None,
        ),
        (
            "Modeling work completed",
            None,
        ),
        (
            "Preliminary findings",
            None,
        ),
        (
            "Current interpretation",
            "The strongest evidence so far suggests that management prepared remarks and analyst Q&A contribute differently to post-earnings market reactions. Q&A appears to contain more incremental information for predicting direction, while prepared remarks appear more informative for magnitude. Some extensions improve one split or one target without consistently improving every specification, so the current work is also focused on identifying which results are most stable and defensible.",
        ),
        (
            "Next steps",
            None,
        ),
    ]

    for heading, text in sections:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(heading)
        r.bold = True
        r.font.size = Pt(10.5)
        if text:
            body = doc.add_paragraph()
            body.paragraph_format.space_after = Pt(0)
            body.add_run(text)

        if heading == "Data collection and preparation completed":
            bullets = [
                "Built a call-level dataset covering 30 large technology firms.",
                "Final sample window: January 1, 2023 to March 31, 2026.",
                "Verified company universe, tickers, earnings-call dates, and transcript links.",
                "Collected stock price event-window data and earnings surprise variables.",
                "Processed transcripts into management prepared remarks and analyst Q&A.",
                "Current scale: 403 workbook rows, 390 processed transcript observations, and 380 observations with usable surprise controls in the modeling dataset.",
            ]
            for bullet in bullets:
                add_bullet(doc, bullet)
        elif heading == "Modeling work completed":
            bullets = [
                "Built baseline models using momentum, surprise controls, sentiment, transcript structure, and temporal change features.",
                "Compared prepared remarks and Q&A separately.",
                "Tested cleaned and lemmatized Q&A TF-IDF text models.",
                "Evaluated additional extensions including dictionary-style language features, Q&A structure features, event/surprise interactions, and rolling time-split robustness checks.",
            ]
            for bullet in bullets:
                add_bullet(doc, bullet)
        elif heading == "Preliminary findings":
            bullets = [
                "Prepared remarks and analyst Q&A appear to contain different types of information: Q&A is more useful for direction prediction, while prepared remarks appear more useful for explaining return magnitude.",
                "The modeling framework compares the two sections directly using section-level sentiment features and the within-call sentiment gap between Q&A and prepared remarks.",
                "A lemmatized Q&A TF-IDF model produced the strongest stable core classification result, with held-out ROC AUC around 0.72.",
                "A medium-size event-enhanced extension improved the best single held-out direction result to ROC AUC around 0.73, although rolling robustness checks showed that this gain is promising rather than uniformly stable.",
                "Quarter-over-quarter sentiment-change features were also tested. They help in simpler structured models, but their incremental value fades once richer Q&A lexical features are included.",
                "On return magnitude, tuned regression specifications reached held-out R-squared around 0.21.",
            ]
            for bullet in bullets:
                add_bullet(doc, bullet)
        elif heading == "Next steps":
            bullets = [
                "Build one additional higher-novelty feature branch based on prepared-remarks vs. Q&A divergence.",
                "Consolidate the strongest classification and regression specifications.",
                "Prepare the final written submission and supporting code package.",
            ]
            for bullet in bullets:
                add_bullet(doc, bullet)

    doc.save(OUTPUT_PATH)
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
