#!/usr/bin/env python3
"""Create or refresh the running Word document for project progress."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / ".vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

from docx import Document
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
from docx.shared import Pt


OUTPUT_PATH = ROOT / "docs" / "progress_log" / "Project Progress Log.docx"


def add_bullet(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(style="List Bullet")
    paragraph.add_run(text)


def add_number(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(style="List Number")
    paragraph.add_run(text)


def main() -> None:
    doc = Document()

    title = doc.add_paragraph()
    title.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    run = title.add_run("Project Progress Log")
    run.bold = True
    run.font.size = Pt(18)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    subtitle.add_run(
        "Big Tech Earnings Call Transcript Analysis and Post-Earnings Stock Reactions"
    ).italic = True

    doc.add_paragraph(
        "Purpose: This document records the project workflow, major decisions, data-collection "
        "steps, sources used, and implementation progress. It is intended to be updated as the "
        "project advances."
    )

    doc.add_heading("1. Project Scope", level=1)
    doc.add_paragraph(
        "The project examines whether language in Big Tech earnings call transcripts helps explain "
        "short-term stock price reactions after earnings announcements. The current working sample "
        "covers public technology firms with earnings calls dated from January 1, 2023 through "
        "March 31, 2026."
    )
    add_bullet(doc, "Primary focus: explain the direction and magnitude of post-earnings stock reactions.")
    add_bullet(doc, "Secondary focus: test whether transcript-based features can help predict positive vs. negative reactions.")
    add_bullet(doc, "Dataset unit: one row per earnings call.")

    doc.add_heading("2. Company Universe and Sample Construction", level=1)
    doc.add_paragraph(
        "The company universe was built around 30 large technology and technology-adjacent public firms, "
        "with emphasis on mega-cap platform companies, semiconductors, enterprise software, cybersecurity, "
        "and cloud infrastructure."
    )
    add_bullet(doc, "Initial workbook created with 30 recommended companies and data-collection columns.")
    add_bullet(doc, "All 30 companies were retained in the sample.")
    add_bullet(doc, "The original uniform FY 2023 to FY 2025 panel was later adjusted to a calendar-time inclusion rule.")
    add_bullet(doc, "Final inclusion rule currently used: include all earnings calls with call dates from 2023-01-01 to 2026-03-31.")
    add_bullet(doc, "Calendar-window tracking columns were added to the workbook to preserve both fiscal labels and actual event timing.")

    doc.add_heading("3. Data Collection Workflow Completed So Far", level=1)
    add_number(doc, "Built the master workbook and defined the required call-level fields.")
    add_number(doc, "Selected and confirmed the 30-company universe.")
    add_number(doc, "Filled company names, tickers, and base earnings-call rows.")
    add_number(doc, "Verified earnings dates and call dates company by company.")
    add_number(doc, "Collected transcript URLs, prioritizing quarter-specific Seeking Alpha transcript links where available.")
    add_number(doc, "Added verification notes and source tracking in the Verification Log tab.")
    add_number(doc, "Shifted the dataset from a universal fiscal panel to a calendar-time sample ending on March 31, 2026.")
    add_number(doc, "Added missing start-window and end-window calls so the sample reflects actual calls in the target time horizon.")
    add_number(doc, "Ran quality checks on high-risk offset-fiscal firms such as Salesforce, Snowflake, CrowdStrike, Oracle, Micron, Cisco, and Palo Alto Networks.")
    add_number(doc, "Downloaded historical price data from Yahoo Finance and filled the event-window price columns for all workbook rows.")

    doc.add_heading("4. Sources Used", level=1)
    doc.add_paragraph(
        "Multiple source types were used to build and verify the dataset. The combination was chosen "
        "to balance reproducibility, direct company sourcing, and transcript availability."
    )
    add_bullet(doc, "Official investor relations pages and earnings press releases for earnings dates, call dates, and call timing.")
    add_bullet(doc, "Seeking Alpha quarter-specific transcript pages for earnings call transcripts.")
    add_bullet(doc, "In a small number of earlier cleanup cases, transcript URLs were user-corrected manually during QA.")
    add_bullet(doc, "Yahoo Finance via the yfinance Python package for historical daily stock prices.")
    add_bullet(doc, "QQQ currently used as the benchmark for abnormal-return calculations.")

    doc.add_heading("5. Transcript Source Notes", level=1)
    doc.add_paragraph(
        "Transcript collection primarily relied on Seeking Alpha transcript pages because they provide "
        "consistent quarter-specific transcript URLs across most companies in the sample."
    )
    add_bullet(doc, "For many companies, transcript URLs were linked directly from Seeking Alpha symbol transcript pages.")
    add_bullet(doc, "Where a direct transcript page was not obvious at first, quarter-specific links were added later during QA.")
    add_bullet(doc, "Some companies with offset fiscal years required extra care because transcript titles reflect company fiscal years rather than calendar-year timing.")
    add_bullet(doc, "Salesforce was cleaned up separately so its rows now use actual company fiscal labels.")

    doc.add_heading("6. Transcript Processing Pilot", level=1)
    doc.add_paragraph(
        "A first transcript-processing pilot has now been run on Apple and Microsoft using manually "
        "saved transcript PDFs. The goal of the pilot is to confirm that raw transcript files can be "
        "stored locally, converted to text, and split into management prepared remarks and analyst Q&A."
    )
    add_bullet(doc, "Local transcript folders were created by company and fiscal year under data/transcripts.")
    add_bullet(doc, "Apple and Microsoft PDF transcript files were renamed and organized to match workbook observation IDs.")
    add_bullet(doc, "A local Python script now extracts text from saved PDFs and splits transcripts into raw text, prepared remarks, and Q&A files.")
    add_bullet(doc, "The split logic now looks for actual Q&A transition markers rather than relying only on the operator intro.")
    add_bullet(doc, "Transcript split audit files are now written to each processed company folder.")
    add_bullet(doc, "The pilot also revealed that some saved PDFs are only short webpage captures rather than full transcript files.")
    add_bullet(doc, "Those incomplete files are now flagged in the audit instead of being silently treated as valid transcript text.")

    doc.add_heading("7. First-Pass Text Feature Engineering", level=1)
    doc.add_paragraph(
        "A first basic text-feature table has now been built from the separated transcript files. "
        "This step converts each earnings call into one modeling row with section-level size and "
        "structure features before adding sentiment, topics, or more advanced language measures."
    )
    add_bullet(doc, "Input files used: prepared remarks and Q&A text files created from the transcript PDFs.")
    add_bullet(doc, "The first-pass feature table includes call identifiers, section paths, word counts, character counts, sentence counts, and Q&A share of total words.")
    add_bullet(doc, "The current table also includes simple section structure features such as question-turn and answer-turn counts within Q&A.")
    add_bullet(doc, "A light text cleanup step removes page footers, Seeking Alpha artifacts, timestamps, and repeated page metadata before counting features.")
    add_bullet(doc, "Output file created: outputs/text_features/basic_text_features.csv")
    add_bullet(doc, "Current row count in the basic text feature table: 390 transcript observations.")

    doc.add_heading("8. Price Data Workflow", level=1)
    doc.add_paragraph(
        "Daily price data is now populated through Yahoo Finance using a local Python script. "
        "The script reads the workbook, downloads historical price series, and fills the price "
        "columns for each earnings-call observation."
    )
    add_bullet(doc, "Tool used: yfinance")
    add_bullet(doc, "Benchmark currently used: QQQ")
    add_bullet(doc, "Fields filled: Close T-5, T-3, T-1, T0, T+1, T+2")
    add_bullet(doc, "Return fields filled: Pre Return 1D/3D/5D, Post Return 1D/2D, Benchmark Return T0 to T+1, Abnormal Return 1D, Binary Label 1D")
    add_bullet(doc, "Before-market and after-market calls are handled differently when calculating post-event returns.")
    add_bullet(doc, "The T-based price fields use trading-session offsets, not calendar-day offsets.")
    add_bullet(doc, "Example: T-3 means 3 trading sessions before the call date, so it may land 5 calendar days earlier if a weekend is crossed.")
    add_bullet(doc, "This convention was kept because event-study style finance analysis is normally defined on trading days rather than calendar days.")

    doc.add_heading("9. Current Status", level=1)
    add_bullet(doc, "Workbook contains 403 earnings-call rows.")
    add_bullet(doc, "Transcript URLs and earnings-call dates are populated.")
    add_bullet(doc, "Price data has been filled for all 403 rows.")
    add_bullet(doc, "Salesforce has been normalized to actual fiscal labels.")
    add_bullet(doc, "High-risk offset-fiscal names have received extra QA review.")
    add_bullet(doc, "All 30 companies have now completed the transcript-separation stage.")
    add_bullet(doc, "A first-pass basic text feature table has been created for 390 transcript observations.")

    doc.add_heading("10. Remaining Work", level=1)
    add_number(doc, "Review the basic text feature table and decide which size and structure features should be retained as controls.")
    add_number(doc, "Build the next feature layer for sentiment, section-level tone, and tone differences between prepared remarks and Q&A.")
    add_number(doc, "Consider adding richer textual features such as topic structure, uncertainty language, or embeddings if needed.")
    add_number(doc, "Review or complete any remaining placeholder source fields such as generic IR hub links or quarter-ended notes.")
    add_number(doc, "Prepare the final modeling dataset for regression and classification analysis.")

    doc.add_heading("11. Files Created for the Workflow", level=1)
    add_bullet(doc, "Workbook: data/Big_Tech_Earnings_Call_Analysis_Template.xlsx")
    add_bullet(doc, "Price script: scripts/fetch_yahoo_price_data.py")
    add_bullet(doc, "Transcript split script: scripts/split_transcript_pdfs.py")
    add_bullet(doc, "Basic text feature script: scripts/extract_basic_text_features.py")
    add_bullet(doc, "Basic text feature output: outputs/text_features/basic_text_features.csv")
    add_bullet(doc, "Price workflow note: docs/PRICE_DATA_WORKFLOW.md")
    add_bullet(doc, "Progress log: docs/progress_log/Project Progress Log.docx")

    doc.save(OUTPUT_PATH)
    print(f'Wrote {OUTPUT_PATH}')


if __name__ == "__main__":
    main()
