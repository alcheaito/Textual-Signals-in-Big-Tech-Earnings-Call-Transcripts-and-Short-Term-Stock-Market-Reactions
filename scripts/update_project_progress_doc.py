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
    add_number(doc, "Review the first-pass sentiment layer and decide whether to retain the current chunked VADER approach as the baseline sentiment specification.")
    add_number(doc, "Review the temporal change layer and decide which quarter-over-quarter change variables should be retained in the core modeling specification.")
    add_number(doc, "Consider adding richer textual features such as topic structure, uncertainty language, TF-IDF features, or embeddings if needed.")
    add_number(doc, "Review or complete any remaining placeholder source fields such as generic IR hub links or quarter-ended notes.")
    add_number(doc, "Prepare the final modeling dataset for regression and classification analysis.")

    doc.add_heading("11. Files Created for the Workflow", level=1)
    add_bullet(doc, "Workbook: data/Big_Tech_Earnings_Call_Analysis_Template.xlsx")
    add_bullet(doc, "Price script: scripts/fetch_yahoo_price_data.py")
    add_bullet(doc, "Transcript split script: scripts/split_transcript_pdfs.py")
    add_bullet(doc, "Basic text feature script: scripts/extract_basic_text_features.py")
    add_bullet(doc, "Basic text feature output: outputs/text_features/basic_text_features.csv")
    add_bullet(doc, "Sentiment feature script: scripts/extract_sentiment_features.py")
    add_bullet(doc, "Temporal feature script: scripts/extract_temporal_text_features.py")
    add_bullet(doc, "Feature-layer merge script: scripts/merge_text_feature_layers.py")
    add_bullet(doc, "Dictionary-style language feature script: scripts/extract_dictionary_features.py")
    add_bullet(doc, "Sentiment feature output: outputs/text_features/layers/02_sentiment_features.csv")
    add_bullet(doc, "Merged text feature table: outputs/text_features/text_features_v1.csv")
    add_bullet(doc, "Temporal feature output: outputs/text_features/layers/03_temporal_change_features.csv")
    add_bullet(doc, "Merged text feature table with temporal layer: outputs/text_features/text_features_v2.csv")
    add_bullet(doc, "Dictionary-style feature output: outputs/text_features/layers/04_dictionary_features.csv")
    add_bullet(doc, "Merged text feature table with dictionary layer: outputs/text_features/text_features_v3.csv")
    add_bullet(doc, "Baseline model script: scripts/run_baseline_models.py")
    add_bullet(doc, "TF-IDF model comparison script: scripts/run_tfidf_models.py")
    add_bullet(doc, "Dictionary feature model comparison script: scripts/run_dictionary_feature_models.py")
    add_bullet(doc, "Baseline model outputs: outputs/models/baseline_v1/")
    add_bullet(doc, "TF-IDF model outputs: outputs/models/tfidf_v1/")
    add_bullet(doc, "Dictionary feature model outputs: outputs/models/dictionary_features_v1/")
    add_bullet(doc, "Price workflow note: docs/PRICE_DATA_WORKFLOW.md")
    add_bullet(doc, "Progress log: docs/progress_log/Project Progress Log.docx")

    doc.add_heading("12. Sentiment Feature Engineering Update", level=1)
    doc.add_paragraph(
        "A first-pass transcript sentiment layer has now been built for all separated transcript "
        "observations. The initial attempt used document-level VADER scores on whole prepared-remarks "
        "and Q&A sections, but this produced near-saturated values close to 1.0 for almost every call, "
        "which offered too little variation for useful modeling."
    )
    add_bullet(doc, "The final baseline approach uses chunked VADER scoring instead of one score for the entire section.")
    add_bullet(doc, "Each prepared-remarks and Q&A section is split into smaller sentence-based chunks before sentiment is scored.")
    add_bullet(doc, "Chunk-level sentiment values are then aggregated back to the section level using word-count weighting.")
    add_bullet(doc, "This preserves the overall positive tone typical of earnings calls while creating more useful variation across calls and between sections.")
    add_bullet(doc, "Validation batches of 25 rows and 100 rows were run before the full 390-row layer was generated.")
    add_bullet(doc, "Final sentiment output file created: outputs/text_features/layers/02_sentiment_features.csv")
    add_bullet(doc, "Merged modeling-ready text feature table created: outputs/text_features/text_features_v1.csv")

    doc.add_heading("13. Temporal Change Feature Engineering Update", level=1)
    doc.add_paragraph(
        "A quarter-over-quarter change layer has now been built from the merged text feature table. "
        "This step compares each earnings call with the same company's previous in-sample call so the "
        "dataset can capture changes in tone, transcript size, and section balance instead of only "
        "static levels."
    )
    add_bullet(doc, "Temporal features were calculated from text_features_v1.csv and written as a separate layer file.")
    add_bullet(doc, "Each row now records whether a prior in-sample call exists, the prior call date, days since the prior call, and the within-company call sequence number.")
    add_bullet(doc, "For first calls in the sample window, temporal delta fields are left blank rather than forced to zero.")
    add_bullet(doc, "Delta features include quarter-over-quarter changes in prepared-remarks sentiment, Q&A sentiment, full-call sentiment, transcript length, Q&A share, and Q&A turn counts.")
    add_bullet(doc, "Percent-change versions were also created for selected features such as section word counts and sentiment scores.")
    add_bullet(doc, "Temporal layer output file created: outputs/text_features/layers/03_temporal_change_features.csv")
    add_bullet(doc, "Merged temporal-aware modeling table created: outputs/text_features/text_features_v2.csv")

    doc.add_heading("14. First Modeling Pass and TF-IDF Comparison", level=1)
    doc.add_paragraph(
        "A first end-to-end modeling pass has now been completed using the merged modeling dataset. "
        "The initial baseline models used numeric market controls, sentiment features, and temporal "
        "change features. A second comparison then added TF-IDF text features from the cleaned "
        "combined transcript text to test whether raw lexical information improves predictive performance."
    )
    add_bullet(doc, "Baseline numeric-only and baseline numeric-plus-surprise models were estimated first using chronological train/test splits.")
    add_bullet(doc, "A separate TF-IDF comparison workflow was then run with three model families: numeric-only with surprise controls, TF-IDF-only, and numeric plus TF-IDF with surprise controls.")
    add_bullet(doc, "The TF-IDF-only model underperformed the numeric baseline, which suggests that text alone is not sufficient in this first-pass setup.")
    add_bullet(doc, "The combined numeric plus TF-IDF specification performed best on direction prediction and modestly improved regression error metrics relative to the numeric-only surprise-control model.")
    add_bullet(doc, "This is encouraging because it suggests transcript wording may add information when combined with market and earnings-surprise controls rather than used in isolation.")
    add_bullet(doc, "A useful caveat emerged from the TF-IDF inspection: some top-weighted terms were company names or quarter labels, indicating that the next refinement should further clean or filter tokens that may reflect identity or period markers rather than genuine economic language.")
    add_bullet(doc, "A follow-up cleaned TF-IDF pass was then run with explicit filtering for company names, executive names, and quarter/date-style tokens.")
    add_bullet(doc, "The cleaned TF-IDF results remained better than the numeric-only surprise-control baseline, which strengthens the argument that transcript wording adds signal beyond obvious identity markers.")

    doc.add_heading("15. Iteration 1: Separate Prepared-Remarks vs Q&A TF-IDF", level=1)
    doc.add_paragraph(
        "The first refinement iteration after the cleaned combined-text TF-IDF pass separated prepared remarks and Q&A into different text channels. "
        "This was motivated directly by the research question, since the project aims to compare whether management prepared remarks and analyst Q&A carry different informational value."
    )
    add_bullet(doc, "A section-specific TF-IDF comparison workflow was created with prepared-only, Q&A-only, numeric-plus-prepared, numeric-plus-Q&A, and numeric-plus-both-section specifications.")
    add_bullet(doc, "Prepared-remarks TF-IDF alone performed somewhat better than Q&A TF-IDF alone, but both text-only section models remained weak relative to the numeric baseline.")
    add_bullet(doc, "When combined with numeric controls, prepared-remarks TF-IDF produced the strongest regression fit, while Q&A TF-IDF produced the strongest direction-classification accuracy.")
    add_bullet(doc, "This is a meaningful project result because it suggests the two sections may contribute different kinds of signal rather than one section dominating across every target.")
    add_bullet(doc, "A combined prepared-plus-Q&A specification remained competitive, but did not clearly dominate both section-specific models at the same time.")

    doc.add_heading("16. Iteration 2: Preprocessing Upgrade and Lemmatization", level=1)
    doc.add_paragraph(
        "The second refinement iteration focused on stronger text preprocessing. Because the workspace initially blocked direct WordNet downloads, "
        "a fallback rule-based normalization pass was prepared first. After enabling an external download step, the project then moved to true POS-aware "
        "WordNet lemmatization through NLTK so the preprocessing upgrade could be evaluated more seriously."
    )
    add_bullet(doc, "A batched execution strategy was adopted because the lemmatized section-TF-IDF runs were materially slower than the earlier cleaned TF-IDF models.")
    add_bullet(doc, "The first batch compared the numeric surprise-control baseline with the lemmatized numeric-plus-prepared-remarks TF-IDF specification.")
    add_bullet(doc, "In that batch, prepared-remarks lemmatization preserved the classification improvement over the numeric baseline but did not improve the regression fit relative to the earlier non-lemmatized prepared-remarks section model.")
    add_bullet(doc, "This suggests the preprocessing upgrade may help lexical cleanup and interpretability without automatically improving every target metric.")
    add_bullet(doc, "A second batch then evaluated the lemmatized numeric-plus-Q&A TF-IDF specification against the same numeric baseline.")
    add_bullet(doc, "In the Q&A batch, lemmatization improved classification ROC AUC relative to the earlier non-lemmatized Q&A section model and modestly improved the regression metrics as well.")
    add_bullet(doc, "Taken together, the preprocessing upgrade appears more helpful for the Q&A channel than for the prepared-remarks channel, which is itself a useful project insight.")

    doc.add_heading("17. Iteration 3: Interpretable Dictionary-Style Language Features", level=1)
    doc.add_paragraph(
        "The third refinement iteration added interpretable dictionary-style text features so the "
        "project can test economically meaningful language categories instead of relying only on "
        "sentiment and TF-IDF representations. This was designed to strengthen both interpretability "
        "and the eventual write-up under the novelty and implications parts of the grading rubric."
    )
    add_bullet(doc, "A new feature layer was built from lemmatized prepared-remarks and Q&A text using six language categories: uncertainty, forward-looking language, demand, supply, profitability, and AI/innovation.")
    add_bullet(doc, "For each category, the dataset now records prepared-remarks share, Q&A share, total-call share, and the Q&A-minus-prepared contrast share.")
    add_bullet(doc, "The full dictionary layer was generated for all 390 transcript observations and merged into a new modeling-ready text feature table, text_features_v3.csv.")
    add_bullet(doc, "A follow-up model comparison evaluated three specifications: the numeric surprise-control baseline, a baseline plus total-call dictionary shares, and a baseline plus section-specific dictionary shares.")
    add_bullet(doc, "The section-specific dictionary model improved classification accuracy relative to the baseline, while the total-share dictionary model slightly improved regression fit.")
    add_bullet(doc, "More specifically, the baseline surprise-control model achieved about 0.605 classification accuracy and 0.181 R-squared, the total-share dictionary model reached about 0.195 R-squared, and the section-specific dictionary model reached about 0.645 classification accuracy with about 0.199 R-squared.")
    add_bullet(doc, "This suggests interpretable language categories may add modest incremental value, but the gain appears to differ by target: section detail helps direction prediction more, while aggregate category exposure helps return-explanation metrics somewhat more.")
    add_bullet(doc, "A stricter follow-up test then added only Q&A-side dictionary features to the strongest lemmatized Q&A TF-IDF model to check whether the interpretable categories provided incremental lift on top of the best text backbone.")
    add_bullet(doc, "That add-on test reduced performance rather than improving it: classification ROC AUC fell from about 0.722 in the Q&A TF-IDF model to about 0.682 after the Q&A dictionary features were added, and regression R-squared also declined.")
    add_bullet(doc, "The practical conclusion is that dictionary features remain useful for interpretation and supporting analysis, but they should not replace or be blindly layered onto the strongest Q&A TF-IDF predictive specification.")

    doc.add_heading("18. Iteration 4: Richer Q&A Structure Features", level=1)
    doc.add_paragraph(
        "A fourth refinement iteration added richer Q&A structure features in an attempt to capture "
        "how the interaction unfolds, rather than only what words appear. This was motivated by the "
        "idea that Q&A dynamics such as analyst concentration, question length, answer length, and "
        "the balance between analyst and management speaking time may contain signal not captured by "
        "sentiment or lexical features alone."
    )
    add_bullet(doc, "A dedicated Q&A structure layer was created using speaker-block parsing across the saved transcript text files.")
    add_bullet(doc, "Management speakers were identified from the prepared-remarks section and then used to classify Q&A blocks as analyst versus management contributions.")
    add_bullet(doc, "The new structure layer includes unique analyst count, analyst and management block counts, analyst and management word totals, average and median question length, average and median answer length, analyst concentration, and analyst-versus-management dialogue ratios.")
    add_bullet(doc, "The structure layer was generated for all 390 transcript observations and merged into a new modeling dataset, modeling_dataset_v3.csv.")
    add_bullet(doc, "A focused comparison then tested whether these Q&A structure features improved the strongest lemmatized Q&A TF-IDF model.")
    add_bullet(doc, "The result was negative for the main predictive path: the Q&A TF-IDF model alone achieved about 0.722 ROC AUC, while the Q&A TF-IDF plus structure model fell to about 0.672 ROC AUC and also produced a weaker regression fit.")
    add_bullet(doc, "This suggests that the current structure features may still be valuable descriptively, but in this form they do not improve the project's strongest predictive specification.")

    doc.add_heading("19. Iteration 5: Regularized Tuning of the Strongest Q&A TF-IDF Path", level=1)
    doc.add_paragraph(
        "After the feature-engineering add-on iterations failed to improve the strongest predictive path, "
        "the next refinement step shifted to regularized model tuning on the best existing lemmatized Q&A "
        "TF-IDF specification. The goal was to improve predictive performance without changing the core "
        "feature representation again."
    )
    add_bullet(doc, "A time-respecting train/validation/test procedure was used so that model selection still respected chronology rather than using a random split.")
    add_bullet(doc, "Within the training window, the classifier was tuned across logistic regression and linear SVM candidates using validation ROC AUC as the primary selection criterion.")
    add_bullet(doc, "The regression side of the same Q&A TF-IDF path was tuned separately using a small Ridge alpha grid and validation R-squared / MAE tradeoffs.")
    add_bullet(doc, "The selected classifier was a linear SVM with C equal to about 1.0, while the selected regression regularization strength was a Ridge alpha of about 4.0.")
    add_bullet(doc, "This tuning pass did not improve the project's strongest classification result. The tuned classifier reached about 0.686 ROC AUC on the held-out test window, which is below the earlier untuned lemmatized Q&A TF-IDF result of about 0.722 ROC AUC.")
    add_bullet(doc, "However, the tuning pass did improve the regression side, lifting held-out R-squared to about 0.214 and slightly improving RMSE and MAE relative to the earlier Q&A TF-IDF setup.")
    add_bullet(doc, "The practical implication is that tuning appears more helpful for explaining return magnitude than for predicting return direction in the current specification, so the untuned lemmatized Q&A TF-IDF classifier remains the best direction model found so far.")

    doc.add_heading("20. Iteration 6: Medium-Size Event and Surprise Interaction Batch", level=1)
    doc.add_paragraph(
        "A final refinement branch returned to the proposal's core event-study logic and tested whether a medium-size set of event and surprise interaction features "
        "could improve the strongest Q&A TF-IDF classifier without creating the instability of the earlier oversized event block."
    )
    add_bullet(doc, "A leaner event-enhanced modeling dataset was built by adding call-timing flags, beat/miss-style surprise indicators, and a focused set of Q&A sentiment-by-surprise interaction terms.")
    add_bullet(doc, "The retained event variables were intentionally limited to a middle set rather than a tiny or bloated set: after-market and before-market timing flags, dual-beat and any-miss indicators, and four interaction terms linking Q&A sentiment measures to EPS and revenue surprise.")
    add_bullet(doc, "This medium-size event batch was then tested directly against the same Q&A TF-IDF baseline used in earlier comparisons.")
    add_bullet(doc, "This was the first event-enhancement branch that clearly improved the strongest classification path: held-out ROC AUC increased from about 0.722 in the baseline lemmatized Q&A TF-IDF model to about 0.733, while classification accuracy also improved from about 0.658 to about 0.671.")
    add_bullet(doc, "The strongest non-text contributors in this improved classification model included the dual-beat indicator, the any-miss indicator, and Q&A sentiment interactions with surprise variables, which is conceptually aligned with the project's question of whether transcript language adds value in the context of the underlying earnings news.")
    add_bullet(doc, "The tradeoff is that the medium event batch weakened the regression side relative to the plain Q&A TF-IDF specification, so the new event-enhanced model is best understood as the strongest direction-classification model rather than the strongest return-magnitude model.")
    add_bullet(doc, "A follow-up rolling robustness check then compared the plain Q&A TF-IDF classifier and the event-enhanced Q&A TF-IDF classifier across four chronological test windows rather than one held-out split.")
    add_bullet(doc, "That robustness pass showed the event-enhanced model was not a universal improvement: it improved ROC AUC in 2 of the 4 rolling splits and underperformed in the other 2, leaving the average ROC AUC across splits essentially unchanged relative to the plain Q&A TF-IDF model.")
    add_bullet(doc, "This means the single-split improvement to about 0.733 ROC AUC is promising but not yet fully stable, so the event-enhanced classifier should be described as a promising extension rather than an unquestioned replacement for the plain Q&A TF-IDF direction model.")

    doc.add_heading("21. Iteration 7: Temporal Sentiment Ablation", level=1)
    doc.add_paragraph(
        "A focused ablation test was then run to answer one of the proposal's central design questions directly: "
        "do changes in sentiment versus the prior quarter add value beyond static sentiment levels?"
    )
    add_bullet(doc, "The ablation compared static-sentiment-only models against static-plus-temporal-sentiment models in both a numeric-only setting and a numeric-plus-Q&A-TF-IDF setting.")
    add_bullet(doc, "In the numeric-only setting, the temporal sentiment features improved classification performance relative to static sentiment alone, lifting ROC AUC from about 0.668 to about 0.679 and accuracy from about 0.579 to about 0.605.")
    add_bullet(doc, "However, that improvement came with weaker regression performance in the numeric-only setup, suggesting the temporal sentiment deltas helped direction more than magnitude there.")
    add_bullet(doc, "In the stronger Q&A-TF-IDF setting, the temporal sentiment features did not improve the classification result at all: ROC AUC stayed at about 0.722 while accuracy fell slightly from about 0.671 to about 0.658.")
    add_bullet(doc, "The Q&A-TF-IDF regression result also worsened when temporal sentiment deltas were added, with R-squared falling from about 0.217 to about 0.185.")
    add_bullet(doc, "The practical conclusion is that quarter-over-quarter sentiment changes do matter in simpler structured models, but their incremental value appears to be absorbed once the richer Q&A lexical representation is already included.")

    doc.add_heading("22. Iteration 8: Prepared-Remarks vs. Q&A Divergence Features", level=1)
    doc.add_paragraph(
        "A higher-novelty feature branch was then tested based on the idea that the gap between management's scripted prepared remarks and the analyst-driven Q&A "
        "may itself contain information. Rather than treating the two sections only as separate inputs, this iteration explicitly measured how similar or dissimilar "
        "they were within the same call."
    )
    add_bullet(doc, "A section-divergence feature layer was built using lexical overlap and cosine-similarity measures between prepared remarks and Q&A for each earnings call.")
    add_bullet(doc, "The main features included Jaccard similarity, overlap shares, unique-token shares, cosine similarity, and cosine divergence between the two sections.")
    add_bullet(doc, "This divergence layer was merged into a new modeling dataset and tested directly on top of the strongest Q&A TF-IDF baseline.")
    add_bullet(doc, "The result did not improve the main predictive specification. Held-out ROC AUC fell from about 0.722 in the plain Q&A TF-IDF model to about 0.703 after divergence features were added, and regression fit also weakened.")
    add_bullet(doc, "Even though the branch did not improve predictive performance, it still provides a useful conceptual extension because it operationalizes one of the more novel hypotheses in the project: whether analyst-driven discussion departs meaningfully from management's prepared narrative.")

    doc.add_heading("23. Iteration 9: Early-Q&A Exchange Features", level=1)
    doc.add_paragraph(
        "The next novelty-focused branch tested whether the earliest analyst-management interaction "
        "within Q&A carries special informational value. Rather than relying on broad full-section "
        "Q&A structure, this iteration isolated the first one-to-three analyst questions and the "
        "immediate management responses to see whether the opening exchange is especially informative."
    )
    add_bullet(doc, "A new early-Q&A feature layer was built by parsing Q&A speaker blocks into analyst-question and management-answer exchanges.")
    add_bullet(doc, "The layer records the number of exchanges, first-question and first-answer word counts, first-question punctuation intensity, first-question and first-answer sentiment, answer-minus-question sentiment gaps, and aggregated versions of the same measures over the first three exchanges.")
    add_bullet(doc, "This branch was designed to be more mechanism-oriented than the broader Q&A structure iteration, since the first analyst questions often reflect the market's most immediate concerns after the earnings release.")
    add_bullet(doc, "The early-Q&A features were merged into a new modeling dataset and tested directly on top of the strongest lemmatized Q&A TF-IDF baseline.")
    add_bullet(doc, "The result was negative for the main predictive path. Held-out classification accuracy fell from about 0.658 in the plain Q&A TF-IDF model to about 0.592 with the early-Q&A layer, while ROC AUC fell from about 0.722 to about 0.627.")
    add_bullet(doc, "The regression side also weakened, with held-out R-squared declining from about 0.185 to about 0.133 and error metrics worsening modestly.")
    add_bullet(doc, "The practical conclusion is that the early-exchange idea is conceptually interesting and still useful for the novelty trail, but in its current form it does not strengthen the project's best predictive specification.")

    doc.add_heading("24. Iteration 10: Heterogeneous-Effect Tests by Event Context", level=1)
    doc.add_paragraph(
        "A stronger novelty-and-rigor branch then tested whether the value of transcript language depends on event context rather than assuming one uniform text effect across all earnings calls. "
        "This follows directly from the idea that language may matter most when the hard numbers are less straightforward or when the market has less time to digest the release before the call."
    )
    add_bullet(doc, "The heterogeneous-effect test compared the numeric surprise-control baseline directly against the plain lemmatized Q&A TF-IDF model across several held-out event-context subgroups rather than only on the full test set.")
    add_bullet(doc, "The main subgroup definitions were after-market calls, before-market calls, dual-beat events, any-miss events, and mixed-surprise events in which EPS and revenue signals moved in different directions.")
    add_bullet(doc, "Across the full held-out test window, the Q&A TF-IDF model retained its earlier average advantage over the numeric baseline, lifting accuracy from about 0.605 to about 0.658 and ROC AUC from about 0.679 to about 0.722.")
    add_bullet(doc, "The subgroup results suggest the text signal may be more valuable in certain contexts. In the after-market subset, ROC AUC improved from about 0.591 in the numeric baseline to about 0.648 in the Q&A text model.")
    add_bullet(doc, "In the any-miss subset, the Q&A text model also improved both classification accuracy and ROC AUC relative to the numeric baseline, although that subset is small and should be interpreted cautiously.")
    add_bullet(doc, "The mixed-surprise subgroup produced the strongest directional lift in raw accuracy, but that subgroup is extremely small, so it should be treated as suggestive rather than conclusive.")
    add_bullet(doc, "Before-market calls were too few and too easy in the held-out split to support a meaningful incremental text conclusion, since both models already performed near perfectly there.")
    add_bullet(doc, "This branch is useful because it gives the project a more refined conclusion: transcript language does not necessarily help equally everywhere, and the Q&A signal appears more relevant in selected event contexts such as after-market or less clean earnings-news situations.")

    doc.add_heading("25. Iteration 11: Placebo / Falsification Checks", level=1)
    doc.add_paragraph(
        "A falsification branch was then run to test whether the main transcript setup appears to predict a target that it should not plausibly explain well. "
        "The logic is straightforward: if the same Q&A text model also appears strong on a pre-event return target, that would weaken the interpretation that the main signal is tied specifically to post-earnings information."
    )
    add_bullet(doc, "The placebo target used the pre-event one-day return rather than the post-event abnormal return, with a parallel binary direction label based on whether the pre-event return was positive.")
    add_bullet(doc, "The same broad modeling structure was reused for the placebo test: a numeric-only specification and a numeric-plus-Q&A-TF-IDF specification estimated on the same chronological split design.")
    add_bullet(doc, "The placebo results were weak, which is a good outcome for credibility. The numeric-only placebo classifier produced about 0.498 ROC AUC, essentially no better than chance, and the Q&A-TF-IDF placebo classifier only rose to about 0.522 ROC AUC.")
    add_bullet(doc, "The placebo regression results were also weak, with near-zero or slightly negative R-squared values in both specifications.")
    add_bullet(doc, "This matters because it suggests the main post-event text signal is not simply a generic company-style artifact that predicts everything. Instead, the transcript setup appears much more relevant for the post-earnings reaction targets than for a pre-event placebo target.")

    doc.add_heading("26. Iteration 12: Question-Answer Alignment and Evasiveness Features", level=1)
    doc.add_paragraph(
        "A further novelty-oriented branch then tested whether the quality of management's response to analyst questions carries incremental information beyond raw Q&A wording. "
        "Instead of treating Q&A only as a bag of words, this iteration measured how closely management answers align with the content of analyst questions, with the idea that low alignment may reflect evasiveness, deflection, or a shift away from the issue being raised."
    )
    add_bullet(doc, "A new alignment layer was built from analyst-question and management-answer exchanges reconstructed from the speaker-parsed Q&A transcripts.")
    add_bullet(doc, "The main features included TF-IDF cosine similarity between each question and its answer, divergence measures, answer-to-question length ratios, and low-alignment long-answer counts.")
    add_bullet(doc, "These features were summarized for the first exchange, the first three exchanges, and the full Q&A sequence so the model could test both early-call evasiveness and broader answer quality.")
    add_bullet(doc, "The alignment/evasiveness layer was then tested directly on top of the strongest plain Q&A TF-IDF specification.")
    add_bullet(doc, "The result did not improve the model. Held-out ROC AUC fell from about 0.722 in the plain Q&A TF-IDF model to about 0.665 after the alignment features were added, while accuracy declined from about 0.658 to about 0.645.")
    add_bullet(doc, "Regression fit also weakened slightly, with held-out R-squared falling from about 0.185 to about 0.179.")
    add_bullet(doc, "The conceptual interpretation remains useful even though the predictive result is negative: in this sample, broad Q&A lexical content appears to carry more robust information than the current engineered alignment proxies.")

    doc.add_heading("27. Iteration 13: Transcript-Derived Guidance Direction Controls", level=1)
    doc.add_paragraph(
        "A final data-enrichment branch then added guidance direction controls, which had been identified earlier as one of the most important missing event variables. "
        "Because a clean structured guidance database was not already available in the project files, this iteration derived guidance direction directly from the prepared-remarks transcript text using a transparent rule-based extraction layer."
    )
    add_bullet(doc, "The extraction logic distinguishes explicit raised, lowered, and maintained guidance language from more generic outlook statements, and also stores evidence snippets and confidence levels so the labels can be reviewed rather than treated as a black box.")
    add_bullet(doc, "To keep the modeling side conservative, the final specification used only explicit-direction guidance flags rather than the noisier generic 'provided guidance' category.")
    add_bullet(doc, "This guidance layer was merged into a new modeling dataset and tested directly on top of the strongest plain Q&A TF-IDF specification.")
    add_bullet(doc, "This branch produced a modest but real improvement. Classification ROC AUC increased from about 0.722 in the plain Q&A TF-IDF model to about 0.729 with the added explicit guidance-direction controls, while held-out accuracy remained unchanged at about 0.658.")
    add_bullet(doc, "The regression side also improved, with held-out R-squared increasing from about 0.185 to about 0.205 and both RMSE and MAE improving slightly.")
    add_bullet(doc, "This is a useful result even apart from the metric lift because it strengthens the empirical design: the model now controls more directly for whether management is raising, lowering, or maintaining expectations, which helps separate the role of call language from the role of overt guidance news.")

    doc.add_heading("28. Iteration 14: Within-Firm Normalized Text Features", level=1)
    doc.add_paragraph(
        "The next refinement then normalized key text measures relative to each company's own prior history. "
        "This was motivated by the idea that some companies have stable communication styles, so a raw sentiment or Q&A-share level may partly reflect firm identity rather than a truly unusual call. "
        "The new layer therefore asks whether a call is unusually positive, unusually Q&A-heavy, or unusually long relative to that same firm's earlier in-sample calls."
    )
    add_bullet(doc, "The firm-normalized layer was built using only prior within-company history, not future calls, so it does not leak information backward through the panel.")
    add_bullet(doc, "For each call, the new features record prior-firm means, deviations from those means, and z-score style standardized deviations for prepared-remarks sentiment, Q&A sentiment, the Q&A-minus-prepared sentiment gap, Q&A share of words, and log transcript length.")
    add_bullet(doc, "These normalized features were tested on top of the stronger Q&A plus guidance baseline rather than against the older simpler models.")
    add_bullet(doc, "The result was mixed in an informative way. Classification performance weakened modestly relative to the Q&A-plus-guidance baseline, with ROC AUC slipping from about 0.729 to about 0.723 and accuracy declining from about 0.658 to about 0.632.")
    add_bullet(doc, "However, the regression side improved slightly, with held-out R-squared rising from about 0.205 to about 0.208 and both RMSE and MAE improving modestly.")
    add_bullet(doc, "The interpretation is that within-firm normalization may add useful information for explaining return magnitude, but it does not appear to strengthen the best direction-classification path in the current specification.")

    doc.add_heading("29. Iteration 15: Guidance-Direction Interaction Features", level=1)
    doc.add_paragraph(
        "The next refinement then tested whether the value of transcript language itself depends on the guidance regime. "
        "Rather than treating guidance only as an added control, this branch explicitly interacted Q&A tone measures with the raised, lowered, and maintained guidance indicators so the model could capture conditional effects."
    )
    add_bullet(doc, "The interaction set linked both overall Q&A sentiment and the Q&A-minus-prepared sentiment gap to the explicit guidance-direction flags.")
    add_bullet(doc, "This was a mechanism test: for example, Q&A tone might matter more when guidance is raised, or the within-call section gap might matter differently when management merely maintains guidance rather than improving it.")
    add_bullet(doc, "The branch produced interpretable interaction coefficients, especially for the Q&A sentiment by guidance-raised term, but it did not improve overall held-out performance relative to the simpler Q&A-plus-guidance baseline.")
    add_bullet(doc, "Classification ROC AUC slipped slightly from about 0.729 in the Q&A-plus-guidance baseline to about 0.727 with the added interaction terms, while accuracy fell from about 0.658 to about 0.632.")
    add_bullet(doc, "The regression side also weakened modestly, with held-out R-squared declining from about 0.205 to about 0.201.")
    add_bullet(doc, "The practical conclusion is that explicit guidance direction is useful as a direct control and modest model improvement, but the current language-by-guidance interaction terms do not appear to add stable incremental predictive value beyond that simpler guidance-enhanced specification.")

    doc.add_heading("30. Iteration 16: High-Confidence Guidance Restriction", level=1)
    doc.add_paragraph(
        "The next refinement then asked whether the guidance improvement becomes cleaner when the transcript-derived guidance labels are restricted to only the highest-confidence extractions. "
        "Because the guidance-direction variable is heuristic rather than hand-labeled from official releases, this step tests whether the gain survives under a stricter trust threshold."
    )
    add_bullet(doc, "The comparison evaluated three versions side by side: the plain Q&A TF-IDF model, the broader explicit-guidance model, and a stricter version in which guidance-direction flags were activated only for high-confidence transcript extractions.")
    add_bullet(doc, "The high-confidence branch produced the strongest result among the guidance variants.")
    add_bullet(doc, "Classification ROC AUC rose from about 0.722 in the plain Q&A TF-IDF model to about 0.729 in the broader guidance branch and then to about 0.730 in the high-confidence-only guidance version, while held-out accuracy remained about 0.658 throughout.")
    add_bullet(doc, "The regression side also improved slightly, with held-out R-squared rising from about 0.205 in the broader guidance model to about 0.206 in the high-confidence-only version, alongside marginally better RMSE and MAE.")
    add_bullet(doc, "This is a useful refinement because it suggests the guidance benefit is not being driven only by broad or noisy extracted labels; the cleaner, more reliable guidance cases appear to carry the strongest value.")
    add_bullet(doc, "At this stage, the high-confidence guidance specification is the preferred version of the guidance branch.")

    doc.add_heading("31. Iteration 17: Manual Guidance Validation Sample", level=1)
    doc.add_paragraph(
        "Once the guidance branch became part of the strongest classification result, the next step was to validate whether the transcript-derived guidance labels looked credible on a focused manual sample. "
        "Rather than checking rows at random, the validation sample intentionally overweighted explicit guidance-direction cases and held-out test-period observations, since those matter most for the model branch."
    )
    add_bullet(doc, "A 30-row validation sample was created from the modeling dataset, including all high-confidence explicit-direction cases in the held-out period plus a stratified set of training-period raised, lowered, and maintained examples.")
    add_bullet(doc, "Each sampled row stores the extracted guidance label, the confidence level, the transcript evidence snippet used for the extraction, and a provisional manual review field with a review note.")
    add_bullet(doc, "On the provisional transcript-evidence review, 27 of 29 reviewed cases were judged to match the extracted label, 2 appeared mismatched, and 1 was flagged as requiring additional source checking because the snippet alone was not decisive.")
    add_bullet(doc, "That corresponds to a provisional agreement rate of about 93% on reviewed cases in the validation sample.")
    add_bullet(doc, "This is not a final filing-by-filing audit, but it meaningfully strengthens the credibility of the guidance branch and supports using the high-confidence guidance version as the preferred specification.")

    doc.add_heading("32. Iteration 18: Market-Context Controls", level=1)
    doc.add_paragraph(
        "The next refinement added benchmark-based market-context controls to test whether the strongest guidance-enhanced Q&A model improves further once the broader market backdrop is represented more explicitly. "
        "This branch was designed as a restrained market-control layer rather than a large macro bundle, so the comparison stayed interpretable and tightly connected to the event window."
    )
    add_bullet(doc, "A QQQ-based market-context feature set was created around each call date using benchmark pre-event momentum, event-window benchmark return, and short-horizon realized volatility.")
    add_bullet(doc, "The retained market features were benchmark pre-return over 1, 3, and 5 trading sessions, benchmark event return aligned to call timing, benchmark realized volatility over 5 and 20 trading sessions, and absolute versions of the shortest benchmark momentum and event-return measures.")
    add_bullet(doc, "These benchmark features were merged into a new modeling dataset, modeling_dataset_v10.csv, and tested directly against the current preferred high-confidence guidance Q&A TF-IDF specification.")
    add_bullet(doc, "The result was mixed rather than clearly positive. Classification ROC AUC improved only marginally from about 0.7301 in the high-confidence guidance model to about 0.7308 with market-context controls, while held-out classification accuracy fell from about 0.658 to about 0.618.")
    add_bullet(doc, "The regression side also weakened slightly, with held-out R-squared falling from about 0.206 to about 0.197 and both RMSE and MAE worsening modestly.")
    add_bullet(doc, "The practical conclusion is that benchmark market context may contain a small amount of incremental ranking information for direction, but in this form it does not improve the overall model enough to replace the simpler high-confidence guidance specification.")

    doc.add_heading("33. Iteration 19: Topic-Level Surprise Interactions", level=1)
    doc.add_paragraph(
        "A final high-novelty branch then tested whether the economic content of the Q&A matters differently depending on the underlying earnings surprise. "
        "Instead of adding broad new language families, this iteration reused the existing interpretable topic-share layer and asked whether specific themes become more informative when interacted directly with EPS and revenue surprise variables."
    )
    add_bullet(doc, "A targeted interaction set was created from Q&A topic shares for demand, supply, profitability, forward-looking language, AI/innovation, and uncertainty.")
    add_bullet(doc, "These topic shares were interacted with EPS surprise, revenue surprise, or negative-surprise indicators so the model could test hypotheses such as whether demand language matters more after revenue surprises or whether uncertainty matters more after misses.")
    add_bullet(doc, "The topic-surprise interaction branch was evaluated directly against the current preferred high-confidence guidance Q&A TF-IDF model.")
    add_bullet(doc, "The result was again mixed rather than clearly positive. Classification ROC AUC improved slightly from about 0.7301 to about 0.7315, but held-out classification accuracy fell from about 0.658 to about 0.632.")
    add_bullet(doc, "The regression side weakened more clearly, with held-out R-squared falling from about 0.206 to about 0.179 and both RMSE and MAE worsening modestly.")
    add_bullet(doc, "The practical conclusion is that topic-level surprise interactions are a conceptually strong and novel extension, but in this first implementation they do not improve the overall specification enough to replace the simpler high-confidence guidance model.")

    doc.add_heading("34. Iteration 20: FinBERT Section-Level Sentiment Features", level=1)
    doc.add_paragraph(
        "A final advanced-NLP branch then tested whether finance-specific transformer sentiment could improve the strongest model beyond the earlier rule-based sentiment layer. "
        "Rather than fine-tuning a full transformer on the small sample, this iteration used a pretrained finance-domain sentiment model as a more disciplined semantic upgrade."
    )
    add_bullet(doc, "A new FinBERT feature layer was created using the pretrained ProsusAI/FinBERT model applied separately to prepared remarks and Q&A.")
    add_bullet(doc, "Because transcript sections are longer than the model's token limit, each section was split into manageable text chunks and scored chunk by chunk before aggregating section-level positive, negative, neutral, and compound sentiment measures.")
    add_bullet(doc, "The retained modeling features included prepared-remarks FinBERT sentiment, Q&A FinBERT sentiment, and the within-call Q&A-minus-prepared FinBERT sentiment gap.")
    add_bullet(doc, "This FinBERT layer was merged into modeling_dataset_v11.csv and tested directly against the current preferred high-confidence guidance Q&A TF-IDF model.")
    add_bullet(doc, "This branch produced a meaningful improvement on the main classification target. Held-out classification accuracy increased from about 0.658 to about 0.697, while ROC AUC increased from about 0.7301 to about 0.7407.")
    add_bullet(doc, "The regression side weakened somewhat, with held-out R-squared falling from about 0.206 to about 0.192 and RMSE worsening slightly.")
    add_bullet(doc, "The practical conclusion is that finance-specific transformer sentiment appears to strengthen direction prediction materially, even though it does not improve the return-magnitude side. This makes the FinBERT-enhanced branch the strongest classification model found so far.")

    doc.add_heading("35. Iteration 21: FinBERT Q&A Embedding Extension", level=1)
    doc.add_paragraph(
        "After the FinBERT sentiment branch improved the main classifier, a narrower optional secondary experiment tested whether adding semantic Q&A embeddings from the same finance-domain transformer would provide additional lift beyond FinBERT sentiment alone. "
        "This was framed intentionally as an extension rather than a new main branch because embeddings are higher-dimensional, less interpretable, and more prone to overfitting on the current sample size."
    )
    add_bullet(doc, "Q&A-only FinBERT embeddings were extracted by chunking each Q&A section, computing last-hidden-state embeddings from the pretrained FinBERT encoder, and averaging chunk-level vectors into one document representation per call.")
    add_bullet(doc, "To keep the experiment disciplined, the raw 768-dimensional Q&A embedding vectors were reduced through PCA inside the modeling pipeline before being added to the current FinBERT-enhanced classifier.")
    add_bullet(doc, "The embedding extension was then compared directly against the FinBERT-sentiment main model rather than against an older baseline.")
    add_bullet(doc, "The result was clearly negative. Held-out classification accuracy fell from about 0.697 to about 0.632, ROC AUC fell from about 0.7407 to about 0.6653, and regression performance also weakened substantially.")
    add_bullet(doc, "The practical conclusion is that finance-specific transformer sentiment is useful in this sample, but higher-dimensional FinBERT embeddings do not provide a helpful extension on top of that sentiment branch and should remain outside the preferred specification.")

    doc.add_heading("36. Iteration 22: Light Feature Pruning on the FinBERT Winner", level=1)
    doc.add_paragraph(
        "After the FinBERT sentiment branch became the strongest classifier, a lighter refinement tested whether some of the structured inputs were redundant or noisy. "
        "Rather than launching another new feature family, this step held the model family fixed and compared the full FinBERT-enhanced winner against two smaller numeric feature sets."
    )
    add_bullet(doc, "A compact core variant kept only the strongest market, surprise, guidance, and FinBERT sentiment controls, reducing the structured input block from 25 numeric features to 12.")
    add_bullet(doc, "A second pruned hybrid variant kept the compact core and reintroduced a small number of older sentiment and temporal features that still looked informative in the earlier coefficient review, for a total of 16 numeric features.")
    add_bullet(doc, "The compact 12-feature core retained: Pre Return 1D/3D/5D, EPS Surprise %, Revenue Surprise %, Q&A share of words, log total word count, has-prior-call, high-confidence raised and lowered guidance flags, Q&A FinBERT negative sentiment, and Q&A FinBERT compound sentiment.")
    add_bullet(doc, "Relative to the full 25-feature FinBERT winner, the compact core dropped: prepared_compound, qa_compound, qa_minus_prepared_compound, prepared_compound_delta, qa_compound_delta, qa_minus_prepared_compound_delta, guidance_highconf_explicit_direction_flag, guidance_highconf_maintained_flag, prepared_finbert_compound, qa_minus_prepared_finbert_compound, prepared_finbert_positive, qa_finbert_positive, and prepared_finbert_negative.")
    add_bullet(doc, "The 16-feature hybrid added back four structured variables to the compact core: qa_minus_prepared_compound, prepared_compound_delta, prepared_compound, and prepared_finbert_negative.")
    add_bullet(doc, "Relative to the full 25-feature model, the 16-feature hybrid still omitted: qa_compound, qa_compound_delta, qa_minus_prepared_compound_delta, guidance_highconf_explicit_direction_flag, guidance_highconf_maintained_flag, prepared_finbert_compound, qa_minus_prepared_finbert_compound, prepared_finbert_positive, and qa_finbert_positive.")
    add_bullet(doc, "A final 20-feature middle variant then added back four more variables to the hybrid: qa_minus_prepared_compound_delta, qa_compound_delta, guidance_highconf_explicit_direction_flag, and prepared_finbert_compound.")
    add_bullet(doc, "Relative to the full 25-feature model, the 20-feature variant omitted only five variables: qa_compound, guidance_highconf_maintained_flag, qa_minus_prepared_finbert_compound, prepared_finbert_positive, and qa_finbert_positive.")
    add_bullet(doc, "The compact core variant preserved the full model's held-out accuracy at about 0.697 while reducing ROC AUC somewhat from about 0.741 to about 0.729.")
    add_bullet(doc, "However, that compact core improved the regression side materially, lifting held-out R-squared from about 0.192 to about 0.230 and slightly improving RMSE and MAE.")
    add_bullet(doc, "The pruned hybrid variant produced the strongest held-out ROC AUC seen so far, increasing it from about 0.7407 in the full FinBERT winner to about 0.7456, while still retaining strong accuracy at about 0.684.")
    add_bullet(doc, "The final 20-feature middle variant restored the full model's held-out accuracy at about 0.697 and nearly matched the full model's ROC AUC at about 0.7400, but it did not beat the 16-feature hybrid on ROC AUC and did not materially improve the regression side either.")
    add_bullet(doc, "The practical conclusion is that light pruning helps sharpen the model. The full FinBERT winner remains strongest on raw accuracy, the pruned hybrid becomes the strongest ranking classifier by ROC AUC, and the compact core is the strongest of the three on the regression side.")

    doc.add_heading("37. Final Timing Subgroup Check: Before-Market vs After-Market Calls", level=1)
    doc.add_paragraph(
        "A final interpretation-oriented check then re-estimated the two leading classification candidates separately on before-market and after-market calls within the held-out test window. "
        "This was not designed as a new feature branch, but as a way to understand where the final models are actually doing their work."
    )
    add_bullet(doc, "The subgroup comparison was run for the full 25-feature FinBERT winner and the 16-feature pruned hybrid classifier.")
    add_bullet(doc, "In the held-out period, the before-market subgroup was very small with only 11 observations, and both final models performed almost perfectly there: about 0.909 accuracy and 1.000 ROC AUC.")
    add_bullet(doc, "The larger and more informative subgroup was after-market calls, with 65 observations in the held-out period.")
    add_bullet(doc, "On after-market calls, the full FinBERT winner reached about 0.662 accuracy and 0.672 ROC AUC, while the pruned hybrid reached about 0.646 accuracy and 0.677 ROC AUC.")
    add_bullet(doc, "The practical implication is that the final model comparison is being driven mainly by the after-market subset rather than by before-market calls, since the before-market rows are too few and too easy in this held-out slice to generate a meaningful distinction.")
    add_bullet(doc, "This supports presenting the before-market result cautiously and emphasizing that the more informative classification challenge in the sample is the after-market setting.")

    doc.save(OUTPUT_PATH)
    print(f'Wrote {OUTPUT_PATH}')


if __name__ == "__main__":
    main()
