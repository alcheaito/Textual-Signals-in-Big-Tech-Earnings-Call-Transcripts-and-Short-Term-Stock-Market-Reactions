# Textual Signals in Big Tech Earnings Call Transcripts and Short-Term Stock Market Reactions

Independent study project on whether language in big tech earnings call transcripts helps explain and predict short-term stock market reactions around earnings announcements.

## Project Scope

- Universe: 30 large public technology companies
- Sample window: January 1, 2023 through March 31, 2026
- Unit of analysis: one row per earnings call
- Main outcomes: direction and magnitude of post-earnings stock reactions

## Current Status

- Company universe, call dates, transcript links, and price data have been assembled.
- Transcript collection and prepared-remarks / Q&A separation are complete for all 30 companies.
- A first-pass text feature table has already been generated at `outputs/text_features/basic_text_features.csv`.

## Repository Layout

- `data/`
  - working metadata and transcript organization assets
- `docs/`
  - workflow notes and project documentation
- `models/`
  - model development workspace
- `outputs/`
  - generated feature tables and analysis outputs
- `scripts/`
  - reproducible project scripts

## Key Scripts

- `scripts/organize_transcript_links.py`
  - organizes transcript metadata into company and fiscal-year folders
- `scripts/split_transcript_pdfs.py`
  - extracts transcript text from downloaded PDFs and separates prepared remarks from Q&A
- `scripts/extract_basic_text_features.py`
  - builds the first transcript-level feature table
- `scripts/fetch_yahoo_price_data.py`
  - pulls trading-session-based price data around earnings events
- `scripts/update_project_progress_doc.py`
  - refreshes the progress log document

## Notes on Version Control

- Raw transcript PDFs and derived transcript text files are intentionally excluded from git because they are bulky working files.
- The repository is meant to track code, documentation, structured outputs, and lightweight metadata rather than every raw source artifact.
- Price event windows use trading sessions rather than calendar days, which is standard for event-study style finance analysis.

## Next Steps

- Engineer sentiment and section-difference features
- Build modeling-ready merged datasets
- Estimate regression and classification models
- Document findings and limitations for the final paper
