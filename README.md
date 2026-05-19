# Textual Signals in Big Tech Earnings Call Transcripts and Short-Term Stock Market Reactions

This repository contains the code, structured outputs, figures, and report files for an independent study on whether language in Big Tech earnings call transcripts helps explain and predict short-term stock market reactions around earnings announcements.

The project asks three related questions. First, do prepared remarks and analyst Q&A contain different kinds of information? Second, does transcript language add value beyond the earnings release itself once pre-event returns and earnings surprises are controlled for? Third, which text representation works best in practice for short-horizon post-earnings prediction?

## Final Deliverables

The main written deliverable is the final report:

- `docs/final_report_final.pdf`

The code deliverable is this repository. The best starting point for navigating the code and outputs is:

- `docs/SUBMISSION_CODE_GUIDE.md`
- `docs/SUBMISSION_WALKTHROUGH.ipynb`

## Final Empirical Results

The final modeling sample contains `380` earnings-call observations. Main models use a chronological `80/20` split:

- training observations: `304`
- held-out test observations: `76`
- training window end: `2025-07-30`
- held-out test window start: `2025-07-31`

The main benchmark and final models are:

| Role | Model | Accuracy | ROC AUC | R² |
| --- | --- | --- | --- | --- |
| Baseline | Numeric baseline + surprise controls | 0.6053 | 0.6794 | 0.1812 |
| Best pre-FinBERT model | Q&A TF-IDF + high-confidence guidance | 0.6579 | 0.7301 | 0.2059 |
| Best raw-accuracy classifier | Q&A TF-IDF + high-confidence guidance + FinBERT | 0.6974 | 0.7407 | 0.1924 |
| Best classification ROC AUC | 16-feature pruned hybrid FinBERT | 0.6842 | 0.7456 | 0.2165 |
| Best regression model | 12-feature pruned core FinBERT | 0.6974 | 0.7294 | 0.2304 |

The strongest final classification result comes from the `16-feature pruned hybrid FinBERT` model, which achieved the highest held-out ROC AUC. The strongest raw-accuracy classifier is the full `Q&A TF-IDF + high-confidence guidance + FinBERT` model. The strongest return-magnitude model is the `12-feature pruned core FinBERT` specification.

## Main Findings

The final results support four main conclusions.

First, analyst Q&A is more informative than prepared remarks for direction prediction, while prepared remarks retain some value for explaining return magnitude. Second, transcript language adds value beyond standard market and earnings-surprise controls, rather than simply mirroring the earnings release. Third, high-confidence guidance direction and finance-specific transformer sentiment both improve the strongest classifier. Fourth, more complex extensions such as embeddings and several novelty-oriented feature branches did not outperform the cleaner final models.

## Repository Structure

- `data/`
  - workbook inputs, metadata, and transcript organization assets
- `docs/`
  - final report, LaTeX source, progress materials, and submission-oriented documentation
- `outputs/`
  - generated text features, modeling datasets, figures, validation artifacts, and model results
- `scripts/`
  - reproducible project scripts for transcript processing, feature engineering, data collection, modeling, and report support

## Where To Look First

If you want the quickest path through the repository, use this order:

1. `docs/final_report_final.pdf`
2. `docs/SUBMISSION_CODE_GUIDE.md`
3. `outputs/final_report_figures/final_model_comparison_table.md`
4. `outputs/models/finbert_pruned_v1/finbert_pruned_report.md`
5. `outputs/models/finbert_v1/finbert_report.md`
6. `outputs/models/placebo_falsification_v1/placebo_falsification_report.md`
7. `outputs/models/guidance_confidence_v1/guidance_confidence_report.md`

## Project Workflow

The repository follows the same sequence as the report. Transcript PDFs were converted to text and split into prepared remarks and Q&A. Transcript-level structural features were then extracted, followed by sentiment features, temporal change features, dictionary and structure variants, guidance features, and finally FinBERT features. Those layers were merged into modeling datasets and evaluated through chronological train/test comparisons, pruning experiments, and robustness checks.

## Data Sources

The project combines several data sources:

- official investor relations pages and company earnings materials for event verification
- quarter-specific Seeking Alpha transcript pages as the main transcript-link source
- locally saved transcript PDFs and extracted text for prepared-remarks / Q&A separation
- Yahoo Finance via `yfinance` for stock-price and benchmark data
- QQQ as the benchmark for abnormal-return calculations
- Financial Modeling Prep (FMP) for EPS and revenue actuals, estimates, and surprise measures
- transcript-derived guidance labels with manual validation for the final guidance feature

## Notes on Version Control

Raw transcript PDFs and bulky derived transcript text files are intentionally excluded from git. The repository is designed to track the reproducible codebase, structured outputs, figures, report files, and lightweight metadata needed to understand and reproduce the analysis workflow.
