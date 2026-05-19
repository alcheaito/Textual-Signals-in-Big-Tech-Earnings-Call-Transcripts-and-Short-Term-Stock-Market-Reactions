# Submission Code Guide

This guide is meant to help a reader navigate the repository quickly without having to reconstruct the project workflow from scratch.

## 1. What the Repository Contains

The repository is organized around a full research pipeline rather than a single notebook. It includes transcript collection and separation, text-feature engineering, merged modeling datasets, model-comparison outputs, validation checks, final report figures, and the final report itself.

The key directories are:

- `scripts/`: reproducible code for each major project step
- `outputs/`: generated data products and model results
- `docs/`: final report, LaTeX source, and supporting documentation
- `data/`: workbook inputs and transcript organization assets

## 2. Recommended Reading Order

For the clearest high-level understanding, use this order:

1. `docs/final_report_final.pdf`
2. `outputs/final_report_figures/final_model_comparison_table.md`
3. `outputs/final_report_figures/figure_1_classification_progress.png`
4. `outputs/final_report_figures/figure_2_prepared_vs_qa_sections.png`
5. `outputs/final_report_figures/figure_4_placebo_vs_main.png`

Then, for the final model branches:

6. `outputs/models/guidance_confidence_v1/guidance_confidence_report.md`
7. `outputs/models/finbert_v1/finbert_report.md`
8. `outputs/models/finbert_pruned_v1/finbert_pruned_report.md`
9. `outputs/models/placebo_falsification_v1/placebo_falsification_report.md`

## 3. Model Progression

The project developed in stages rather than jumping to one final model immediately.

### Stage 1: Baseline structured model

Main output:

- `outputs/models/baseline_v1/baseline_model_report.md`

This model used pre-event returns, earnings surprises, and simpler transcript-derived controls as the benchmark specification.

### Stage 2: Prepared remarks vs Q&A

Main outputs:

- `outputs/models/tfidf_sections_v1/section_tfidf_model_report.md`
- `outputs/models/tfidf_sections_v2_preprocessed/section_tfidf_model_report.md`

These comparisons established that analyst Q&A was more useful for direction prediction, while prepared remarks were relatively more useful for return-magnitude explanation.

### Stage 3: Guidance enhancement

Main outputs:

- `outputs/models/guidance_features_v1/guidance_features_report.md`
- `outputs/models/guidance_confidence_v1/guidance_confidence_report.md`
- `outputs/guidance_validation/guidance_validation_summary.md`

This branch added transcript-derived guidance direction and then restricted it to high-confidence cases after manual validation.

### Stage 4: FinBERT enhancement

Main output:

- `outputs/models/finbert_v1/finbert_report.md`

This branch added section-level finance-specific transformer sentiment and improved the strongest classifier materially.

### Stage 5: Final pruning and model selection

Main output:

- `outputs/models/finbert_pruned_v1/finbert_pruned_report.md`

This branch compared a fuller FinBERT model with pruned variants and produced:

- best raw-accuracy classifier: full FinBERT winner
- best ROC AUC classifier: 16-feature pruned hybrid FinBERT
- best regression model: 12-feature pruned core FinBERT

## 4. Final Models and Metrics

The main final comparison is also summarized in:

- `outputs/final_report_figures/final_model_comparison_table.md`

Headline results:

| Model | Accuracy | ROC AUC | R² |
| --- | --- | --- | --- |
| Numeric baseline + surprise | 0.6053 | 0.6794 | 0.1812 |
| Q&A TF-IDF + high-confidence guidance | 0.6579 | 0.7301 | 0.2059 |
| Q&A TF-IDF + guidance + FinBERT | 0.6974 | 0.7407 | 0.1924 |
| 16-feature pruned hybrid FinBERT | 0.6842 | 0.7456 | 0.2165 |
| 12-feature pruned core FinBERT | 0.6974 | 0.7294 | 0.2304 |

## 5. Validation and Credibility Checks

The main credibility checks are here:

- placebo / falsification:
  - `outputs/models/placebo_falsification_v1/placebo_falsification_report.md`
- guidance validation:
  - `outputs/guidance_validation/guidance_validation_summary.md`
- rolling robustness on the event-enhanced branch:
  - `outputs/models/qa_tfidf_event_robustness_v1/qa_tfidf_event_robustness_report.md`

These outputs help distinguish the strongest final branches from exploratory extensions that did not hold up as well.

## 6. Exploratory / Negative Branches

The repository also preserves a number of explored but ultimately non-winning branches, including:

- dictionary features
- Q&A structure features
- divergence features
- early-Q&A features
- alignment / evasiveness features
- market-context controls
- topic-surprise interactions
- FinBERT embeddings

These are retained because they document the full development process and help show which ideas were tested but not adopted as final models.

## 7. Key Scripts

Important scripts include:

- `scripts/split_transcript_pdfs.py`
- `scripts/extract_basic_text_features.py`
- `scripts/extract_temporal_text_features.py`
- `scripts/extract_dictionary_features.py`
- `scripts/fetch_fmp_earnings_surprises.py`
- `scripts/extract_finbert_features.py`
- `scripts/run_baseline_models.py`
- `scripts/run_section_tfidf_models.py`
- `scripts/run_guidance_confidence_models.py`
- `scripts/run_finbert_models.py`
- `scripts/run_finbert_pruned_models.py`

## 8. Recommended Submission Interpretation

If this repository is reviewed alongside the report, the most important message is that the codebase is structured around model comparison and methodological refinement, not just one final run. The final report gives the concise narrative; this repository shows the supporting pipeline, feature engineering, and empirical decision path behind that narrative.
