# Textual Signals in Big Tech Earnings Call Transcripts and Short-Term Stock Market Reactions

## 1. Introduction

This project studies whether language in Big Tech earnings call transcripts helps explain short-term post-earnings stock market reactions. The main focus is on whether transcript-based features improve the prediction of **direction** and **magnitude** of post-earnings returns beyond standard market and earnings-release controls. A central design question is whether **management prepared remarks** and **analyst Q&A** contain different types of information.

The final sample covers earnings calls dated from **January 1, 2023 through March 31, 2026** across a 30-company Big Tech and tech-adjacent universe. The final modeling sample contains **380 transcript observations** with complete text features, market outcomes, and matched earnings-surprise controls.

## 2. Data and Research Design

The workflow combined transcript collection, event-study price data, and layered text feature engineering:

- Earnings dates, call dates, transcript links, and verification notes were compiled in a master workbook.
- Historical price data were collected from Yahoo Finance and mapped to trading-session event windows.
- Transcript PDFs were organized locally, converted to text, and split into **prepared remarks** and **Q&A**.
- Earnings surprise controls were added through Financial Modeling Prep.
- Transcript-derived guidance labels were added and then restricted to **high-confidence explicit-direction cases** after a focused validation sample.

The modeling framework included:

- pre-event returns as market controls
- EPS and revenue surprise controls
- sentiment and temporal features
- section-specific TF-IDF features
- guidance-direction controls
- finance-specific transformer sentiment via **FinBERT**

The main classification target is the **binary one-day post-event reaction label**. The main regression target is **abnormal return over the short event window**.

## 3. Main Empirical Findings

### 3.1 Prepared Remarks and Q&A Behave Differently

One of the core project questions was whether prepared remarks and analyst Q&A provide different information. The results support that distinction. Earlier section-specific TF-IDF comparisons showed that:

- **Q&A** is more useful for **direction prediction**
- **prepared remarks** are somewhat more useful for **explaining return magnitude**

This is important because it suggests the analyst-driven discussion is not simply a repetition of management’s script.

See: [Figure 2](/Users/alcheaito/Desktop/McGill/Independent%20Study%20/outputs/final_report_figures/figure_2_prepared_vs_qa_sections.png)

### 3.2 The Classifier Improved Meaningfully Across Successive Stages

The strongest classification gains came from a sequence of focused improvements rather than from one single jump:

1. baseline numeric + surprise controls
2. Q&A-centered lexical modeling
3. high-confidence guidance-direction controls
4. finance-specific transformer sentiment via FinBERT

This progression is shown visually in the final classification-improvement figure.

See: [Figure 1](/Users/alcheaito/Desktop/McGill/Independent%20Study%20/outputs/final_report_figures/figure_1_classification_progress.png)

### 3.3 Guidance Direction and FinBERT Sentiment Were the Most Valuable Late-Stage Additions

Many later feature branches were tested, including divergence features, early-Q&A features, Q&A alignment/evasiveness features, market-context controls, and topic-surprise interactions. Most of these did **not** improve the strongest classifier enough to replace the simpler winner.

Two late-stage additions did matter:

- **high-confidence explicit guidance direction**
- **FinBERT section-level sentiment**

The strongest raw-accuracy classifier was:

- **Q&A TF-IDF + high-confidence guidance + FinBERT sentiment**
- Accuracy: **0.6974**
- ROC AUC: **0.7407**

### 3.4 A Lighter Pruned Version Produced the Best ROC AUC

After the FinBERT branch, a light feature-pruning pass tested whether the full structured input block could be simplified without sacrificing performance.

The best ranking classifier became the **16-feature pruned hybrid FinBERT** model:

- Accuracy: **0.6842**
- ROC AUC: **0.7456**

This is the highest ROC AUC found in the project. The tradeoff is that the full FinBERT winner keeps higher raw accuracy, while the pruned hybrid gives slightly better ranking quality.

See: [Figure 3](/Users/alcheaito/Desktop/McGill/Independent%20Study%20/outputs/final_report_figures/figure_3_final_model_tradeoffs.png)

### 3.5 More Complex NLP Was Not Always Better

This project also tested more ambitious branches, including:

- question-answer alignment / evasiveness features
- early-Q&A exchange features
- topic-level surprise interactions
- FinBERT embeddings

These did **not** beat the cleaner final models. In particular, FinBERT sentiment improved the classifier, but adding **FinBERT embeddings** afterward made the model worse. This is a useful result in its own right: in this sample, a disciplined finance-domain sentiment representation outperformed a higher-dimensional semantic embedding extension.

## 4. Robustness and Credibility Checks

Several checks strengthened the credibility of the findings:

- a **placebo / falsification test** showed that the transcript setup was much weaker on a pre-event return target than on the true post-event reaction target
- a **manual guidance validation sample** found provisional agreement in about **93%** of reviewed cases
- a **rolling time-split robustness check** showed that some event-enhanced branches were promising but not consistently stable, which is why they were not adopted as the final preferred specification

The placebo result is especially important because it suggests the transcript signal is not just a generic firm-style artifact.

See: [Figure 4](/Users/alcheaito/Desktop/McGill/Independent%20Study%20/outputs/final_report_figures/figure_4_placebo_vs_main.png)

## 5. Final Model Choices

The final comparison table is:

[Final model comparison table](/Users/alcheaito/Desktop/McGill/Independent%20Study%20/outputs/final_report_figures/final_model_comparison_table.md)

The preferred final framing is:

- **Main classification model (best raw accuracy):**
  - Q&A TF-IDF + high-confidence guidance + FinBERT sentiment
  - Accuracy: **0.6974**
  - ROC AUC: **0.7407**

- **Alternative classification model (best ROC AUC):**
  - 16-feature pruned hybrid FinBERT
  - Accuracy: **0.6842**
  - ROC AUC: **0.7456**

- **Main regression / magnitude model:**
  - 12-feature pruned core FinBERT
  - R²: **0.2304**

This is a stronger and more honest final structure than forcing one model to “win” every target.

## 6. Conclusion

The main conclusion is that **earnings call language adds useful information beyond standard market and earnings-surprise controls**, but the effect is not uniform across transcript sections or modeling approaches.

The project finds that:

- analyst **Q&A** is more informative than prepared remarks for direction prediction
- **guidance direction** is an important control and useful enhancement
- **FinBERT sentiment** provides a meaningful improvement over simpler sentiment features
- more complex branches such as embeddings and several high-novelty engineered extensions do not necessarily improve the final model

Overall, the results suggest that the most valuable transcript signal comes from a combination of:

- analyst-driven Q&A wording
- explicit guidance direction
- finance-specific section-level sentiment

This supports the broader interpretation that earnings calls contain information beyond the basic earnings release itself, but that the strongest incremental value comes from a relatively focused set of text features rather than from maximal model complexity.
