# Independent Study Progress Update

**Project title:** Textual Signals in Big Tech Earnings Call Transcripts and Short-Term Stock Market Reactions  
**Student:** Al Cheaito  
**Supervisor:** Taha Havakhor  
**Date:** May 14, 2026

## Project objective
This independent study examines whether the language used in Big Tech earnings calls helps explain short-term stock market reactions after earnings announcements. The project focuses on both the **direction** of the post-earnings move and the **magnitude** of the reaction, while controlling for market and earnings-related information.

## Data collection and preparation completed
- Built a call-level dataset covering **30 large technology firms**.
- Final sample window: earnings calls dated from **January 1, 2023 to March 31, 2026**.
- Verified company universe, tickers, earnings-call dates, and transcript links.
- Collected stock price event-window data and earnings surprise variables.
- Processed earnings call transcripts into:
  - management prepared remarks
  - analyst Q&A
- Current modeling sample:
  - **403** earnings-call rows in the master workbook
  - **390** transcript observations fully processed for text analysis
  - **380** observations with usable earnings surprise controls in the modeling dataset

## Modeling work completed
- Built baseline models using:
  - pre-earnings stock momentum
  - earnings surprise variables
  - sentiment features
  - transcript structure features
  - temporal change features
- Compared prepared remarks and Q&A separately.
- Tested richer Q&A text models using cleaned and lemmatized TF-IDF features.
- Evaluated additional extensions, including:
  - dictionary-based language features
  - Q&A structure features
  - event and surprise interaction features
  - robustness checks with rolling chronological splits

## Preliminary findings
- **Prepared remarks and analyst Q&A appear to contain different types of information.** In the current results, Q&A is more useful for predicting the **direction** of the post-earnings reaction, while prepared remarks appear more useful for explaining the **magnitude** of the move.
- The modeling framework directly compares the two sections using section-level sentiment features and the **within-call sentiment gap** between Q&A and prepared remarks.
- A lemmatized **Q&A TF-IDF model** produced the strongest stable direction-classification performance among the core text models, with held-out ROC AUC around **0.72**.
- A medium-size event-enhanced extension improved the best single held-out direction result to ROC AUC around **0.73**, but rolling time-split robustness checks showed that this improvement is **promising but not uniformly stable** across periods.
- Quarter-over-quarter sentiment-change features were also tested. They help in simpler structured models, but their incremental value fades once richer Q&A lexical features are included.
- On the return-magnitude side, tuned regression specifications reached held-out **R-squared around 0.21**, suggesting modest but meaningful explanatory power.

## Current interpretation
The strongest evidence so far suggests that **management prepared remarks and analyst Q&A contribute differently** to post-earnings market reactions. Q&A appears to contain more incremental information for predicting **direction**, while prepared remarks appear more informative for **magnitude**. At the same time, some extensions improve one split or one target without consistently improving every specification, so part of the current work is identifying which results are most stable and defensible.

## Next steps
- Build one additional higher-novelty feature branch based on **prepared-remarks vs. Q&A divergence**.
- Consolidate the strongest classification and regression specifications.
- Prepare the final written submission and supporting code package.
