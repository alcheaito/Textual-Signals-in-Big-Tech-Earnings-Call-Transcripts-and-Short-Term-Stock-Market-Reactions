# Text Feature Layers

This folder stores modeling-ready text features in layers so each step can be checked before the next one is added.

## Current Workflow

1. `basic_text_features.csv`
   - baseline structural features
   - word counts, sentence counts, Q&A share, and simple turn counts
   - this file stays untouched as the base layer

2. `layers/02_sentiment_features*.csv`
   - first-pass section-level sentiment features
   - prepared remarks, Q&A, and full-call VADER scores
   - also includes `qa_minus_prepared_*` comparison fields

3. `layers/03_temporal_change_features.csv`
   - quarter-over-quarter change features
   - prior-call comparisons for sentiment, transcript length, and section balance

4. `text_features_v1.csv`
   - merged table after sentiment is reviewed and accepted

5. `text_features_v2.csv`
   - merged table after temporal-change features are added

6. `layers/04_dictionary_features.csv`
   - interpretable dictionary-style language features
   - uncertainty, forward-looking language, demand, supply, profitability, and AI/innovation

7. `text_features_v3.csv`
   - merged table after dictionary-style features are added

8. `../modeling_dataset_v2.csv`
   - text features merged with workbook price, return, and earnings-control fields

## Why Layers

- makes QA easier
- keeps each feature family reproducible
- lets us rerun one layer without disturbing the others

## Recommended Batch Workflow

Run a small validation batch first:

```bash
python3 scripts/extract_sentiment_features.py \
  --start 0 \
  --limit 25 \
  --output outputs/text_features/layers/02_sentiment_features_batch_001.csv
```

If the first batch looks sensible, run the full layer:

```bash
python3 scripts/extract_sentiment_features.py
```

Then merge:

```bash
python3 scripts/merge_text_feature_layers.py
```
