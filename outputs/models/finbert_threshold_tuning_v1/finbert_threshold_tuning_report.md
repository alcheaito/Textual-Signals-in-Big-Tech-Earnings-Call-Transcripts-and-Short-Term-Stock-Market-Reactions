# FinBERT Threshold Tuning Report

This report tunes the classification cutoff for the current best Q&A TF-IDF + high-confidence guidance + FinBERT sentiment model using a chronological validation window, then evaluates the tuned threshold on the held-out test window.

- Best validation threshold: 0.70
- Held-out ROC AUC (unchanged by threshold): 0.7104

## Default Threshold (0.50) on Test
- Accuracy: 0.6053
- Balanced accuracy: 0.6159
- F1: 0.6053
- Precision: 0.5349
- Recall: 0.6970

## Tuned Threshold (0.70) on Test
- Accuracy: 0.6579
- Balanced accuracy: 0.6272
- F1: 0.5000
- Precision: 0.6842
- Recall: 0.3939
