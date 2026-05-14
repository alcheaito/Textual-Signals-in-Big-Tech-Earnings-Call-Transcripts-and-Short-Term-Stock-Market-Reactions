# Q&A Event Robustness Report

This report compares the plain Q&A TF-IDF classifier with the event-enhanced Q&A TF-IDF classifier across rolling chronological splits.

## numeric_plus_qa_tfidf
- Mean accuracy: 0.5957
- Mean ROC AUC: 0.6477
- Min ROC AUC: 0.5169
- Max ROC AUC: 0.7436
- Number of splits: 4

## numeric_plus_qa_tfidf_plus_event_features
- Mean accuracy: 0.5798
- Mean ROC AUC: 0.6480
- Min ROC AUC: 0.5094
- Max ROC AUC: 0.7473
- Number of splits: 4

## Event Model Lift
- Mean ROC AUC lift: 0.0002
- Splits with positive lift: 2 of 4
