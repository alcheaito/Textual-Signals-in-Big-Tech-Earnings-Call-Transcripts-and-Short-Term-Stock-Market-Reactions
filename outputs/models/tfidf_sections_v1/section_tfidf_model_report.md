# Section TF-IDF Model Report

This report compares prepared-remarks and Q&A TF-IDF models against the numeric surprise-control baseline.

## numeric_with_surprise

- Rows: 380
- Train rows: 304
- Test rows: 76
- Train end date: 2025-07-30
- Test start date: 2025-07-31
- Classification accuracy: 0.6053
- Classification ROC AUC: 0.6794
- Regression R^2: 0.1828
- Regression RMSE: 0.0800
- Regression MAE: 0.0589

## prepared_tfidf_only

- Rows: 390
- Train rows: 312
- Test rows: 78
- Train end date: 2025-07-31
- Test start date: 2025-07-31
- Classification accuracy: 0.5769
- Classification ROC AUC: 0.5488
- Regression R^2: -0.0127
- Regression RMSE: 0.0879
- Regression MAE: 0.0648

## qa_tfidf_only

- Rows: 390
- Train rows: 312
- Test rows: 78
- Train end date: 2025-07-31
- Test start date: 2025-07-31
- Classification accuracy: 0.4872
- Classification ROC AUC: 0.5116
- Regression R^2: 0.0063
- Regression RMSE: 0.0871
- Regression MAE: 0.0661

## numeric_plus_prepared_tfidf

- Rows: 380
- Train rows: 304
- Test rows: 76
- Train end date: 2025-07-30
- Test start date: 2025-07-31
- Classification accuracy: 0.6579
- Classification ROC AUC: 0.7146
- Regression R^2: 0.2210
- Regression RMSE: 0.0781
- Regression MAE: 0.0547

## numeric_plus_qa_tfidf

- Rows: 380
- Train rows: 304
- Test rows: 76
- Train end date: 2025-07-30
- Test start date: 2025-07-31
- Classification accuracy: 0.6711
- Classification ROC AUC: 0.7026
- Regression R^2: 0.1767
- Regression RMSE: 0.0803
- Regression MAE: 0.0575

## numeric_plus_prepared_and_qa_tfidf

- Rows: 380
- Train rows: 304
- Test rows: 76
- Train end date: 2025-07-30
- Test start date: 2025-07-31
- Classification accuracy: 0.6711
- Classification ROC AUC: 0.7118
- Regression R^2: 0.2049
- Regression RMSE: 0.0789
- Regression MAE: 0.0567
