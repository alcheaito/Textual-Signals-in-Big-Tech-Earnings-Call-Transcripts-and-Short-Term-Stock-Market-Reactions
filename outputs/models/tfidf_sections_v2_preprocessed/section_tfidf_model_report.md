# Section TF-IDF Model Report

This report compares prepared-remarks and Q&A TF-IDF models after a stronger preprocessing pass.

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
- Classification accuracy: 0.6026
- Classification ROC AUC: 0.5940
- Regression R^2: -0.0083
- Regression RMSE: 0.0878
- Regression MAE: 0.0641

## qa_tfidf_only

- Rows: 390
- Train rows: 312
- Test rows: 78
- Train end date: 2025-07-31
- Test start date: 2025-07-31
- Classification accuracy: 0.5641
- Classification ROC AUC: 0.6153
- Regression R^2: 0.0230
- Regression RMSE: 0.0864
- Regression MAE: 0.0632

## numeric_plus_prepared_tfidf

- Rows: 380
- Train rows: 304
- Test rows: 76
- Train end date: 2025-07-30
- Test start date: 2025-07-31
- Classification accuracy: 0.6579
- Classification ROC AUC: 0.7118
- Regression R^2: 0.1828
- Regression RMSE: 0.0800
- Regression MAE: 0.0572

## numeric_plus_qa_tfidf

- Rows: 380
- Train rows: 304
- Test rows: 76
- Train end date: 2025-07-30
- Test start date: 2025-07-31
- Classification accuracy: 0.6579
- Classification ROC AUC: 0.7216
- Regression R^2: 0.1849
- Regression RMSE: 0.0799
- Regression MAE: 0.0566

## numeric_plus_prepared_and_qa_tfidf

- Rows: 380
- Train rows: 304
- Test rows: 76
- Train end date: 2025-07-30
- Test start date: 2025-07-31
- Classification accuracy: 0.7105
- Classification ROC AUC: 0.7188
- Regression R^2: 0.1798
- Regression RMSE: 0.0801
- Regression MAE: 0.0563
