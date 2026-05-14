# Q&A TF-IDF Plus Event Feature Report

This report tests a medium-size batch of event-timing and surprise interaction features on top of the strongest Q&A TF-IDF modeling path.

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

## numeric_plus_qa_tfidf_plus_event_features

- Rows: 380
- Train rows: 304
- Test rows: 76
- Train end date: 2025-07-30
- Test start date: 2025-07-31
- Classification accuracy: 0.6711
- Classification ROC AUC: 0.7329
- Regression R^2: 0.1404
- Regression RMSE: 0.0820
- Regression MAE: 0.0585
