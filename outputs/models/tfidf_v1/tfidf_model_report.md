# TF-IDF Model Report

This report compares baseline numeric models against TF-IDF text models using chronological train/test splits.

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

## tfidf_only

- Rows: 390
- Train rows: 312
- Test rows: 78
- Train end date: 2025-07-31
- Test start date: 2025-07-31
- Classification accuracy: 0.4872
- Classification ROC AUC: 0.5694
- Regression R^2: 0.0041
- Regression RMSE: 0.0872
- Regression MAE: 0.0652

## numeric_plus_tfidf_with_surprise

- Rows: 380
- Train rows: 304
- Test rows: 76
- Train end date: 2025-07-30
- Test start date: 2025-07-31
- Classification accuracy: 0.6711
- Classification ROC AUC: 0.7160
- Regression R^2: 0.1899
- Regression RMSE: 0.0796
- Regression MAE: 0.0554
