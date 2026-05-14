# Tuned Q&A TF-IDF Report

This report tunes the strongest lemmatized Q&A TF-IDF path using a time-respecting validation split inside the training window.

- Train rows: 304
- Test rows: 76
- Train end date: 2025-07-30
- Test start date: 2025-07-31
- Best classifier: svm (C=1.0)
- Best regression alpha: 4.0
- Test classification accuracy: 0.6184
- Test classification ROC AUC: 0.6864
- Test regression R^2: 0.2144
- Test regression RMSE: 0.0784
- Test regression MAE: 0.0564
