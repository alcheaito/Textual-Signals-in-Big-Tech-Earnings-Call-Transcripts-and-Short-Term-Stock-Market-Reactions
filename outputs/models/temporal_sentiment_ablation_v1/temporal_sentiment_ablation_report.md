# Temporal Sentiment Ablation Report

This report tests whether quarter-over-quarter sentiment changes add incremental value beyond static sentiment levels.

## numeric_static_sentiment
- Classification accuracy: 0.5789
- Classification ROC AUC: 0.6681
- Regression R^2: 0.2120
- Regression RMSE: 0.0786
- Regression MAE: 0.0582

## numeric_static_plus_temporal_sentiment
- Classification accuracy: 0.6053
- Classification ROC AUC: 0.6794
- Regression R^2: 0.1828
- Regression RMSE: 0.0800
- Regression MAE: 0.0589

## numeric_plus_qa_tfidf_static_sentiment
- Classification accuracy: 0.6711
- Classification ROC AUC: 0.7216
- Regression R^2: 0.2167
- Regression RMSE: 0.0783
- Regression MAE: 0.0561

## numeric_plus_qa_tfidf_static_plus_temporal_sentiment
- Classification accuracy: 0.6579
- Classification ROC AUC: 0.7216
- Regression R^2: 0.1849
- Regression RMSE: 0.0799
- Regression MAE: 0.0566
