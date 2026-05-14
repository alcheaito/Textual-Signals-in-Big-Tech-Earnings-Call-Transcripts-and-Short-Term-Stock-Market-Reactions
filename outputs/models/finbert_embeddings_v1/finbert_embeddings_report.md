# FinBERT Embedding Report

This report compares the FinBERT-enhanced main classifier with an optional secondary experiment that adds reduced Q&A FinBERT embeddings.

## numeric_plus_qa_tfidf_plus_guidance_highconf_plus_finbert
- Classification accuracy: 0.6974
- Classification ROC AUC: 0.7407
- Regression R^2: 0.1924
- Regression RMSE: 0.0795
- Regression MAE: 0.0560

## numeric_plus_qa_tfidf_plus_guidance_highconf_plus_finbert_plus_embeddings
- Classification accuracy: 0.6316
- Classification ROC AUC: 0.6653
- Regression R^2: 0.0920
- Regression RMSE: 0.0843
- Regression MAE: 0.0641
