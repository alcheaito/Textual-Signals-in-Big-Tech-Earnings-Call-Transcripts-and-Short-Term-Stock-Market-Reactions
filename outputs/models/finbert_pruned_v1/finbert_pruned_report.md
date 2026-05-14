# FinBERT Pruned Model Report

This report compares the full FinBERT-enhanced winner against two lighter pruning variants.

## full_finbert_winner
- Numeric feature count: 25
- Classification accuracy: 0.6974
- Classification ROC AUC: 0.7407
- Regression R^2: 0.1924
- Regression RMSE: 0.0795
- Regression MAE: 0.0560

## pruned_core_finbert
- Numeric feature count: 12
- Classification accuracy: 0.6974
- Classification ROC AUC: 0.7294
- Regression R^2: 0.2304
- Regression RMSE: 0.0776
- Regression MAE: 0.0552

## pruned_hybrid_finbert
- Numeric feature count: 16
- Classification accuracy: 0.6842
- Classification ROC AUC: 0.7456
- Regression R^2: 0.2165
- Regression RMSE: 0.0783
- Regression MAE: 0.0552

## pruned_mid20_finbert
- Numeric feature count: 20
- Classification accuracy: 0.6974
- Classification ROC AUC: 0.7400
- Regression R^2: 0.1929
- Regression RMSE: 0.0795
- Regression MAE: 0.0560
