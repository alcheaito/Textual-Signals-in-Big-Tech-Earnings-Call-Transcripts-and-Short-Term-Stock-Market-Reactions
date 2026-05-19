| Stage | Model | Accuracy | ROC AUC | R2 | Note |
| --- | --- | --- | --- | --- | --- |
| Baseline | Numeric baseline + surprise | 0.6053 | 0.6794 | 0.1812 | Main baseline with numeric controls and VADER-style sentiment |
| Intermediate | Q&A TF-IDF + guidance | 0.6579 | 0.7301 | 0.2059 | Best pre-FinBERT guidance-enhanced model |
| Final candidate | Q&A TF-IDF + guidance + FinBERT | 0.6974 | 0.7407 | 0.1924 | Best raw-accuracy classifier |
| Final candidate | Full FinBERT winner | 0.6974 | 0.7407 | 0.1924 | Same as main FinBERT winner |
| Final candidate | Pruned core FinBERT | 0.6974 | 0.7294 | 0.2304 | Best regression-oriented pruned variant |
| Final candidate | Pruned hybrid FinBERT | 0.6842 | 0.7456 | 0.2165 | Best ROC AUC classifier |
| Pruning check | Pruned mid-20 FinBERT | 0.6974 | 0.74 | 0.1929 | Middle pruning variant |