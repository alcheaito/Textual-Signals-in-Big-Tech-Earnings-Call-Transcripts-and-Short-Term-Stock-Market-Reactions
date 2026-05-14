# Heterogeneous Effect Tests

This report compares the numeric surprise-control baseline with the plain Q&A TF-IDF model across event-context subgroups on the held-out chronological test window.

## all_test_rows
- Rows: 76
- Baseline accuracy: 0.6053
- Text-model accuracy: 0.6579
- Accuracy lift: 0.0526
- Baseline ROC AUC: 0.6794
- Text-model ROC AUC: 0.7216
- ROC AUC lift: 0.0423
- Baseline R^2: 0.1828
- Text-model R^2: 0.1849
- R^2 lift: 0.0021

## after_market
- Rows: 65
- Baseline accuracy: 0.5538
- Text-model accuracy: 0.6154
- Accuracy lift: 0.0615
- Baseline ROC AUC: 0.5910
- Text-model ROC AUC: 0.6485
- ROC AUC lift: 0.0575
- Baseline R^2: -0.0328
- Text-model R^2: -0.0307
- R^2 lift: 0.0021

## before_market
- Rows: 11
- Baseline accuracy: 0.9091
- Text-model accuracy: 0.9091
- Accuracy lift: 0.0000
- Baseline ROC AUC: 1.0000
- Text-model ROC AUC: 1.0000
- ROC AUC lift: 0.0000
- Baseline R^2: 0.8861
- Text-model R^2: 0.8884
- R^2 lift: 0.0024

## dual_beat
- Rows: 67
- Baseline accuracy: 0.5821
- Text-model accuracy: 0.6269
- Accuracy lift: 0.0448
- Baseline ROC AUC: 0.6559
- Text-model ROC AUC: 0.7000
- ROC AUC lift: 0.0441
- Baseline R^2: 0.2909
- Text-model R^2: 0.2728
- R^2 lift: -0.0181

## any_miss
- Rows: 9
- Baseline accuracy: 0.7778
- Text-model accuracy: 0.8889
- Accuracy lift: 0.1111
- Baseline ROC AUC: 0.8333
- Text-model ROC AUC: 0.8889
- ROC AUC lift: 0.0556
- Baseline R^2: -0.1050
- Text-model R^2: -0.0493
- R^2 lift: 0.0557

## mixed_surprise
- Rows: 8
- Baseline accuracy: 0.8750
- Text-model accuracy: 1.0000
- Accuracy lift: 0.1250
- Baseline ROC AUC: 1.0000
- Text-model ROC AUC: 1.0000
- ROC AUC lift: 0.0000
- Baseline R^2: -0.3426
- Text-model R^2: -0.2096
- R^2 lift: 0.1329
