## Validation comparison (model selection)

| Model | PR-AUC | ROC-AUC | Fit (s) |
|---|---|---|---|
| baseline_majority | 0.265 | 0.500 | 0.01 |
| baseline_logreg | 0.642 | 0.836 | 0.02 |
| logreg_balanced | 0.642 | 0.836 | 0.02 |
| random_forest_balanced | 0.629 | 0.836 | 0.22 |
| hist_gb_balanced | 0.639 | 0.832 | 0.95 |

## Test set (logreg_balanced, n=1409)

ROC-AUC **0.843**, PR-AUC **0.633** (no-skill PR-AUC = churn rate 0.265)

| Threshold | Precision | Recall | F1 | F2 | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|
| 0.50 | 0.506 | 0.783 | 0.615 | 0.706 | 293 | 286 | 81 | 749 |
| 0.30 | 0.435 | 0.933 | 0.593 | 0.759 | 349 | 454 | 25 | 581 |
