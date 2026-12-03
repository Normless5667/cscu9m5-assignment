# CSCU9M5 Introduction to Machine Learning — Assignment (30068298)

Predicting **infrastructure failure risk** from the Urban Infrastructure dataset (`urbandata.csv`), reported as a one-page A3 poster.

## Contents

| File | What it is |
|---|---|
| `PLAN.md` | Plan written before any modelling: question, metric choice, planned experiment grid |
| `run_experiments.py` | Full experimental script: cleaning, split, 18 model/hyperparameter configurations, evaluation |
| `results.md` | Every configuration's validation metrics, final test metrics, confusion matrix |
| `table_hyperparams.csv` | Hyperparameter search log (model, settings, accuracy, F1, AUC) |
| `table_importance.csv` | Feature importance / coefficients for the final model |
| `table_inspector_bias.csv` | Post-hoc check: does the model behave differently across inspector groupings? |
| `poster_text.md` | Poster text (the source for the submitted A3 PDF) |

## Method summary

- **Split**: stratified by the target, 319 / 68 / 69 (train / validation / test). The test set was held out and only evaluated once, with the final model refit on train + validation.
- **Cleaning**: one duplicated/implausible categorical value (`sumer`) and one malformed string (`morni7ng`) found by inspecting value counts; both fixed. Outlier check on `material_flexibility`.
- **Models compared**: logistic regression (L1/L2, several `C`), decision tree (`max_depth`, `min_samples_leaf`, cost-complexity pruning), and a small MLP.
- **Selection criterion**: validation F1 first, ROC-AUC as tie-break. Accuracy alone was rejected because the negative class dominates (~64% all-zero baseline).
- **Final model**: logistic regression, `C=0.1`, L2 penalty.

## Key result

| Metric | Validation | Test |
|---|---|---|
| Accuracy | 0.971 | 0.899 |
| Precision | 0.960 | 0.950 |
| Recall | 0.960 | 0.760 |
| F1 | 0.960 | 0.844 |
| ROC-AUC | 0.987 | 0.942 |

Test confusion matrix: TN 43, FP 1, FN 6, TP 19.
Baseline (predict all negative) accuracy is 63.8%, so the gain is real, but the recall gap between validation (0.960) and test (0.760) is the main caveat.

## Reproduce

```
python -m pip install pandas scikit-learn
python run_experiments.py
```

Requires `urbandata.csv` in the same directory (not committed: the dataset is course material).

## AI use

Per the module AI policy (AI Planning allowed), AI assistance was used for planning, environment setup and checking the experimental design. The analysis and written discussion are the author's own. See the submitted cover sheet for the full declaration.
