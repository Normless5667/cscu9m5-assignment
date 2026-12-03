**Course:** CSCU9M5 Introduction to Machine Learning  
**Title:** Urban Infrastructure Failure Risk  
**Student ID:** 30068298  

---

### 1. Project Methodology

A leakage-free `scikit-learn` pipeline comparing Logistic Regression, Decision Trees, and Multi-Layer Perceptron Neural Networks across a stratified 70%/15%/15% split establishes a rigorous framework for predicting urban infrastructure failure (`failure` 
 {0, 1}). The 456 inspection records are partitioned by `failure` status into training (`[__]` samples), validation (`[__]` samples), and held-out test (`[__]` samples) subsets so that class proportions remain constant and the test set remains strictly untouched until final evaluation. To prevent data leakage from validation or test samples into model training, identifier removal, training-set imputation, outlier capping, one-hot encoding, and feature standardisation are encapsulated inside a unified `sklearn.pipeline.Pipeline`. Within each model family, six hyperparameter configurations (18 models in total) are benchmarked on the validation set, and the highest-scoring configuration is retrained on the combined training and validation data before single-pass testing.

---

### 2. Data Understanding

Exploratory analysis of the 456 infrastructure observations (11 predictors and the binary target `failure`) reveals a healthy 63%/37% class balance (288 non-failures and 168 failures), sparse missingness across five numeric attributes, one non-numeric identifier, and one near-constant sensor feature. Missing values appear only in `structural_mass_ratio` (1), `recent_precipitation` (2), `infrastructure_age` (4), `vibration_exposure` (1), and `moisture_stress` (3), making class oversampling unnecessary while requiring principled imputation. Crucially, `inspector_id` (integer values 1–11) denotes individual field inspectors rather than a physical quantity; encoding it as a numeric variable would falsely imply that inspector 11 is ten times larger than inspector 1 and severely distort linear coefficients and distance-sensitive models. Meanwhile, `vibration_exposure` has a mean of 4.96 and a standard deviation of just 0.08 (range 4.74–5.25), indicating almost no variance and suggesting minimal predictive utility. The table below summarises each variable's type, missingness, and preprocessing treatment.

| Variable | Type / Role | Missing | Key Observation & Treatment |
|---|---|---|---|
| `inspector_id` | Identifier (1–11) | 0 | Nominal staff code; excluded from model features to avoid a false ordinal scale, but kept as a grouping column for post-hoc bias analysis |
| `material_flexibility` | Numeric | 0 | Mean 32.6, 75th pct 34.0, max 91.2; capped at 40 |
| `structural_mass_ratio` | Numeric | 1 | Imputed with training median; standardised |
| `recent_precipitation` | Numeric | 2 | Imputed with training median; standardised |
| `infrastructure_age` | Numeric | 4 | Imputed with training median; standardised |
| `surface_debris` | Numeric | 0 | Complete continuous feature; standardised |
| `vibration_exposure` | Numeric | 1 | Mean 4.96, SD 0.08 (near-zero variance); median-imputed |
| `asset_density` | Numeric | 0 | Complete continuous feature; standardised |
| `moisture_stress` | Numeric | 3 | Imputed with training median; standardised |
| `inspection_season` | Categorical (4 classes) | 0 | One-hot encoded (4 dummy features) |
| `inspection_window` | Categorical (4 classes) | 0 | One-hot encoded (4 dummy features) |
| `failure` | Binary Target (0 / 1) | 0 | 288 intact (63%) vs. 168 failed (37%); stratification key |

---

### 3. Data Preparation

Histogram inspection uncovered an isolated extreme outlier in `material_flexibility` (mean 32.6, 75th percentile 34.0, maximum 91.2), prompting targeted winsorisation at 40 alongside leakage-safe imputation, encoding, and scaling. First, `inspector_id` is discarded because it encodes nominal staff labels rather than structural risk, and missing values in the five incomplete numeric columns are imputed using medians computed strictly from the training split (with modal imputation configured for categorical features). Comparing pre- and post-cleaning histograms of `material_flexibility` confirms that capping values above 40 to 40 removes extreme right-tail leverage while preserving the underlying distribution below the 75th percentile. Finally, `inspection_season` and `inspection_window` (four categories each) are one-hot encoded into eight binary indicators, and all features are standardised via `StandardScaler` inside the pipeline so every classifier trains on consistent, leakage-free inputs.

---

### 4. Modelling

Validation across 18 hyperparameter configurations spanning Logistic Regression, Decision Trees, and Neural Networks identified `[__]` (`[__]`) as the optimal model, achieving a validation F1-score of `[__]` and ROC-AUC of `[__]`. Because the 63:37 class distribution enables a trivial all-zero classifier to reach 63% accuracy without detecting any failures, F1-score and ROC-AUC serve as the primary model-selection metrics while accuracy, precision, and recall are tracked for diagnostic comparison. Six configurations were tuned per family: Logistic Regression varying regularisation `C` (0.01, 0.1, 1, 10) across L2 (`lbfgs`) and L1 (`liblinear`) solvers; Decision Trees varying `max_depth` (3, 5, 7, None), `min_samples_leaf` (1, 2, 5, 10), and `ccp_alpha` (0, 0.01); and `MLPClassifier` Neural Networks varying `hidden_layer_sizes` (`(8,)`, `(16, 8)`, `(32, 16)`, `(64, 32)`), L2 `alpha` (1e-4, 1e-3), and `learning_rate_init` (0.001, 0.01) with early stopping enabled. On the validation split, the best Logistic Regression achieved F1 `[__]` (ROC-AUC `[__]`), the best Decision Tree achieved F1 `[__]` (ROC-AUC `[__]`), and the best Neural Network achieved F1 `[__]` (ROC-AUC `[__]`). Guided by top validation F1-score (`[__]`), the `[__]` configuration was selected and retrained on the combined training and validation data (`[__]` samples) prior to final testing.

---

### 5. Results and Errors

Evaluated once on the held-out test set (`[__]` observations), the retrained `[__]` model attained an F1-score of `[__]`, ROC-AUC of `[__]`, accuracy of `[__]`, precision of `[__]`, and recall of `[__]`. The 2×2 test confusion matrix records `[__]` true negatives, `[__]` false positives, `[__]` false negatives, and `[__]` true positives, highlighting a sharp operational asymmetry between the two error types. False positives represent false alarms in which intact assets are flagged as failing, causing unnecessary field dispatches, wasted crew hours, and avoidable inspection expenditure. Conversely, false negatives represent missed failures that leave deteriorating assets unaddressed and risk severe municipal disruptions such as water and power outages, making high recall (`[__]`) alongside controlled precision (`[__]`) essential for infrastructure safety.

---

### 6. Insights

Cross-model feature attribution, inspector-level error stratification, and interpretability analysis identify `[__]` and `[__]` as the dominant failure drivers while exposing key trade-offs for municipal deployment. Triangulating absolute Logistic Regression coefficients, Decision Tree `feature_importances_`, and Neural Network permutation importances reveals strong agreement on `[__]` and `[__]` as leading predictors, whereas `vibration_exposure` contributes `[__]` signal, confirming the expectation from its 0.08 standard deviation. Grouping test-set accuracy across `inspector_id` (1–11) yields accuracies from `[__]` (inspector `[__]`) to `[__]` (inspector `[__]`), indicating `[__]` systematic data-collection bias across field personnel. Finally, interpretability strongly favours transparent models in public infrastructure: Logistic Regression directly quantifies risk shifts
showing that each unit increase in `[__]` changes failure odds by `[__]`
whereas Neural Networks function as black boxes that are harder for engineers to audit and justify.

---

### 7. References

[1] Cox, D. R. (1958). The regression analysis of binary sequences. *Journal of the Royal Statistical Society: Series B (Methodological)*, 20(2), 215-232.

[2] Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984). *Classification and Regression Trees*. Wadsworth & Brooks/Cole.

[3] Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.

[4] LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. *Nature*, 521(7553), 436-444.
