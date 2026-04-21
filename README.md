# M5B-Stretch: Hyperparameter Tuning & Challenge Extensions

## Overview
This project explores **hyperparameter tuning**, **nested cross-validation**, and **advanced model evaluation** techniques on the Telecom Churn dataset.

---

## Part 1: Hyperparameter Tuning (`Stretch_Hyperparameter_Tuning.py`)

### GridSearchCV on Random Forest
Performed an exhaustive grid search over 45 hyperparameter combinations with 5-fold stratified CV.

**Key Results**:
- **Best F1 Score (Validation)**: `0.5017`
- **Best Parameters**: 
  - `max_depth`: 5
  - `n_estimators`: 200
  - `min_samples_split`: 10

**Analysis**:
- **Impact**: `max_depth` had the most significant impact. Shallow trees (depth=3) underfit, while performance peaked at `max_depth=5`.
- **Plateau**: Increasing depth beyond 5 (to 10 or 20) actually caused the F1 score to drop (as seen in the heatmap), indicating that the model starts to overfit the training folds.
- **Decision**: The "sweet spot" is clearly at moderate depth. I would not expand the grid towards more depth, but rather explore `max_features` to improve diversity.

**Output**: 
![GridSearch Heatmap](results/heatmap_gridsearch.png)

---

## Part 2: Nested Cross-Validation & Selection Bias

We compared Random Forest and Decision Tree using Nested CV to find the "Honest" score.

| Model | Grid Size | Inner F1 (Optimistic) | Outer F1 (Honest) | Selection Bias Gap |
|---|---|---|---|---|
| **Random Forest** | 18 combos | **0.4920** | **0.4848** | **+0.0072** |
| **Decision Tree** | 135 combos | **0.4689** | **0.4691** | **-0.0002** |

**Key Findings**:
- **Selection Bias**: The Random Forest showed a small positive gap of `+0.0072`. This confirms a slight "Optimistic Bias" where the grid search overestimates performance by a tiny margin.
- **Reliability**: The `best_score_` from Part 1 (0.5017) is highly trustworthy because the gap found in Nested CV is very small (< 0.01).
- **Comparison**: Even though the Decision Tree had a larger search grid (135 combos), its gap remained near zero, but its overall F1 score was lower than the Random Forest, confirming that bagging (RF) is superior for this dataset.

**Outputs**:
![Gap Comparison](results/gap_comparison.png)

---

## Challenge Extensions (`challenge_extensions.py`)

### Tier 1: Threshold Tuning
- **Optimal Threshold**: `0.50` (Maximizing F1).
- **Strategy**: For Petra Telecom, if the cost of losing a customer is high, we should lower the threshold to increase **Recall**, even if it reduces Precision.

![Threshold Sweep](results/threshold_sweep.png)

### Tier 2: Feature Importance
- **Top Feature**: `num_support_calls` is the strongest predictor of churn.
- **Observation**: `contract_months` showed negative importance in permutation, suggesting it might be adding noise to the current model version.

![Permutation Importance](results/permutation_vs_mdi.png)

---