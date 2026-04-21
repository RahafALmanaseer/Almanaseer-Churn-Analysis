"""
Project: Hyperparameter Tuning & Nested Cross-Validation
Goal: 
Check for 'Selection Bias' when searching for the best model settings.
- Decision Tree: Large grid (135 options) -> High risk of finding a 'lucky' setting.
- Random Forest: Small grid (18 options) -> More stable and reliable.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt
import seaborn as sns

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold, train_test_split
)
from sklearn.metrics import f1_score

os.makedirs("results", exist_ok=True)

NUMERIC_FEATURES = [
    "tenure", "monthly_charges", "total_charges",
    "num_support_calls", "senior_citizen",
    "has_partner", "has_dependents", "contract_months",
]

# 
# Load and Split Data

df = pd.read_csv("telecom_churn.csv")
X = df[NUMERIC_FEATURES]
y = df["churned"]

# Split data: 80% for training and 20% for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print(f"Data Loaded: {len(X_train)} training rows, {len(X_test)} testing rows.\n")


# PART 1 
print("=" * 60)
print("PART 1 — GridSearchCV (Standard Tuning)")
print("=" * 60)

param_grid_full = {
    "n_estimators":      [50, 100, 200],
    "max_depth":         [3, 5, 10, 20, None],
    "min_samples_split": [2, 5, 10],
}

inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rf_base  = RandomForestClassifier(class_weight="balanced", random_state=42)

grid_search = GridSearchCV(
    estimator=rf_base,
    param_grid=param_grid_full,
    scoring="f1",
    cv=inner_cv,
    n_jobs=-1,
    verbose=1,
)

print("Tuning Random Forest (Checking 225 total combinations)...")
grid_search.fit(X_train, y_train)

print(f"\nBest Settings Found: {grid_search.best_params_}")
print(f"Validation F1 Score: {grid_search.best_score_:.4f}")

# Create a Heatmap to visualize the tuning results
results_df = pd.DataFrame(grid_search.cv_results_)
best_mss = grid_search.best_params_["min_samples_split"]
mask = results_df["param_min_samples_split"] == best_mss
sub  = results_df[mask].copy()

sub["depth_label"] = sub["param_max_depth"].apply(lambda v: "None" if v is None else str(v))
depth_order = ["3", "5", "10", "20", "None"]

pivot = sub.pivot_table(index="depth_label", columns="param_n_estimators", values="mean_test_score")
pivot = pivot.reindex(depth_order)


plt.figure(figsize=(8, 5))
sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlOrRd")
plt.title(f"GridSearch F1 - Depth vs Estimators (MSS={best_mss})")
plt.tight_layout()
plt.savefig("results/heatmap_gridsearch.png")
plt.close()
print("Heatmap saved to results folder.")

# PART 2 
print("\n" + "=" * 60)
print("PART 2 — Nested CV (Checking for Selection Bias)")
print("=" * 60)

outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=99)

# RF:
rf_param_grid = {
    "n_estimators":      [50, 100],
    "max_depth":         [5, 10, None],
    "min_samples_split": [2, 5, 10],
}

# DT: 
dt_param_grid = {
    "max_depth":         [3, 5, 10, 20, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf":  [1, 2, 4],
    "max_features":      ["sqrt", "log2", None],
}

def run_nested_cv(estimator, param_grid, label):
    """Runs a 5x5 Nested CV and returns scores."""
    inner_cv_nested = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    outer_scores, inner_scores = [], []

    for fold, (tr_idx, te_idx) in enumerate(outer_cv.split(X, y), 1):
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_te, y_te = X.iloc[te_idx], y.iloc[te_idx]

        gs = GridSearchCV(estimator, param_grid, scoring="f1", cv=inner_cv_nested, n_jobs=-1)
        gs.fit(X_tr, y_tr)

        y_pred = gs.best_estimator_.predict(X_te)
        outer_f1 = f1_score(y_te, y_pred, zero_division=0)

        inner_scores.append(gs.best_score_)
        outer_scores.append(outer_f1)
        print(f"[{label}] Fold {fold}: Inner Score={gs.best_score_:.4f} | Outer Score={outer_f1:.4f}")

    return np.array(inner_scores), np.array(outer_scores)

print("\n--- Testing Random Forest (Small Grid) ---")
rf_inner, rf_outer = run_nested_cv(
    RandomForestClassifier(class_weight="balanced", random_state=42),
    rf_param_grid, "RF"
)

print("\n--- Testing Decision Tree (Large Grid) ---")
dt_inner, dt_outer = run_nested_cv(
    DecisionTreeClassifier(class_weight="balanced", random_state=42),
    dt_param_grid, "DT"
)

# Calculate the gap 
rf_gap = (rf_inner - rf_outer).mean()
dt_gap = (dt_inner - dt_outer).mean()

table = pd.DataFrame({
    "Model Type": ["RF (Small Grid)", "DT (Large Grid)"],
    "Inner Score (Optimistic)": [f"{rf_inner.mean():.4f}", f"{dt_inner.mean():.4f}"],
    "Outer Score (Honest)": [f"{rf_outer.mean():.4f}", f"{dt_outer.mean():.4f}"],
    "Selection Bias Gap": [f"{rf_gap:+.4f}", f"{dt_gap:+.4f}"],
})

print("\nFINAL COMPARISON:")
print(table.to_string(index=False))

# Visualization: 
plt.figure(figsize=(7, 5))
plt.bar(["RF Gap", "DT Gap"], [rf_gap, dt_gap], color=["blue", "orange"])
plt.axhline(0, color='black', lw=1)
plt.ylabel("Gap Score (Inner - Outer)")
plt.title("Selection Bias Comparison\n(Larger gap means more overfitting to settings)")
plt.savefig("results/gap_comparison.png")
plt.close()

print("\nAll tasks finished. Check the 'results' folder for output files.")