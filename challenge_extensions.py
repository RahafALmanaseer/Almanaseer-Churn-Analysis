"""
Project: Telecom Churn Challenge Extensions
Steps:
1. Threshold Tuning for business decisions.
2. Comparing Feature Importance methods.
3. Creating a custom Voting Ensemble.
"""
import os
if not os.path.exists('results'):
    os.makedirs('results')
    
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    classification_report, precision_recall_curve, auc
)
from sklearn.inspection import permutation_importance
from imblearn.ensemble import BalancedRandomForestClassifier

# Load the dataset
df = pd.read_csv("telecom_churn.csv")

# Converting text columns to numbers 
cat_cols = df.select_dtypes(include="object").columns.tolist()
cat_cols = [c for c in cat_cols if c not in ("customer_id",)]
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

# Cleaning total_charges:
df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce").fillna(0)

# Split data into Features (X) and Target (y)
feature_cols = [c for c in df.columns if c not in ("customer_id", "churned")]
X = df[feature_cols].values
y = df["churned"].values

# Train/Test split 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)


# Model 1: Logistic Regression 
lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
lr.fit(X_train_sc, y_train)

# Model 2: Simple Decision Tree
dt = DecisionTreeClassifier(class_weight="balanced", random_state=42)
dt.fit(X_train, y_train)

# Model 3: Random Forest 
brf = BalancedRandomForestClassifier(n_estimators=200, random_state=42)
brf.fit(X_train, y_train)

# TIER 1: Threshold Tuning
print("-" * 40)
print("TIER 1: Finding the best Decision Threshold")
print("-" * 40)

# Get the probabilities instead of just 0 or 1
y_proba = brf.predict_proba(X_test)[:, 1]

# Testing different thresholds from 0.1 to 0.9
thresholds = np.arange(0.10, 0.95, 0.05)
results = []

for t in thresholds:
    y_pred_t = (y_proba >= t).astype(int)
    p = precision_score(y_test, y_pred_t, zero_division=0)
    r = recall_score(y_test, y_pred_t, zero_division=0)
    f = f1_score(y_test, y_pred_t, zero_division=0)
    results.append({"threshold": t, "precision": p, "recall": r, "f1": f})

sweep_df = pd.DataFrame(results)

best_f1_row = sweep_df.loc[sweep_df["f1"].idxmax()]
print(f"Best Threshold for F1: {best_f1_row['threshold']:.2f}")
print(f"Results: F1={best_f1_row['f1']:.4f}, Recall={best_f1_row['recall']:.4f}")

plt.figure(figsize=(8, 5))
plt.plot(sweep_df["threshold"], sweep_df["precision"], label="Precision", marker='o')
plt.plot(sweep_df["threshold"], sweep_df["recall"], label="Recall", marker='s')
plt.plot(sweep_df["threshold"], sweep_df["f1"], label="F1 Score", marker='^')
plt.axvline(best_f1_row["threshold"], color='r', linestyle='--', label=f"Best F1 ({best_f1_row['threshold']:.2f})")
plt.title("Precision, Recall, and F1 vs. Threshold")
plt.xlabel("Threshold")
plt.ylabel("Score")
plt.legend()
plt.grid(True)
plt.savefig("results/threshold_tuning.png")
plt.show()

print("\n[Business Note]")
print("If Petra Telecom wants to catch as many churners as possible (High Recall),")
print("we should use a lower threshold. If we want to be very sure about who we call,")
print("we use the threshold that maximizes the F1 score.")

# TIER 2: 
print("\n" + "-" * 40)
print("TIER 2: Which features matter the most?")
print("-" * 40)

# Method 1: 
mdi_imp = brf.feature_importances_

# Method 2: Permutation 
perm_result = permutation_importance(brf, X_test, y_test, n_repeats=5, random_state=42)
perm_imp = perm_result.importances_mean

perm_ranking = np.argsort(perm_imp)[::-1]
print("Top 5 Features (Permutation):")
for i in range(5):
    idx = perm_ranking[i]
    print(f" {i+1}. {feature_cols[idx]}: {perm_imp[idx]:.4f}")

plt.figure(figsize=(10, 6))
top_features = [feature_cols[i] for i in perm_ranking[:10]]
top_importances = perm_imp[perm_ranking[:10]]
plt.barh(top_features[::-1], top_importances[::-1], color='skyblue')
plt.title("Top 10 Features (Permutation Importance)")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("results/feature_importance.png")
plt.show()

print("\n[Analysis]")
print("MDI can sometimes overrate numeric columns with many unique values.")
print("Permutation Importance is usually more 'honest' about what drives the model.")

# TIER 3: 
print("\n" + "-" * 40)
print("TIER 3: Custom Ensemble (Voting)")
print("-" * 40)

class SimpleEnsemble:
    """Combining the 3 models to get a better prediction"""
    def __init__(self, models):
        self.models = models 

    def predict(self, X_raw, X_scaled):
        preds = []
        for model, needs_scaling in self.models:
            data = X_scaled if needs_scaling else X_raw
            preds.append(model.predict(data))
        
        preds = np.array(preds)
        final_vote = np.apply_along_axis(lambda x: np.bincount(x).argmax(), axis=0, arr=preds)
        return final_vote

    def predict_proba(self, X_raw, X_scaled):
        all_probs = []
        for model, needs_scaling in self.models:
            data = X_scaled if needs_scaling else X_raw
            all_probs.append(model.predict_proba(data))
        return np.mean(all_probs, axis=0)

my_ensemble = SimpleEnsemble([
    (lr, True), 
    (dt, False), 
    (brf, False)
])

ensemble_preds = my_ensemble.predict(X_test, X_test_sc)
print("Ensemble Performance Report:")
print(classification_report(y_test, ensemble_preds))

def get_auc(probs):
    p, r, _ = precision_recall_curve(y_test, probs[:, 1])
    return auc(r, p)

print(f"Random Forest PR-AUC: {get_auc(brf.predict_proba(X_test)):.4f}")
print(f"Ensemble PR-AUC:      {get_auc(my_ensemble.predict_proba(X_test, X_test_sc)):.4f}")

plt.figure(figsize=(8, 5))
rf_probs = brf.predict_proba(X_test)[:, 1]
ens_probs = my_ensemble.predict_proba(X_test, X_test_sc)[:, 1]
p_rf, r_rf, _ = precision_recall_curve(y_test, rf_probs)
p_ens, r_ens, _ = precision_recall_curve(y_test, ens_probs)
plt.plot(r_rf, p_rf, label=f"Random Forest (AUC={get_auc(brf.predict_proba(X_test)):.2f})")
plt.plot(r_ens, p_ens, label=f"Ensemble (AUC={get_auc(my_ensemble.predict_proba(X_test, X_test_sc)):.2f})")
plt.title("PR Curve Comparison")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.savefig("results/ensemble_comparison.png")
plt.show()

print("\nAll tasks completed successfully.")