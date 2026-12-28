"""
train_model.py
--------------
This script:
  1. Loads and cleans the dataset
  2. Trains a Random Forest Classifier
  3. Evaluates the model
  4. Saves graphs + the trained model
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # Non-interactive backend (needed in servers)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_curve, auc
)
from sklearn.preprocessing import StandardScaler

# ── Paths ────────────────────────────────────────────────────────────────────
os.makedirs("static/graphs", exist_ok=True)   # Flask will serve from here
os.makedirs("models",        exist_ok=True)

# =============================================================================
# STEP 1 – Load dataset
# =============================================================================
print("\n📂 Loading dataset...")
df = pd.read_csv("dataset.csv")
print(f"   Shape: {df.shape}")
print(df.head(3))

# =============================================================================
# STEP 2 – Data Preprocessing
# =============================================================================
print("\n🔧 Preprocessing data...")

# 2a. Check missing values
print("   Missing values per column:")
print(df.isnull().sum())

# 2b. Fill missing values with column median (robust to outliers)
for col in df.columns:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].median())

print("   After imputation – missing values:", df.isnull().sum().sum())

# =============================================================================
# STEP 3 – Feature Selection
# =============================================================================
FEATURES = ["cpu_usage", "memory_usage", "temperature",
            "disk_io", "network_usage", "error_rate", "uptime_hours"]
TARGET   = "failure"

X = df[FEATURES]
y = df[TARGET]

print(f"\n🎯 Features: {FEATURES}")
print(f"   Class distribution:\n{y.value_counts()}")

# =============================================================================
# STEP 4 – Train / Test Split
# =============================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n✂️  Train: {len(X_train)} | Test: {len(X_test)}")

# =============================================================================
# STEP 5 – Feature Scaling
# =============================================================================
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# =============================================================================
# STEP 6 – Model Training
# =============================================================================
print("\n🌲 Training Random Forest Classifier...")
model = RandomForestClassifier(
    n_estimators=100,   # 100 decision trees
    max_depth=10,       # prevent overfitting
    random_state=42,
    class_weight="balanced"   # handle class imbalance
)
model.fit(X_train_sc, y_train)
print("   Training complete!")

# =============================================================================
# STEP 7 – Model Evaluation
# =============================================================================
y_pred = model.predict(X_test_sc)
y_prob = model.predict_proba(X_test_sc)[:, 1]

acc = accuracy_score(y_test, y_pred)
print(f"\n📊 Accuracy: {acc * 100:.2f}%")
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=["No Failure", "Failure"]))

# =============================================================================
# STEP 8 – Save Graphs
# =============================================================================

# ── 8a. Confusion Matrix ─────────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="RdYlGn",
            xticklabels=["No Failure", "Failure"],
            yticklabels=["No Failure", "Failure"])
plt.title("Confusion Matrix", fontsize=14, fontweight="bold")
plt.ylabel("Actual"); plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("static/graphs/confusion_matrix.png", dpi=120)
plt.close()
print("   ✅ Saved: confusion_matrix.png")

# ── 8b. Feature Importance ───────────────────────────────────────────────────
importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
plt.figure(figsize=(7, 5))
importances.plot(kind="barh", color=sns.color_palette("viridis", len(FEATURES)))
plt.title("Feature Importance", fontsize=14, fontweight="bold")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("static/graphs/feature_importance.png", dpi=120)
plt.close()
print("   ✅ Saved: feature_importance.png")

# ── 8c. ROC Curve ────────────────────────────────────────────────────────────
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color="#e74c3c", lw=2, label=f"ROC curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlim([0, 1]); plt.ylim([0, 1.02])
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve", fontsize=14, fontweight="bold")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("static/graphs/roc_curve.png", dpi=120)
plt.close()
print("   ✅ Saved: roc_curve.png")

# ── 8d. Distribution of Features ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
axes = axes.flatten()
palette = {0: "#27ae60", 1: "#e74c3c"}
for i, feat in enumerate(FEATURES):
    for label, color in palette.items():
        subset = df[df["failure"] == label][feat]
        axes[i].hist(subset, bins=25, alpha=0.6, color=color,
                     label=("No Failure" if label == 0 else "Failure"))
    axes[i].set_title(feat, fontweight="bold")
    axes[i].legend(fontsize=7)
axes[-1].set_visible(False)
fig.suptitle("Feature Distributions by Class", fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig("static/graphs/feature_distributions.png", dpi=120)
plt.close()
print("   ✅ Saved: feature_distributions.png")

# ── 8e. Correlation Heatmap ───────────────────────────────────────────────────
plt.figure(figsize=(8, 6))
sns.heatmap(df[FEATURES + ["failure"]].corr(), annot=True, fmt=".2f",
            cmap="coolwarm", square=True, linewidths=0.5)
plt.title("Correlation Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("static/graphs/correlation_heatmap.png", dpi=120)
plt.close()
print("   ✅ Saved: correlation_heatmap.png")

# =============================================================================
# STEP 9 – Save Model & Scaler
# =============================================================================
joblib.dump(model,  "models/rf_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
print("\n💾 Model saved  → models/rf_model.pkl")
print("💾 Scaler saved → models/scaler.pkl")
print("\n🎉 Training pipeline complete!")
