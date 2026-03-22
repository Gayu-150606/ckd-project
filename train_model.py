"""
=============================================================
  Chronic Kidney Disease Prediction - Model Training Script
  Author  : ML Project
  Dataset : UCI CKD Dataset (kidney_disease.csv)
=============================================================
"""

import os
import warnings
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for servers
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 0.  Paths
# ─────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, "kidney_disease.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
GRAPH_DIR  = os.path.join(BASE_DIR, "static", "graphs")
os.makedirs(GRAPH_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# 1.  Load Data
# ─────────────────────────────────────────────
print("\n[1/6]  Loading dataset …")
df = pd.read_csv(DATA_PATH)
print(f"       Shape: {df.shape}")

# drop unnamed / id columns if present
df.drop(columns=[c for c in df.columns if "unnamed" in c.lower() or c.lower() == "id"],
        errors="ignore", inplace=True)

# ─────────────────────────────────────────────
# 2.  Pre-processing
# ─────────────────────────────────────────────
print("\n[2/6]  Pre-processing …")

# --- 2a. standardise column names
df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

# --- 2b. replace '?' and similar placeholders with NaN
df.replace(["?", "\t?", " ", "\t"], np.nan, inplace=True)

# --- 2c. strip whitespace from object columns
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# --- 2d. force numeric where possible
num_cols = ["age", "bp", "sg", "al", "su", "bgr", "bu", "sc", "sod",
            "pot", "hemo", "pcv", "wc", "rc"]
for col in num_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# --- 2e. fill missing values
#   numerical  → median
#   categorical → mode
for col in df.columns:
    if df[col].dtype in [np.float64, np.int64]:
        df[col].fillna(df[col].median(), inplace=True)
    else:
        df[col].fillna(df[col].mode()[0], inplace=True)

print(f"       Missing values after imputation: {df.isnull().sum().sum()}")

# --- 2f. target column
target_col = "classification"
df[target_col] = df[target_col].str.replace("ckd\t", "ckd").str.strip()
df[target_col] = df[target_col].map({"ckd": 1, "notckd": 0})
df.dropna(subset=[target_col], inplace=True)
df[target_col] = df[target_col].astype(int)

# --- 2g. encode remaining categorical features
cat_cols = df.select_dtypes(include="object").columns.tolist()
le_dict  = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    le_dict[col] = le

# --- 2h. features / target split
X = df.drop(columns=[target_col])
y = df[target_col]

feature_names = X.columns.tolist()
print(f"       Features used: {feature_names}")
print(f"       Class distribution:\n{y.value_counts().rename({1:'CKD', 0:'Not CKD'})}")

# --- 2i. scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- 2j. train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"       Train: {X_train.shape[0]}  Test: {X_test.shape[0]}")

# ─────────────────────────────────────────────
# 3.  Define & Train Models
# ─────────────────────────────────────────────
print("\n[3/6]  Training models …")

models = {
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost"      : XGBClassifier(n_estimators=100, use_label_encoder=False,
                                   eval_metric="logloss", random_state=42),
    "AdaBoost"     : AdaBoostClassifier(n_estimators=100, random_state=42),
}

results      = {}
conf_matrices= {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc  = accuracy_score (y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score   (y_test, y_pred, zero_division=0)
    f1   = f1_score       (y_test, y_pred, zero_division=0)

    results[name]       = {"Accuracy": acc, "Precision": prec,
                           "Recall": rec, "F1-Score": f1}
    conf_matrices[name] = confusion_matrix(y_test, y_pred)

    print(f"   {name:16s}  Acc={acc:.4f}  P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}")

# ─────────────────────────────────────────────
# 4.  Select Best Model
# ─────────────────────────────────────────────
print("\n[4/6]  Selecting best model …")
results_df   = pd.DataFrame(results).T
best_name    = results_df["F1-Score"].idxmax()
best_model   = models[best_name]
best_metrics = results[best_name]

print(f"       Best model : {best_name}")
print(f"       F1-Score   : {best_metrics['F1-Score']:.4f}")
print(f"       Accuracy   : {best_metrics['Accuracy']:.4f}")

# ─────────────────────────────────────────────
# 5.  Save Model + Scaler + Meta
# ─────────────────────────────────────────────
print("\n[5/6]  Saving model …")
payload = {
    "model"        : best_model,
    "scaler"       : scaler,
    "feature_names": feature_names,
    "le_dict"      : le_dict,
    "best_name"    : best_name,
    "metrics"      : best_metrics,
    "all_results"  : results,
}
with open(MODEL_PATH, "wb") as f:
    pickle.dump(payload, f)
print(f"       Saved → {MODEL_PATH}")

# ─────────────────────────────────────────────
# 6.  Generate Graphs
# ─────────────────────────────────────────────
print("\n[6/6]  Generating graphs …")

# ── Palette
PALETTE = ["#0ea5e9", "#10b981", "#f59e0b", "#ef4444"]
BG      = "#0f172a"
CARD    = "#1e293b"
TEXT    = "#f1f5f9"

plt.rcParams.update({
    "figure.facecolor" : BG,
    "axes.facecolor"   : CARD,
    "axes.edgecolor"   : "#334155",
    "axes.labelcolor"  : TEXT,
    "xtick.color"      : TEXT,
    "ytick.color"      : TEXT,
    "text.color"       : TEXT,
    "grid.color"       : "#334155",
    "grid.linewidth"   : 0.6,
    "font.family"      : "DejaVu Sans",
})

metrics_list = ["Accuracy", "Precision", "Recall", "F1-Score"]
model_names  = list(results.keys())

# ── 6a. Grouped bar chart – all metrics
fig, ax = plt.subplots(figsize=(12, 5.5))
x   = np.arange(len(model_names))
w   = 0.18
for i, metric in enumerate(metrics_list):
    vals = [results[m][metric] for m in model_names]
    bars = ax.bar(x + i*w, vals, w, label=metric,
                  color=PALETTE[i], alpha=0.9, zorder=3)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f"{v:.2f}", ha="center", va="bottom",
                fontsize=7.5, color=TEXT)

ax.set_xticks(x + w*1.5)
ax.set_xticklabels(model_names, fontsize=10)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Score", fontsize=11)
ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold",
             pad=14, color=TEXT)
ax.legend(framealpha=0.2, labelcolor=TEXT, fontsize=9)
ax.yaxis.grid(True, zorder=0)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(os.path.join(GRAPH_DIR, "comparison_bar.png"), dpi=130)
plt.close()

# ── 6b. Confusion matrices (2×2 grid)
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
fig.suptitle("Confusion Matrices", fontsize=15, fontweight="bold",
             color=TEXT, y=1.01)
for ax, (name, cm) in zip(axes.flatten(), conf_matrices.items()):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                linewidths=0.5, linecolor="#334155",
                xticklabels=["Not CKD", "CKD"],
                yticklabels=["Not CKD", "CKD"],
                cbar=False, ax=ax,
                annot_kws={"size": 13})
    ax.set_title(name, fontsize=12, fontweight="bold", pad=8)
    ax.set_xlabel("Predicted", fontsize=9)
    ax.set_ylabel("Actual",    fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(GRAPH_DIR, "confusion_matrices.png"),
            dpi=130, bbox_inches="tight")
plt.close()

# ── 6c. Radar / spider chart
from matplotlib.patches import FancyBboxPatch
angles = np.linspace(0, 2*np.pi, len(metrics_list), endpoint=False).tolist()
angles += angles[:1]
fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
ax.set_facecolor(CARD)
fig.patch.set_facecolor(BG)
for i, (name, color) in enumerate(zip(model_names, PALETTE)):
    vals = [results[name][m] for m in metrics_list]
    vals += vals[:1]
    ax.plot(angles, vals, color=color, linewidth=2.2, label=name)
    ax.fill(angles, vals, alpha=0.08, color=color)
ax.set_thetagrids(np.degrees(angles[:-1]), metrics_list, fontsize=10)
ax.set_ylim(0, 1)
ax.set_yticks([0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels(["0.25","0.50","0.75","1.00"], fontsize=7)
ax.grid(color="#334155", linewidth=0.7)
ax.set_title("Radar Chart – Model Metrics", fontsize=13,
             fontweight="bold", color=TEXT, pad=18)
ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1),
          fontsize=9, framealpha=0.2, labelcolor=TEXT)
fig.tight_layout()
fig.savefig(os.path.join(GRAPH_DIR, "radar_chart.png"),
            dpi=130, bbox_inches="tight")
plt.close()

# ── 6d. Feature importance (best model if tree-based)
if hasattr(best_model, "feature_importances_"):
    fi   = best_model.feature_importances_
    idx  = np.argsort(fi)[-12:]       # top-12
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(np.array(feature_names)[idx],
                   fi[idx], color="#0ea5e9", alpha=0.85)
    ax.set_xlabel("Importance", fontsize=10)
    ax.set_title(f"Feature Importances  ({best_name})",
                 fontsize=13, fontweight="bold", pad=10)
    ax.xaxis.grid(True, zorder=0); ax.set_axisbelow(True)
    for bar in bars:
        ax.text(bar.get_width() + 0.002,
                bar.get_y() + bar.get_height()/2,
                f"{bar.get_width():.3f}",
                va="center", fontsize=8, color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(GRAPH_DIR, "feature_importance.png"),
                dpi=130, bbox_inches="tight")
    plt.close()
    print("       Feature importance graph saved.")

print("\n✅  Training complete!\n")
print(results_df.round(4).to_string())
print(f"\n🏆  Best Model : {best_name}")
