import pandas as pd
import numpy as np
import json
import shap
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

import re
import os

import matplotlib.pyplot as plt
import seaborn as sns

OUT_DIR = "outputs/unsupervised_results"
os.makedirs(OUT_DIR, exist_ok=True)
OUT_DIR_MODELS = "outputs/model_results"
os.makedirs(OUT_DIR_MODELS, exist_ok=True)

df = pd.read_csv("data/processed/Cleaned_ML_Dataset_v3_clustered.csv")

# ==========================================
# 1. CORRELATION MATRIX PNG
# ==========================================
print("Generating correlation heatmap...")
key_keywords = ['duration', 'freq', 'imp', 'influence', 'Target', 'age', 'income', 'education']
corr_cols = [c for c in df.columns if any(k in c for k in key_keywords) and df[c].nunique() > 1]
if 'Target_Willing_RTD' in corr_cols:
    target_corr_all = df[corr_cols].corr()['Target_Willing_RTD'].abs().sort_values(ascending=False)
    corr_cols = target_corr_all.head(10).index.tolist()
else:
    corr_cols = corr_cols[:10]

corr = df[corr_cols].corr()
fig, ax = plt.subplots(figsize=(12, 10))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, vmin=-1, vmax=1, ax=ax,
            annot_kws={'size': 12, 'weight': 'bold'}, linewidths=1)
ax.set_title('Correlation Heatmap — Top 10 Target Predictors', fontsize=16, fontweight='bold', pad=20)
plt.xticks(rotation=45, ha='right', fontsize=11)
plt.yticks(fontsize=11)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/03_correlation_heatmap.png", dpi=200, bbox_inches='tight')
plt.close()

# ==========================================
# 2. SHAP PNGs
# ==========================================
print("Generating SHAP plots...")
TARGET = "Target_Willing_RTD"
LEAKY_FEATURES = ["try_new_rtd_coffee", "try_new_rtd_tea"]
drop_cols = [TARGET] + [c for c in LEAKY_FEATURES if c in df.columns]
X = df.drop(columns=drop_cols)
y = df[TARGET]

n_pos = y.sum()
n_neg = len(y) - n_pos

from sklearn.ensemble import RandomForestClassifier
rf_model = RandomForestClassifier(n_estimators=300, max_depth=6, class_weight='balanced', min_samples_leaf=3, random_state=42)

scaler = StandardScaler()
X_clean = X.copy()
clean_names = {c: re.sub(r'[\[\]<>]', '_', c) for c in X_clean.columns}
X_clean = X_clean.rename(columns=clean_names)
X_scaled = pd.DataFrame(scaler.fit_transform(X_clean), columns=X_clean.columns, index=X_clean.index)

smote = SMOTE(random_state=42, k_neighbors=min(3, (y == 0).sum() - 1))
X_res, y_res = smote.fit_resample(X_scaled, y)

rf_model.fit(X_res, y_res)
explainer = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(X_scaled)[1] if isinstance(explainer.shap_values(X_scaled), list) else explainer.shap_values(X_scaled)
if len(shap_values.shape) > 2:
    shap_values = shap_values[:, :, 1]

mean_abs_shap = np.abs(shap_values).mean(axis=0)
top_idx = np.argsort(mean_abs_shap)[-10:]
top_features = X_scaled.columns[top_idx]

# Box plot
plt.figure(figsize=(10, 8))
shap_df = pd.DataFrame(data=shap_values[:, top_idx], columns=top_features)
sns.boxplot(data=shap_df, orient='h', palette='coolwarm')
plt.axvline(0, color='red', linestyle='--', linewidth=1.5)
plt.title("SHAP Feature Importance (Distribution of Top 10)", fontsize=16, fontweight='bold', pad=20)
plt.xlabel("SHAP Value (Impact on Model Output)", fontsize=12)
plt.yticks(fontsize=12)
plt.tight_layout()
plt.savefig(f"{OUT_DIR_MODELS}/03_shap_importance.png", dpi=200, bbox_inches='tight')
plt.close()

# Bar plot
plt.figure(figsize=(10, 6))
top_mean_shap = mean_abs_shap[top_idx]
sns.barplot(x=top_mean_shap, y=top_features, palette='magma')
plt.title("SHAP Mean |Impact| (Top 10 Factors)", fontsize=16, fontweight='bold', pad=20)
plt.xlabel("mean(|SHAP value|)", fontsize=12)
plt.yticks(fontsize=12)
for i, v in enumerate(top_mean_shap):
    plt.text(v + 0.01, i, f"{v:.3f}", va='center', fontsize=10, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUT_DIR_MODELS}/04_shap_bar.png", dpi=200, bbox_inches='tight')
plt.close()

print("All PNGs exported successfully!")
