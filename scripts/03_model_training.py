import pandas as pd
import numpy as np
import warnings, os, json
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, f1_score, make_scorer)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import matplotlib.pyplot as plt
import seaborn as sns
import shap

warnings.filterwarnings("ignore")
plt.rcParams['font.family'] = 'Ayuthaya'
OUT_DIR = "../outputs/model_results"
os.makedirs(OUT_DIR, exist_ok=True)

# =====================================================================
# PHASE 1: ENHANCED FEATURE ENGINEERING
# =====================================================================

LIKERT_MAP = {"1 ไม่สำคัญเลย": 1, "2 ไม่สำคัญ": 2, "3 เฉยๆ": 3,
              "4 สำคัญ": 4, "5 สำคัญมากที่สุด": 5}

TIME_SLOTS = ["05.00-8.59น.", "9.00-17.59น.", "18.00-21.59น.", "22.01-4.59น."]

def encode_timeslots(df, col, prefix):
    """Convert multi-select time slot text to binary columns."""
    for slot in TIME_SLOTS:
        short = slot.replace("น.", "").replace(".", "")
        df[f"{prefix}_{short}"] = df[col].apply(
            lambda x: 1 if pd.notna(x) and slot in str(x) else 0)
    df[f"{prefix}_none"] = df[col].apply(
        lambda x: 1 if pd.notna(x) and "ไม่ดู" in str(x) else 0)
    return df

def encode_multiselect(df, col, prefix, top_n=8):
    """Convert comma-separated multi-select to binary (top N categories)."""
    if col not in df.columns:
        return df
    all_items = []
    for val in df[col].dropna():
        items = [i.strip() for i in str(val).split(",")]
        all_items.extend(items)
    from collections import Counter
    top_items = [item for item, _ in Counter(all_items).most_common(top_n)
                 if item and "ไม่" not in item[:3]]
    for item in top_items:
        safe = item[:20].replace(" ", "_").replace("/", "_")
        df[f"{prefix}_{safe}"] = df[col].apply(
            lambda x: 1 if pd.notna(x) and item in str(x) else 0)
    return df

def encode_single_select(df, col, prefix, top_n=6):
    """One-hot encode a single-select column (top N)."""
    if col not in df.columns:
        return df
    top_vals = df[col].value_counts().head(top_n).index.tolist()
    for val in top_vals:
        safe = str(val)[:20].replace(" ", "_").replace("/", "_")
        df[f"{prefix}_{safe}"] = (df[col] == val).astype(int)
    return df

def phase1_feature_engineering(df):
    print("=" * 60)
    print(" PHASE 1: Enhanced Feature Engineering")
    print("=" * 60)

    # 1. Fix 2 Likert columns still in Thai text
    likert_cols = [c for c in df.columns if "Nutrition facts" in c or "โภชนาการ" in c]
    for c in likert_cols:
        if df[c].dtype == 'object':
            df[c] = df[c].map(LIKERT_MAP)
            print(f"  ✓ Fixed Likert: {c[:50]}...")

    # 2. Time slot columns (8 cols → 40 binary)
    time_cols = [c for c in df.select_dtypes('object').columns
                 if "ช่วงเวลา" in c and "เปิดรับสื่อ" in c]
    for c in time_cols:
        if "Weekday" in c or "จันทร์" in c:
            day = "wd"
        else:
            day = "we"
        if "โทรทัศน์" in c: media = "tv"
        elif "วิทยุ" in c: media = "radio"
        elif "นอกบ้าน" in c: media = "ooh"
        else: media = "online"
        df = encode_timeslots(df, c, f"time_{day}_{media}")
        print(f"  ✓ Time slots: {day}_{media}")

    # 3. Multi-select columns
    multiselect_map = {
        "คุณเห็นสื่อโฆษณาผ่านช่องทางใดบ้าง": ("ad_seen", 8),
        "การรับชมโฆษณาผ่านช่องทางใดที่มีอิทธิพล": ("ad_influence", 6),
        "คุณดูโทรทัศน์ช่องใดบ้าง": ("tv_ch", 8),
        "คุณดูรายการโทรทัศน์ประเภทใดบ้าง": ("tv_genre", 6),
        "คุณดูรายการโทรทัศน์ผ่านช่องทางไหน": ("tv_platform", 4),
        "สื่อนอกบ้านประเภทไหน": ("ooh_type", 6),
        "คุณใช้โซเชียลมีเดียใดบ้าง": ("social_use", 6),
        "คุณดูวิดีโอ/ซีรีส์/หนัง จากแพลตฟอร์มใดบ้าง": ("video_plat", 6),
        "คุณฟังเพลง/วิทยุ/รายการต่างๆ จากแพลตฟอร์มใดบ้าง": ("music_plat", 4),
        "คุณดื่มกาแฟพร้อมดื่ม (Ready to drink) แบรนด์ใดบ้าง": ("coffee_brand", 6),
        "คุณดื่มกาแฟพร้อมดื่ม (Ready to drink) ในโอกาส": ("coffee_moment", 4),
        "คุณรู้จักกาแฟแบรนด์ใหม่จากที่สื่อบ้าง": ("coffee_discovery", 5),
        "คุณดื่มชาพร้อมดื่ม แบรนด์ใดบ้าง": ("tea_brand", 6),
        "คุณดื่มชาพร้อมดื่ม ในโอกาส": ("tea_moment", 4),
        "คุณรู้จักชาแบรนด์ใหม่จากที่สื่อบ้าง": ("tea_discovery", 5),
    }
    text_cols = df.select_dtypes('object').columns.tolist()
    for keyword, (prefix, top_n) in multiselect_map.items():
        matched = [c for c in text_cols if keyword in c]
        if matched:
            df = encode_multiselect(df, matched[0], prefix, top_n)
            print(f"  ✓ Multi-select: {prefix}")

    # 4. Single-select columns
    single_map = {
        "น่าเชื่อถือมากที่สุด": ("trust_ch", 5),
        "สื่อนอกบ้านประเภทไหนที่คุณเห็นโฆษณาเป็นประจำมากที่สุด": ("ooh_most", 5),
        "วิทยุคลื่นอะไร": ("radio_st", 4),
        "วิดีโอ/ซีรีส์/หนัง จากแพลตฟอร์มใดบ่อยที่สุด": ("video_most", 5),
        "ฟังเพลง/วิทยุ/รายการต่างๆ จากแพลตฟอร์มใดบ่อยที่สุด": ("music_most", 4),
        "คุณดื่มกาแฟพร้อมดื่ม (Ready to drink) แบรนด์ใดบ่อยที่สุด": ("coffee_top", 5),
        "คุณซื้อกาแฟพร้อมดื่ม (Ready to drink) จากช่องทาง": ("coffee_buy", 4),
        "คุณดื่มชาพร้อมดื่ม (Ready to drink) แบรนด์ใดบ่อยที่สุด": ("tea_top", 5),
        "คุณซื้อชาพร้อมดื่ม (Ready to drink) จากช่องทาง": ("tea_buy", 4),
        "คุณดื่มกาแฟประเภทใดบ่อยที่สุด": ("coffee_type_freq", 4),
        "คุณชอบกาแฟประเภทใดมากที่สุด": ("coffee_type_fav", 4),
        "คุณดื่มชาประเภทใดบ่อยที่สุด": ("tea_type_freq", 4),
        "คุณชอบดื่มชาประเภทใดมากที่สุด": ("tea_type_fav", 3),
    }
    for keyword, (prefix, top_n) in single_map.items():
        matched = [c for c in text_cols if keyword in c]
        if matched:
            df = encode_single_select(df, matched[0], prefix, top_n)
            print(f"  ✓ Single-select: {prefix}")

    # 5. Remaining multi-select: coffee types, tea types
    for keyword, prefix in [("คุณดื่มกาแฟประเภทใดบ้าง", "coffee_type"),
                            ("คุณดื่มชาแบบใดบ้าง", "tea_type"),
                            ("น่าเชื่อถือ (เลือกได้หลายคำตอบ)", "trust_multi")]:
        matched = [c for c in text_cols if keyword in c]
        if matched:
            df = encode_multiselect(df, matched[0], prefix, 5)

    # 6. Drop all remaining text columns
    remaining_text = df.select_dtypes('object').columns.tolist()
    print(f"\n  Dropping {len(remaining_text)} remaining text columns")
    df = df.drop(columns=remaining_text)

    # 7. Fill remaining NaN with 0 (structural nulls)
    df = df.fillna(0)

    # Convert bool to int
    for c in df.select_dtypes('bool').columns:
        df[c] = df[c].astype(int)

    print(f"\n  ✅ Final feature count: {df.shape[1] - 1} features + 1 target")
    print(f"  ✅ Rows: {df.shape[0]}")
    return df


# =====================================================================
# PHASE 2: MODEL TRAINING & EVALUATION
# =====================================================================

def phase2_train_models(df):
    print("\n" + "=" * 60)
    print(" PHASE 2: Model Training & Evaluation")
    print("=" * 60)

    TARGET = "Target_Willing_RTD"
    LEAKY_FEATURES = ["try_new_rtd_coffee", "try_new_rtd_tea"]
    drop_cols = [TARGET] + [c for c in LEAKY_FEATURES if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df[TARGET]

    print(f"\n  ⚠️  Dropped leaky features: {LEAKY_FEATURES}")
    print(f"  Features: {X.shape[1]}")
    print(f"  Samples: {X.shape[0]}")
    print(f"  Class balance: {y.value_counts().to_dict()}")

    # Weight for imbalanced classes
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    scale_weight = n_neg / max(n_pos, 1) if n_neg > n_pos else n_pos / max(n_neg, 1)

    # Define models
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight='balanced', random_state=42, C=0.5),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight='balanced', max_depth=6,
            min_samples_leaf=3, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            scale_pos_weight=scale_weight, eval_metric='logloss',
            reg_alpha=1, reg_lambda=2, random_state=42, verbosity=0),
        "LightGBM": LGBMClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            is_unbalance=True, reg_alpha=1, reg_lambda=2,
            min_child_samples=5, random_state=42, verbose=-1),
    }

    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        'f1': 'f1', 'precision': 'precision', 'recall': 'recall',
        'roc_auc': 'roc_auc', 'accuracy': 'accuracy'
    }

    results = {}
    print("\n  Training with 5-Fold Stratified CV...\n")

    for name, model in models.items():
        # Use SMOTE pipeline
        pipeline = ImbPipeline([
            ('scaler', StandardScaler()),
            ('smote', SMOTE(random_state=42, k_neighbors=min(3, n_neg - 1) if n_neg > 1 else 1)),
            ('model', model)
        ])
        cv_results = cross_validate(pipeline, X, y, cv=cv, scoring=scoring,
                                     return_train_score=False, n_jobs=-1)
        metrics = {k: cv_results[f'test_{k}'].mean() for k in scoring}
        metrics_std = {k: cv_results[f'test_{k}'].std() for k in scoring}
        results[name] = {'mean': metrics, 'std': metrics_std}

        print(f"  📊 {name}")
        print(f"     F1: {metrics['f1']:.4f} (±{metrics_std['f1']:.4f})")
        print(f"     AUC-ROC: {metrics['roc_auc']:.4f} (±{metrics_std['roc_auc']:.4f})")
        print(f"     Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f}")
        print(f"     Accuracy: {metrics['accuracy']:.4f}")
        print()

    # ---- Ensemble (Soft Voting) ----
    ensemble = VotingClassifier(
        estimators=[
            ('rf', models["Random Forest"]),
            ('xgb', models["XGBoost"]),
            ('lgbm', models["LightGBM"]),
        ], voting='soft'
    )
    ens_pipeline = ImbPipeline([
        ('scaler', StandardScaler()),
        ('smote', SMOTE(random_state=42, k_neighbors=min(3, n_neg - 1) if n_neg > 1 else 1)),
        ('model', ensemble)
    ])
    ens_cv = cross_validate(ens_pipeline, X, y, cv=cv, scoring=scoring,
                             return_train_score=False, n_jobs=-1)
    ens_metrics = {k: ens_cv[f'test_{k}'].mean() for k in scoring}
    ens_std = {k: ens_cv[f'test_{k}'].std() for k in scoring}
    results["Ensemble (Voting)"] = {'mean': ens_metrics, 'std': ens_std}

    print(f"  🏆 Ensemble (Voting)")
    print(f"     F1: {ens_metrics['f1']:.4f} (±{ens_std['f1']:.4f})")
    print(f"     AUC-ROC: {ens_metrics['roc_auc']:.4f} (±{ens_std['roc_auc']:.4f})")
    print(f"     Precision: {ens_metrics['precision']:.4f} | Recall: {ens_metrics['recall']:.4f}")
    print(f"     Accuracy: {ens_metrics['accuracy']:.4f}")
    print()

    return results, X, y, models


# =====================================================================
# PHASE 3: VISUALIZATION & SHAP
# =====================================================================

def phase3_visualize(results, X, y, models):
    print("=" * 60)
    print(" PHASE 3: Visualization & Feature Importance")
    print("=" * 60)

    # 1. Model Comparison Chart
    model_names = list(results.keys())
    f1_scores = [results[m]['mean']['f1'] for m in model_names]
    auc_scores = [results[m]['mean']['roc_auc'] for m in model_names]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6']

    # F1 Score
    bars1 = axes[0].barh(model_names, f1_scores, color=colors, edgecolor='white')
    axes[0].set_title('F1-Score Comparison', fontsize=14, fontweight='bold')
    axes[0].set_xlim(0, 1.1)
    for bar, val in zip(bars1, f1_scores):
        axes[0].text(val + 0.02, bar.get_y() + bar.get_height()/2,
                    f'{val:.4f}', va='center', fontweight='bold')

    # AUC-ROC
    bars2 = axes[1].barh(model_names, auc_scores, color=colors, edgecolor='white')
    axes[1].set_title('AUC-ROC Comparison', fontsize=14, fontweight='bold')
    axes[1].set_xlim(0, 1.1)
    for bar, val in zip(bars2, auc_scores):
        axes[1].text(val + 0.02, bar.get_y() + bar.get_height()/2,
                    f'{val:.4f}', va='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/01_model_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: 01_model_comparison.png")

    # 2. Full Metrics Table
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.axis('off')
    headers = ['Model', 'F1-Score', 'AUC-ROC', 'Precision', 'Recall', 'Accuracy']
    rows = []
    for m in model_names:
        r = results[m]['mean']
        rows.append([m, f"{r['f1']:.4f}", f"{r['roc_auc']:.4f}",
                     f"{r['precision']:.4f}", f"{r['recall']:.4f}", f"{r['accuracy']:.4f}"])
    table = ax.table(cellText=rows, colLabels=headers, loc='center',
                     cellLoc='center', colColours=['#3498db']*6)
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)
    for (i, j), cell in table.get_celld().items():
        if i == 0:
            cell.set_text_props(color='white', fontweight='bold')
    plt.savefig(f"{OUT_DIR}/02_metrics_table.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: 02_metrics_table.png")

    # 3. SHAP Feature Importance (Best model: XGBoost)
    print("\n  Computing SHAP values (XGBoost)...")
    from imblearn.over_sampling import SMOTE
    import re
    scaler = StandardScaler()
    X_clean = X.copy()
    # Sanitize feature names for XGBoost (no brackets)
    clean_names = {c: re.sub(r'[\[\]<>]', '_', c) for c in X_clean.columns}
    X_clean = X_clean.rename(columns=clean_names)
    X_scaled = pd.DataFrame(scaler.fit_transform(X_clean), columns=X_clean.columns, index=X_clean.index)
    smote = SMOTE(random_state=42, k_neighbors=min(3, (y == 0).sum() - 1))
    X_res, y_res = smote.fit_resample(X_scaled, y)

    xgb_model = models["XGBoost"]
    xgb_model.fit(X_res, y_res)

    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_scaled)

    # Convert SHAP values to DataFrame for custom plotting
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(mean_abs_shap)[-10:]
    top_features = X_scaled.columns[top_idx]
    
    # Summary plot (Box plot instead of swarm)
    plt.figure(figsize=(10, 8))
    shap_df = pd.DataFrame(data=shap_values[:, top_idx], columns=top_features)
    sns.boxplot(data=shap_df, orient='h', palette='coolwarm')
    plt.axvline(0, color='red', linestyle='--', linewidth=1.5)
    plt.title("SHAP Feature Importance (Distribution of Top 10)", fontsize=16, fontweight='bold', pad=20)
    plt.xlabel("SHAP Value (Impact on Model Output)", fontsize=12)
    plt.yticks(fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/03_shap_importance.png", dpi=200, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: 03_shap_importance.png (Boxplot)")

    # Bar plot (Mean absolute impact)
    plt.figure(figsize=(10, 6))
    top_mean_shap = mean_abs_shap[top_idx]
    sns.barplot(x=top_mean_shap, y=top_features, palette='magma')
    plt.title("SHAP Mean |Impact| (Top 10 Factors)", fontsize=16, fontweight='bold', pad=20)
    plt.xlabel("mean(|SHAP value|)", fontsize=12)
    plt.yticks(fontsize=12)
    for i, v in enumerate(top_mean_shap):
        plt.text(v + 0.01, i, f"{v:.3f}", va='center', fontsize=10, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/04_shap_bar.png", dpi=200, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: 04_shap_bar.png (Custom Barplot)")

    # 4. Save results JSON
    save_results = {}
    for m in model_names:
        save_results[m] = {k: float(v) for k, v in results[m]['mean'].items()}
    with open(f"{OUT_DIR}/results.json", 'w', encoding='utf-8') as f:
        json.dump(save_results, f, indent=2, ensure_ascii=False)
    print("  ✓ Saved: results.json")

    # Find best model
    best = max(results.items(), key=lambda x: x[1]['mean']['f1'])
    print(f"\n  🏆 Best Model (by F1): {best[0]} → F1={best[1]['mean']['f1']:.4f}")

    return best


# =====================================================================
# MAIN
# =====================================================================
if __name__ == "__main__":
    df = pd.read_csv("../data/raw/BU Data from Survey Cases_final(3).csv")
    # Run 01_data_cleaning first if needed, or load pre-cleaned
    try:
        df = pd.read_csv("../data/processed/Cleaned_ML_Dataset_v3_clustered.csv")
        print(f"\n  📂 Loaded: Cleaned_ML_Dataset_v3_clustered.csv ({df.shape})")
    except FileNotFoundError:
        print("  ⚠️  Cleaned_ML_Dataset_v3_clustered.csv not found, run 01_data_cleaning.py first")
        exit(1)
    df = phase1_feature_engineering(df)
    df.to_csv("../data/processed/Cleaned_ML_Dataset_v3_clustered.csv", index=False)
    print(f"\n  💾 Saved: Cleaned_ML_Dataset_v3_clustered.csv ({df.shape})")

    results, X, y, models = phase2_train_models(df)
    best = phase3_visualize(results, X, y, models)

    print("\n" + "=" * 60)
    print(" ✅ PIPELINE COMPLETE!")
    print("=" * 60)
