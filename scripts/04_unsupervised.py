"""
04_unsupervised.py — Unsupervised Learning Pipeline
AIE324/325: Descriptive Stats, Correlation, EDA, Clustering, Customer Persona
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
import warnings, os, json

warnings.filterwarnings("ignore")
plt.rcParams['font.family'] = 'Ayuthaya'
OUT = "../outputs/unsupervised_results"
os.makedirs(OUT, exist_ok=True)

# ─── Load Data ───
df = pd.read_csv("../data/processed/Cleaned_ML_Dataset_v3_clustered.csv")
TARGET = "Target_Willing_RTD"
LEAKY = ["try_new_rtd_coffee", "try_new_rtd_tea"]
feature_cols = [c for c in df.columns if c != TARGET and c not in LEAKY]
X = df[feature_cols].copy()
y = df[TARGET]

print("=" * 60)
print(" UNSUPERVISED LEARNING PIPELINE")
print("=" * 60)
print(f"  Samples: {X.shape[0]}, Features: {X.shape[1]}")

# ═══════════════════════════════════════════════════════════
# 1. DESCRIPTIVE STATISTICS
# ═══════════════════════════════════════════════════════════
print("\n─── 1. Descriptive Statistics ───")

demo_cols = ['gender', 'age', 'income', 'education']
media_cols = ['freq_tv', 'freq_radio', 'freq_ooh', 'freq_online',
              'duration_tv', 'duration_radio', 'duration_ooh', 'duration_online']
coffee_imp = [c for c in X.columns if c.startswith('coffee_imp')]
tea_imp = [c for c in X.columns if c.startswith('tea_imp')]

desc = X[demo_cols + media_cols].describe().T
desc.to_csv(f"{OUT}/descriptive_stats.csv")
print(f"  ✓ Saved descriptive_stats.csv")

# Descriptive stats visualization
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Descriptive Statistics — Demographics", fontsize=16, fontweight='bold')

# Gender
gender_map = {0: 'หญิง', 1: 'ชาย'}
ax = axes[0, 0]
counts = df['gender'].map(gender_map).value_counts()
bars = ax.bar(counts.index, counts.values, color=['#FF6B9D', '#4ECDC4'])
ax.set_title('เพศ'); ax.set_ylabel('จำนวน')
for b in bars: ax.text(b.get_x()+b.get_width()/2, b.get_height()+1, int(b.get_height()), ha='center')

# Age
age_map = {1:'<18', 2:'18-22', 3:'23-29', 4:'30-39', 5:'40-49', 6:'50+'}
ax = axes[0, 1]
age_counts = df['age'].map(age_map).value_counts().reindex(['<18','18-22','23-29','30-39','40-49','50+'])
bars = ax.bar(age_counts.index, age_counts.values, color='#45B7D1')
ax.set_title('อายุ'); ax.set_ylabel('จำนวน')
for b in bars: ax.text(b.get_x()+b.get_width()/2, b.get_height()+1, int(b.get_height()), ha='center')

# Income
inc_map = {1:'<10K', 2:'10-15K', 3:'15-20K', 4:'20-30K', 5:'30-40K', 6:'40-50K', 7:'50-80K', 8:'>80K'}
ax = axes[1, 0]
inc_counts = df['income'].map(inc_map).value_counts().reindex(list(inc_map.values()))
bars = ax.bar(inc_counts.index, inc_counts.values, color='#96CEB4')
ax.set_title('รายได้'); ax.set_ylabel('จำนวน'); ax.tick_params(axis='x', rotation=45)
for b in bars: ax.text(b.get_x()+b.get_width()/2, b.get_height()+1, int(b.get_height()), ha='center')

# Education
edu_map = {1:'ม.ปลาย/ต่ำกว่า', 2:'ปริญญาตรี', 3:'สูงกว่า ป.ตรี'}
ax = axes[1, 1]
edu_counts = df['education'].map(edu_map).value_counts()
bars = ax.bar(edu_counts.index, edu_counts.values, color='#FFEAA7')
ax.set_title('การศึกษา'); ax.set_ylabel('จำนวน')
for b in bars: ax.text(b.get_x()+b.get_width()/2, b.get_height()+1, int(b.get_height()), ha='center')

plt.tight_layout()
plt.savefig(f"{OUT}/01_descriptive_demographics.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Saved 01_descriptive_demographics.png")

# Coffee/Tea importance comparison
fig, ax = plt.subplots(figsize=(12, 6))
coffee_means = X[coffee_imp].mean().sort_values(ascending=True)
tea_means = X[tea_imp].mean().sort_values(ascending=True)

labels_c = [c.replace('coffee_imp_', '') for c in coffee_means.index]
labels_t = [c.replace('tea_imp_', '') for c in tea_means.index]

y_pos = np.arange(max(len(labels_c), len(labels_t)))
ax.barh(y_pos[:len(labels_c)] - 0.2, coffee_means.values, 0.35, label='กาแฟ', color='#8B4513')
ax.barh(y_pos[:len(labels_t)] + 0.2, tea_means.values, 0.35, label='ชา', color='#2E8B57')
ax.set_yticks(y_pos[:max(len(labels_c), len(labels_t))])
ax.set_yticklabels(labels_c if len(labels_c) >= len(labels_t) else labels_t)
ax.set_xlabel('ค่าเฉลี่ยความสำคัญ (1-5)')
ax.set_title('เปรียบเทียบปัจจัยสำคัญ: กาแฟ vs ชา', fontsize=14, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT}/02_importance_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Saved 02_importance_comparison.png")

# ═══════════════════════════════════════════════════════════
# 2. CORRELATION ANALYSIS
# ═══════════════════════════════════════════════════════════
print("\n─── 2. Correlation Analysis ───")

# Find top 10 features most correlated with Target
target_corr_all = df[feature_cols + [TARGET]].corr()[TARGET].drop(TARGET).abs().sort_values(ascending=False)
top_10_features = target_corr_all.head(10).index.tolist()
corr_cols = top_10_features + [TARGET]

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
plt.savefig(f"{OUT}/03_correlation_heatmap.png", dpi=200, bbox_inches='tight')
plt.close()
print(f"  ✓ Saved 03_correlation_heatmap.png")

# Top correlations with target
target_corr = df[feature_cols + [TARGET]].corr()[TARGET].drop(TARGET).abs().sort_values(ascending=False)
print(f"  Top 10 correlations with Target:")
for feat, val in target_corr.head(10).items():
    print(f"    {val:.4f}  {feat}")

# ═══════════════════════════════════════════════════════════
# 3. EDA — EXPLORATORY DATA ANALYSIS
# ═══════════════════════════════════════════════════════════
print("\n─── 3. EDA ───")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Exploratory Data Analysis", fontsize=16, fontweight='bold')

# Media frequency by target
ax = axes[0, 0]
freq_labels = ['TV', 'วิทยุ', 'สื่อนอกบ้าน', 'ออนไลน์']
for i, (col, label) in enumerate(zip(['freq_tv','freq_radio','freq_ooh','freq_online'], freq_labels)):
    willing = df[df[TARGET]==1][col].mean()
    not_willing = df[df[TARGET]==0][col].mean()
    ax.bar(i-0.15, willing, 0.3, color='#4ECDC4', label='เต็มใจลอง' if i==0 else '')
    ax.bar(i+0.15, not_willing, 0.3, color='#FF6B6B', label='ไม่ลอง' if i==0 else '')
ax.set_xticks(range(4)); ax.set_xticklabels(freq_labels)
ax.set_title('ความถี่ใช้สื่อ ตาม Target'); ax.legend(); ax.set_ylabel('ค่าเฉลี่ย')

# Social media usage
ax = axes[0, 1]
soc_cols = [c for c in X.columns if c.startswith('soc_')]
soc_means = X[soc_cols].mean().sort_values(ascending=True)
soc_labels = [c.replace('soc_', '') for c in soc_means.index]
ax.barh(soc_labels, soc_means.values, color='#45B7D1')
ax.set_title('สัดส่วนการใช้ Social Media'); ax.set_xlabel('สัดส่วน')

# Coffee vs Tea drinkers
ax = axes[1, 0]
both = ((df['drinks_coffee']==1) & (df['drinks_tea']==1)).sum()
coffee_only = ((df['drinks_coffee']==1) & (df['drinks_tea']==0)).sum()
tea_only = ((df['drinks_coffee']==0) & (df['drinks_tea']==1)).sum()
neither = ((df['drinks_coffee']==0) & (df['drinks_tea']==0)).sum()
sizes = [both, coffee_only, tea_only, neither]
labels = [f'ทั้งสองอย่าง\n({both})', f'กาแฟเท่านั้น\n({coffee_only})',
          f'ชาเท่านั้น\n({tea_only})', f'ไม่ดื่มเลย\n({neither})']
colors = ['#8B4513', '#D2691E', '#2E8B57', '#BDC3C7']
ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
ax.set_title('สัดส่วนคนดื่มกาแฟ vs ชา')

# Target distribution
ax = axes[1, 1]
target_counts = df[TARGET].value_counts()
bars = ax.bar(['เต็มใจลอง RTD (1)', 'ไม่ลอง (0)'],
              [target_counts.get(1,0), target_counts.get(0,0)],
              color=['#4ECDC4', '#FF6B6B'])
ax.set_title(f'Target Distribution (Imbalance)')
ax.set_ylabel('จำนวน')
for b in bars: ax.text(b.get_x()+b.get_width()/2, b.get_height()+1, int(b.get_height()), ha='center')

plt.tight_layout()
plt.savefig(f"{OUT}/04_eda.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Saved 04_eda.png")

# ═══════════════════════════════════════════════════════════
# 4. CLUSTERING (K-Means + Agglomerative)
# ═══════════════════════════════════════════════════════════
print("\n─── 4. Clustering ───")

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA for visualization
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
print(f"  PCA explained variance: {pca.explained_variance_ratio_.sum():.2%}")

# 4a. Find optimal K (Elbow + Silhouette)
K_range = range(2, 8)
inertias, sil_scores = [], []
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, km.labels_))
    print(f"  K={k}: Silhouette={sil_scores[-1]:.4f}, Inertia={inertias[-1]:.0f}")

best_k = list(K_range)[np.argmax(sil_scores)]
print(f"\n  ✅ Best K by Silhouette: {best_k}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(K_range, inertias, 'bo-'); axes[0].set_title('Elbow Method')
axes[0].set_xlabel('K'); axes[0].set_ylabel('Inertia')
axes[1].plot(K_range, sil_scores, 'ro-'); axes[1].set_title('Silhouette Score')
axes[1].set_xlabel('K'); axes[1].set_ylabel('Score')
axes[1].axvline(best_k, color='green', linestyle='--', label=f'Best K={best_k}')
axes[1].legend()
plt.suptitle('การเลือกจำนวน Cluster ที่เหมาะสม', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUT}/05_elbow_silhouette.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Saved 05_elbow_silhouette.png")

# 4b. K-Means with best K
km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
km_labels = km_final.fit_predict(X_scaled)

# 4c. Agglomerative Clustering
agg = AgglomerativeClustering(n_clusters=best_k)
agg_labels = agg.fit_predict(X_scaled)

# Visualize both
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
colors_map = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD']

for i in range(best_k):
    mask = km_labels == i
    axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1], c=colors_map[i],
                    label=f'Cluster {i} (n={mask.sum()})', alpha=0.7, s=50)
axes[0].set_title(f'K-Means Clustering (K={best_k})\nSilhouette={silhouette_score(X_scaled, km_labels):.4f}')
axes[0].set_xlabel('PC1'); axes[0].set_ylabel('PC2'); axes[0].legend()

for i in range(best_k):
    mask = agg_labels == i
    axes[1].scatter(X_pca[mask, 0], X_pca[mask, 1], c=colors_map[i],
                    label=f'Cluster {i} (n={mask.sum()})', alpha=0.7, s=50)
axes[1].set_title(f'Agglomerative Clustering (K={best_k})\nSilhouette={silhouette_score(X_scaled, agg_labels):.4f}')
axes[1].set_xlabel('PC1'); axes[1].set_ylabel('PC2'); axes[1].legend()

plt.suptitle('เปรียบเทียบ 2 วิธี Clustering (PCA Projection)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUT}/06_clustering_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Saved 06_clustering_comparison.png")

# ═══════════════════════════════════════════════════════════
# 5. CUSTOMER PERSONA
# ═══════════════════════════════════════════════════════════
print("\n─── 5. Customer Persona ───")

df['cluster'] = km_labels

# Analyze each cluster
persona_data = {}
gender_map = {0: 'หญิง', 1: 'ชาย'}
age_map = {1:'<18', 2:'18-22', 3:'23-29', 4:'30-39', 5:'40-49', 6:'50+'}
inc_map = {1:'<10K', 2:'10-15K', 3:'15-20K', 4:'20-30K', 5:'30-40K', 6:'40-50K', 7:'50-80K', 8:'>80K'}

for c in range(best_k):
    cl = df[df['cluster'] == c]
    top_gender = gender_map.get(cl['gender'].mode().iloc[0], '?')
    top_age = age_map.get(cl['age'].mode().iloc[0], '?')
    top_income = inc_map.get(cl['income'].mode().iloc[0], '?')
    coffee_pct = cl['drinks_coffee'].mean() * 100
    tea_pct = cl['drinks_tea'].mean() * 100
    willing_pct = cl[TARGET].mean() * 100

    soc_cols_p = [col for col in cl.columns if col.startswith('soc_')]
    top_soc = cl[soc_cols_p].mean().idxmax().replace('soc_', '') if soc_cols_p else 'N/A'

    persona_data[c] = {
        'size': len(cl), 'gender': top_gender, 'age': top_age,
        'income': top_income, 'coffee%': f"{coffee_pct:.0f}%",
        'tea%': f"{tea_pct:.0f}%", 'willing_rtd%': f"{willing_pct:.0f}%",
        'top_social': top_soc
    }
    print(f"\n  Cluster {c} (n={len(cl)}):")
    print(f"    เพศหลัก: {top_gender}, อายุ: {top_age}, รายได้: {top_income}")
    print(f"    ดื่มกาแฟ: {coffee_pct:.0f}%, ดื่มชา: {tea_pct:.0f}%")
    print(f"    เต็มใจลอง RTD: {willing_pct:.0f}%, Social หลัก: {top_soc}")

# Persona names based on characteristics
persona_names = {}
for c, p in persona_data.items():
    coffee_v = float(p['coffee%'].replace('%',''))
    tea_v = float(p['tea%'].replace('%',''))
    willing_v = float(p['willing_rtd%'].replace('%',''))
    if willing_v >= 95 and coffee_v > 70:
        persona_names[c] = "คอกาแฟพร้อมลอง"
    elif willing_v >= 95 and tea_v > 85:
        persona_names[c] = "สายชาเปิดรับ"
    elif willing_v < 80:
        persona_names[c] = "กลุ่มระมัดระวัง"
    elif coffee_v > tea_v:
        persona_names[c] = "สายกาแฟทั่วไป"
    elif tea_v > coffee_v:
        persona_names[c] = "สายชาสุขภาพ"
    else:
        persona_names[c] = f"กลุ่มผสม {c}"

# Persona visualization
fig, axes = plt.subplots(1, best_k, figsize=(6*best_k, 8))
if best_k == 1: axes = [axes]

for c in range(best_k):
    ax = axes[c]
    p = persona_data[c]
    name = persona_names[c]
    ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    ax.axis('off')

    # Card background
    rect = plt.Rectangle((0.5, 0.5), 9, 9, fill=True,
                          facecolor=colors_map[c], alpha=0.15, edgecolor=colors_map[c], lw=3)
    ax.add_patch(rect)

    ax.text(5, 9, f'Cluster {c}', ha='center', fontsize=18, fontweight='bold', color=colors_map[c])
    ax.text(5, 8.2, f'"{name}"', ha='center', fontsize=14, style='italic')
    ax.text(5, 7.3, f'จำนวน: {p["size"]} คน', ha='center', fontsize=12)

    info = [f'👤 เพศ: {p["gender"]}', f'🎂 อายุ: {p["age"]}',
            f'💰 รายได้: {p["income"]}', f'☕ กาแฟ: {p["coffee%"]}',
            f'🍵 ชา: {p["tea%"]}', f'🎯 ลอง RTD: {p["willing_rtd%"]}',
            f'📱 Social: {p["top_social"]}']
    for i, txt in enumerate(info):
        ax.text(1.5, 6 - i*0.8, txt, fontsize=11, va='center')

plt.suptitle('Customer Persona จากผลการ Clustering', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUT}/07_customer_persona.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"\n  ✓ Saved 07_customer_persona.png")

# ═══════════════════════════════════════════════════════════
# 6. BUSINESS STRATEGY PER SEGMENT
# ═══════════════════════════════════════════════════════════
print("\n─── 6. Strategy Recommendations ───")

strategies = {}
for c, name in persona_names.items():
    p = persona_data[c]
    willing_v = float(p['willing_rtd%'].replace('%',''))
    coffee_v = float(p['coffee%'].replace('%',''))
    tea_v = float(p['tea%'].replace('%',''))

    if willing_v >= 95:
        strat = "กลุ่มเป้าหมายหลัก — ออกผลิตภัณฑ์ตรงกลุ่ม ทำโปรโมชันผ่าน " + p['top_social']
    elif willing_v >= 80:
        strat = "กลุ่มมีศักยภาพ — ใช้ Influencer Marketing + ทดลองชิมฟรี"
    else:
        strat = "กลุ่มต้องสร้าง Awareness — เน้นโฆษณาสร้างภาพลักษณ์แบรนด์"

    strategies[c] = {'persona': name, 'strategy': strat}
    print(f"  Cluster {c} ({name}): {strat}")

# Save all results
results = {
    'best_k': best_k,
    'silhouette_kmeans': float(silhouette_score(X_scaled, km_labels)),
    'silhouette_agg': float(silhouette_score(X_scaled, agg_labels)),
    'pca_variance': float(pca.explained_variance_ratio_.sum()),
    'personas': {str(k): {**v, 'name': persona_names[k], 'strategy': strategies[k]['strategy']}
                 for k, v in persona_data.items()}
}
with open(f"{OUT}/results.json", 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

# Save cluster assignments
df.to_csv("../data/processed/Cleaned_ML_Dataset_v3_clustered.csv", index=False)

print(f"\n  ✓ Saved results.json")
print(f"  ✓ Saved Cleaned_ML_Dataset_v3_clustered.csv")

print("\n" + "=" * 60)
print(" ✅ UNSUPERVISED PIPELINE COMPLETE!")
print("=" * 60)
