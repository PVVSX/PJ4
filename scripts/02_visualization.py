import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Use script directory as base path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

plt.rcParams['font.family'] = 'Ayuthaya'
output_dir = os.path.join(PROJECT_DIR, "outputs", "visualizations")
if not os.path.exists(output_dir): os.makedirs(output_dir)

# Reverse mapping for labels
INCOME_LABELS = {1: "<10k", 2: "10-20k", 3: "20-30k", 4: "30-40k", 5: "40-50k", 6: "50-60k", 7: "60-70k", 8: ">70k"}

df = pd.read_csv(os.path.join(PROJECT_DIR, "data", "processed", "Cleaned_ML_Dataset_v3_clustered.csv"))
sns.set_theme(style="whitegrid", font="Ayuthaya")

# =====================================================================
# 01. Market Readiness (ตลาดพร้อมแค่ไหน?)
# =====================================================================
plt.figure(figsize=(10, 6))
target_counts = df['Target_Willing_RTD'].map({1: 'เต็มใจลอง', 0: 'ไม่สนใจ'}).value_counts()
ax = sns.barplot(x=target_counts.index, y=target_counts.values, palette=['#3b6582', '#41a06f'], hue=target_counts.index, legend=False)
plt.title('สัดส่วนความต้องการลองสินค้า Amazon RTD', fontsize=16, pad=20)
plt.ylabel('จำนวนคน (คน)')
plt.savefig(f"{output_dir}/01_market_readiness.png", dpi=300, bbox_inches='tight')
plt.close()

# =====================================================================
# 02. New Customer Acquisition (เจาะลูกค้ากลุ่มใหม่)
# =====================================================================
fig, ax = plt.subplots(figsize=(8, 6))
loyalty_map = {0: 'ไม่เคยดื่มหน้าร้าน', 1: 'เคยดื่มแต่ไม่ชอบ', 2: 'ชอบดื่มที่หน้าร้าน'}
loyalty_rate = df.groupby('likes_cafe_amazon')['Target_Willing_RTD'].mean() * 100
loyalty_rate.index = loyalty_rate.index.map(loyalty_map)
loyalty_rate = loyalty_rate.loc[['ไม่เคยดื่มหน้าร้าน', 'เคยดื่มแต่ไม่ชอบ', 'ชอบดื่มที่หน้าร้าน']]
sns.barplot(x=loyalty_rate.index, y=loyalty_rate.values, palette='Oranges_r', hue=loyalty_rate.index, legend=False)
plt.title('โอกาสเจาะลูกค้ากลุ่มใหม่ (Brand Loyalty Conversion)', fontsize=16, fontweight='bold', pad=20)
plt.ylabel('ความสนใจลอง RTD (%)')
plt.xlabel('สถานะลูกค้าปัจจุบันของ Cafe Amazon')
for i, v in enumerate(loyalty_rate.values):
    plt.text(i, v + 1, f'{v:.1f}%', ha='center', fontweight='bold')
plt.ylim(0, 110)
plt.savefig(f"{output_dir}/02_new_customer_acquisition.png", dpi=300, bbox_inches='tight')
plt.close()

# =====================================================================
# 03. Target Persona (เทียบฐานรายได้)
# =====================================================================
income_dist = pd.crosstab(df['income'], df['Target_Willing_RTD'], normalize='columns') * 100
income_dist.index = income_dist.index.map(INCOME_LABELS)
income_dist.columns = ['ไม่สนใจ (Target=0)', 'เต็มใจลอง (Target=1)']
income_dist = income_dist.reset_index()
income_melt = income_dist.melt(id_vars='income', var_name='กลุ่ม', value_name='สัดส่วน (%)')

plt.figure(figsize=(10, 6))
ax = sns.barplot(x='income', y='สัดส่วน (%)', hue='กลุ่ม', data=income_melt, palette=['#e74c3c', '#2ecc71'])
plt.title('เปรียบเทียบฐานรายได้: กลุ่ม "ไม่สนใจ" vs "เต็มใจลอง"', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('รายได้เฉลี่ย (บาท)')
plt.ylabel('สัดส่วนของคนในกลุ่ม (%)')
plt.legend(title='ความสนใจ RTD')
for container in ax.containers:
    ax.bar_label(container, fmt='%.1f%%', padding=3, fontsize=9)
plt.savefig(f"{output_dir}/03_target_persona.png", dpi=300, bbox_inches='tight')
plt.close()

# =====================================================================
# 04. Product Strategy (ปัจจัยสำคัญ กาแฟ vs ชา)
# =====================================================================
coffee_cols = {
    'coffee_imp_aroma': 'กลิ่นหอมกาแฟ',
    'coffee_imp_taste_fresh': 'รสชาติเหมือนกาแฟสด',
    'coffee_imp_smooth': 'รสชาตินุ่มละมุน',
    'coffee_imp_convenience': 'พกพาสะดวก (กาแฟ)',
    'coffee_imp_packaging': 'บรรจุภัณฑ์สวยงาม',
    'coffee_imp_strong': 'รสชาติเข้มข้น (กาแฟ)',
    'coffee_imp_premium_image': 'ภาพลักษณ์ดูดี (กาแฟ)'
}
tea_cols = {
    'tea_imp_aroma': 'กลิ่นหอมของชา',
    'tea_imp_convenience': 'พกพาสะดวก (ชา)',
    'tea_imp_strong': 'รสชาติชาเข้มข้น',
    'tea_imp_no_sugar': 'ไม่เติมน้ำตาล (ชา)',
    'tea_imp_premium_image': 'ภาพลักษณ์ดูดี (ชา)',
    'tea_imp_brand_trust': 'แบรนด์น่าเชื่อถือ (ชา)',
    'tea_imp_packaging': 'บรรจุภัณฑ์สวยงาม (ชา)'
}
coffee_pct = (df[list(coffee_cols.keys())] >= 4).mean() * 100
coffee_pct.index = coffee_pct.index.map(coffee_cols)
coffee_pct = coffee_pct.sort_values(ascending=False)
tea_pct = (df[list(tea_cols.keys())] >= 4).mean() * 100
tea_pct.index = tea_pct.index.map(tea_cols)
tea_pct = tea_pct.sort_values(ascending=False)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
sns.barplot(x=coffee_pct.values, y=coffee_pct.index, palette='Reds_r', ax=ax1, hue=coffee_pct.index, legend=False)
ax1.set_title('ปัจจัยที่คนกาแฟให้ความสำคัญ (%)', pad=15)
for i, v in enumerate(coffee_pct.values):
    ax1.text(v + 0.5, i, f'{v:.1f}%', va='center')

sns.barplot(x=tea_pct.values, y=tea_pct.index, palette='Greens_r', ax=ax2, hue=tea_pct.index, legend=False)
ax2.set_title('ปัจจัยที่คนชาให้ความสำคัญ (%)', pad=15)
for i, v in enumerate(tea_pct.values):
    ax2.text(v + 0.5, i, f'{v:.1f}%', va='center')

plt.tight_layout()
plt.savefig(f"{output_dir}/04_product_strategy.png", dpi=300, bbox_inches='tight')
plt.close()

# =====================================================================
# 05. Marketing Channels (แพลตฟอร์มโซเชียล)
# =====================================================================
soc_cols = [c for c in df.columns if c.startswith('soc_')]
soc_counts = df[soc_cols].sum().sort_values(ascending=False)
soc_counts.index = [c.replace('soc_', '') for c in soc_counts.index]
plt.figure(figsize=(10, 6))
sns.barplot(x=soc_counts.values, y=soc_counts.index, palette='cool', hue=soc_counts.index, legend=False)
plt.title('ช่องทาง Social Media ที่ใช้งานบ่อยที่สุด', fontsize=16, pad=20)
plt.savefig(f"{output_dir}/05_marketing_channels.png", dpi=300, bbox_inches='tight')
plt.close()

# =====================================================================
# 06. Digital Target (Heavy Users Rule)
# =====================================================================
FREQ_LABELS = {0: "ไม่เล่นเลย", 1: "1-2 วัน/สัปดาห์", 2: "3-4 วัน/สัปดาห์", 3: "5-6 วัน/สัปดาห์", 4: "เล่นทุกวัน"}
freq_rate = df.groupby('freq_online')['Target_Willing_RTD'].mean() * 100
freq_rate.index = freq_rate.index.map(FREQ_LABELS)
fig, ax = plt.subplots(figsize=(8, 6))
sns.barplot(x=freq_rate.index, y=freq_rate.values, palette='magma_r', hue=freq_rate.index, legend=False)
plt.title('Heavy Users: คนติดจอคือคนที่พร้อมจ่าย', fontsize=16, fontweight='bold', pad=20)
plt.ylabel('ความสนใจลอง RTD (%)')
plt.xlabel('ความถี่ในการใช้งานอินเทอร์เน็ต')
for i, v in enumerate(freq_rate.values):
    plt.text(i, v + 1, f'{v:.1f}%', ha='center', fontweight='bold')
plt.ylim(0, 110)
plt.savefig(f"{output_dir}/06_digital_target.png", dpi=300, bbox_inches='tight')
plt.close()

# =====================================================================
# 07. Timing Strategy (อิทธิพลสื่อช่วงเทศกาล)
# =====================================================================
media_cols = {
    'duration_online': 'ระยะเวลาออนไลน์',
    'freq_online': 'ความถี่ออนไลน์',
    'celebrity_influence': 'อิทธิพลของดารา',
    'festival_video': 'ดูวิดีโอ (เทศกาล)',
    'festival_tv': 'ดูทีวี (เทศกาล)',
    'festival_social_media': 'ใช้โซเชียล (เทศกาล)'
}
corr = df[list(media_cols.keys())].corrwith(df['Target_Willing_RTD']).sort_values(ascending=False)
corr.index = corr.index.map(media_cols)

plt.figure(figsize=(10, 6))
sns.barplot(x=corr.values, y=corr.index, palette='Purples_r', hue=corr.index, legend=False)
plt.title('ผลกระทบของสื่อและพฤติกรรมช่วงเทศกาล (Songkran Effect)', fontsize=16, pad=20)
plt.xlabel('ค่าความสัมพันธ์ (ยิ่งมากยิ่งมีผล)')
plt.ylabel('สื่อและพฤติกรรม')
plt.savefig(f"{output_dir}/07_timing_strategy.png", dpi=300, bbox_inches='tight')
plt.close()

print("Success! รันและบันทึกกราฟ 01-07 ในชื่อใหม่และเรียงลำดับใหม่เรียบร้อยแล้วครับ")