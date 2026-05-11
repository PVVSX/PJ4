# 📋 สถานะโปรเจกต์: AIE 322-325 End-to-End ML System
## กรณีศึกษา: พฤติกรรมผู้บริโภคเครื่องดื่มพร้อมดื่ม (RTD) + การใช้สื่อ

---

# ส่วนที่ 1: สิ่งที่โจทย์ต้องการทั้งหมด (7 ส่วน)

## 1. Business Understanding — วิเคราะห์ปัญหาธุรกิจ
- เอกสาร Problem Statement
- แปลงปัญหาธุรกิจ → ปัญหา Machine Learning

## 2. Data Preparation — เตรียมข้อมูล
- Data Cleaning
- จัดการ Missing Values
- Encoding Categorical Variables
- Feature Scaling
- Feature Engineering

## 3. Unsupervised Learning (AIE324/325)
- Descriptive Statistics (สถิติเชิงพรรณนา)
- Correlation Analysis (วิเคราะห์ความสัมพันธ์)
- EDA (สำรวจข้อมูลด้วยกราฟ)
- Clustering / Dimensionality Reduction / Anomaly Detection (อย่างน้อย 2 วิธี)
- ตีความผลลัพธ์ของโมเดล
- Customer Persona จากผลการแบ่งกลุ่ม
- ข้อเสนอแนะเชิงกลยุทธ์ตาม Segment

## 4. Supervised Learning (AIE322/323)
- กำหนดโจทย์ (Classification หรือ Regression)
- แบ่งข้อมูล Train/Test
- ฝึกโมเดลหลายรูปแบบ
- ประเมินผล (Accuracy, Precision, Recall, F1-score)
- เปรียบเทียบประสิทธิภาพโมเดล
- เอกสาร Model Justification (ให้เหตุผลว่าทำไมเลือกโมเดลนี้)

## 5. System Development — พัฒนาระบบเว็บ
- Python Web (Dash / Flask / Plotly)
- ระบบฐานข้อมูล (SQL / Firebase)

## 6. Software Design — ออกแบบหน้าเว็บ
- หน้า Home
- หน้า Unsupervised Learning
- หน้า Supervised Learning
- หน้า Business Insight
- แผนภาพ System Architecture

## 7. Final Presentation — นำเสนอ
- ปัญหาทางธุรกิจ
- ML Pipeline / System Architecture
- ทฤษฎี + การพัฒนา Unsupervised
- ทฤษฎี + การพัฒนา Supervised
- ข้อเสนอแนะ + ผลลัพธ์จากระบบ
- สรุปภาพรวมระบบ

---

# ส่วนที่ 2: สิ่งที่ทำไปแล้ว ✅

## ✅ Data Preparation (ไฟล์: 01_data_cleaning.py)
สิ่งที่ทำ:
- โหลดข้อมูลดิบ 1,000 แถวจาก BU Data from Survey Cases_final(3).csv
- ลบแถวที่ไม่มี Timestamp
- ลบคนที่ไม่ตอบคำถามเรื่องเครื่องดื่ม → เหลือ 167 แถว
- Hybrid Imputation:
  - เพศ/รายได้: เติมด้วย Mode (ค่าที่ตอบเยอะสุด)
  - อายุ/การศึกษา: เติมเป็น "ไม่ระบุ" → encode เป็น 0
- Encoding:
  - Ordinal: เพศ, อายุ, รายได้, การศึกษา, ความถี่สื่อ, ระยะเวลาสื่อ
  - Likert (1-5): ปัจจัยกาแฟ/ชา 22 ข้อ
  - Influencer (1-5): อิทธิพลบล็อกเกอร์/ดารา 10 ข้อ
  - One-Hot: อาชีพ, Social Media, ช่องทางโฆษณา
  - Text Categorization: ข้อความเปิด (ชอบ/ไม่ชอบ Amazon, เหตุผลดื่มชา) → binary keywords
- สร้าง Target Variable: Target_Willing_RTD (0/1)
- ผลลัพธ์: Cleaned_ML_Dataset.csv (167 แถว × 147 คอลัมน์)

## ✅ Visualization เบื้องต้น (ไฟล์: 02_visualization.py)
สิ่งที่ทำ:
- กราฟ 01: สัดส่วนความต้องการลอง RTD (Market Readiness)
- กราฟ 02: โอกาสเจาะลูกค้าใหม่ (Brand Loyalty Conversion)
- กราฟ 03: เปรียบเทียบฐานรายได้ Target 0 vs 1
- กราฟ 04: ปัจจัยสำคัญ กาแฟ vs ชา
- กราฟ 05: Social Media ที่ใช้บ่อย
- กราฟ 06: Heavy Users (คนติดจอ vs ความสนใจ RTD)
- กราฟ 07: ผลกระทบสื่อช่วงเทศกาล (Songkran Effect)
- ผลลัพธ์: โฟลเดอร์ visualizations/ (7 ภาพ)

## ✅ Enhanced Feature Engineering (ไฟล์: 03_model_training.py Phase 1)
สิ่งที่ทำ:
- แก้ 2 คอลัมน์ Likert ที่ยังเป็น Thai text → ตัวเลข
- แตก Time Slots (8 คอลัมน์) → 40 binary features (ช่วงเวลาดูสื่อ Weekday/Weekend)
- แตก Multi-select (แบรนด์, แพลตฟอร์ม, ช่องทาง) → One-Hot binary
- แตก Single-select → One-Hot binary
- ผลลัพธ์: Cleaned_ML_Dataset_v2.csv (167 แถว × 290 คอลัมน์ / 287 ฟีเจอร์ + Target)

## ✅ Supervised Learning (ไฟล์: 03_model_training.py Phase 2-3)
สิ่งที่ทำ:
- แก้ Data Leakage: drop try_new_rtd_coffee, try_new_rtd_tea ออกจากฟีเจอร์
- ใช้ SMOTE แก้ Class Imbalance (153 vs 14 คน)
- Train 5 โมเดลด้วย Stratified 5-Fold CV:
  - Logistic Regression: F1=0.9344, AUC=0.7709
  - Random Forest:       F1=0.9351, AUC=0.8224
  - XGBoost:             F1=0.9493, AUC=0.7151 ← Best F1
  - LightGBM:            F1=0.9387, AUC=0.7020
  - Ensemble (Voting):   F1=0.9458, AUC=0.7799
- SHAP Feature Importance (Top 5):
  1. tea_imp_strong (รสชาติชาเข้มข้น)
  2. tea_type_ชาขวดพร้อมดื่ม
  3. coffee_top_ไม่ดื่มกาแฟ
  4. ad_seen_แอปพลิเคชั่นแชท
  5. tea_imp_aroma (กลิ่นหอมชา)
- ผลลัพธ์: โฟลเดอร์ model_results/
  - 01_model_comparison.png (กราฟเปรียบเทียบ F1 & AUC-ROC)
  - 02_metrics_table.png (ตาราง metrics)
  - 03_shap_importance.png (SHAP beeswarm)
  - 04_shap_bar.png (SHAP bar chart)
  - results.json

---

# ส่วนที่ 3: สิ่งที่ยังไม่ได้ทำ ❌

## ✅ 1. Business Understanding — เอกสาร Problem Statement
เสร็จแล้ว (ไฟล์: docs/01_problem_statement.md)
- วิเคราะห์ปัญหาธุรกิจ RTD
- แปลงเป็นปัญหา ML (Classification + Clustering)
- ระบุข้อมูลและผลลัพธ์ที่คาดหวัง

## ✅ 2. Unsupervised Learning — เสร็จแล้ว (ไฟล์: 04_unsupervised.py)
สิ่งที่ทำ:
- Descriptive Statistics: สถิติพื้นฐาน demographics, กราฟปัจจัยกาแฟ vs ชา
- Correlation Analysis: Heatmap + Top 10 ฟีเจอร์ที่สัมพันธ์กับ Target
- EDA: สัดส่วนสื่อ, Social Media, กาแฟ vs ชา, Target Distribution
- Clustering 2 วิธี: K-Means + Agglomerative (K=3, Silhouette=0.077)
- PCA Visualization: ลดมิติเหลือ 2 มิติ แสดงผล Cluster
- Customer Persona 3 กลุ่ม:
  - Cluster 0: "สายชาเปิดรับ" (50 คน) — ดื่มชา 100%, ลอง RTD 96%
  - Cluster 1: "กลุ่มระมัดระวัง" (24 คน) — ดื่มกาแฟอย่างเดียว, ลอง RTD 67%
  - Cluster 2: "คอกาแฟพร้อมลอง" (93 คน) — ดื่มทั้งสอง 100%, ลอง RTD 96%
- ข้อเสนอแนะเชิงกลยุทธ์ตาม Segment
- ผลลัพธ์: โฟลเดอร์ unsupervised_results/ (7 ภาพ + JSON + CSV)

## ✅ 3. Model Justification (ไฟล์: docs/03_model_justification.md)
เสร็จแล้ว:
- เหตุผลที่เลือก XGBoost (F1 สูงสุด, Recall 98%, รองรับ SHAP)
- เปรียบเทียบข้อดี/ข้อเสียทุกโมเดล
- อธิบายการจัดการ Class Imbalance + วิธีประเมินผล

## ✅ เพิ่มเติม: Data Preprocessing Report (ไฟล์: docs/02_data_preprocessing_report.md)
- รายงานขั้นตอน Data Cleaning ทั้งหมด
- วิธี Encoding, Imputation, Feature Engineering
- สร้าง Target Variable + ระบุ Data Leakage ที่แก้แล้ว

## ✅ 4. Web Dashboard (เสร็จสมบูรณ์ 100%)
- หน้า Home (Problem Statement & Architecture)
- หน้า Team (รายชื่อสมาชิก)
- หน้า Unsupervised Learning (ระบบตัวกรอง, กราฟ Clustering, สรุป Persona)
- หน้า Supervised Learning (ตารางโมเดล, กราฟ SHAP, เหตุผลการเลือก XGBoost)
- หน้า Business Insight (ข้อเสนอแนะเชิงกลยุทธ์)
- ใช้ Dash / Flask และจัดรูปแบบด้วย Dash Bootstrap Components (Light Theme)
- เชื่อมต่อ Database Integration (SQLite `survey_database.db`)

---

# ส่วนที่ 4: สรุปความพร้อม

| ส่วน                      | ความพร้อม | หมายเหตุ                    |
|---------------------------|-----------|----------------------------|
| Business Understanding    | 100%      | ✅ เสร็จ (docs/01_problem_statement.md) |
| Data Preparation          | 100%      | ✅ เสร็จ (docs/02_data_preprocessing_report.md) |
| Unsupervised Learning     | 100%      | ✅ เสร็จสมบูรณ์ (เชื่อม Dashboard แล้ว) |
| Supervised Learning       | 100%      | ✅ เสร็จสมบูรณ์ (เชื่อม Dashboard แล้ว) |
| Web Dashboard             | 100%      | ✅ เสร็จสมบูรณ์ (app.py และโฟลเดอร์ pages/) |
| Database Integration      | 100%      | ✅ เสร็จสมบูรณ์ (survey_database.db) |
| Final Presentation        | พร้อม     | สามารถพรีเซนต์จาก Web Dashboard ได้เลย |

---

# ส่วนที่ 5: โครงสร้างไฟล์โปรเจกต์

```
📁 โปรเจกต์/
├── 📁 data/
│   ├── 📁 raw/                         ← ข้อมูลดิบ
│   │   └── BU Data from Survey Cases_final(3).csv
│   └── 📁 processed/                   ← ข้อมูลที่ประมวลผลแล้ว
│       ├── Cleaned_ML_Dataset.csv       (v1: 167 × 147)
│       ├── Cleaned_ML_Dataset_v2.csv    (v2: 167 × 290)
│       └── Cleaned_ML_Dataset_v3_clustered.csv (v3: + cluster label)
├── 📁 scripts/                          ← Python scripts
│   ├── 01_data_cleaning.py             (Data Cleaning Pipeline)
│   ├── 02_visualization.py             (EDA Visualization)
│   ├── 03_model_training.py            (Supervised Learning)
│   └── 04_unsupervised.py              (Unsupervised Learning)
├── 📁 docs/                             ← เอกสาร
│   ├── 01_problem_statement.md          (Business Understanding)
│   ├── 02_data_preprocessing_report.md  (Data Prep Report)
│   ├── 03_model_justification.md        (Model Justification)
│   ├── AIE323.pdf                       (เอกสารนำเสนอ)
│   └── Project_AIE_324-325.pdf          (โจทย์โปรเจกต์)
├── 📁 outputs/                          ← ผลลัพธ์ทั้งหมด
│   ├── 📁 model_results/                (กราฟ Supervised + SHAP)
│   ├── 📁 unsupervised_results/         (กราฟ Clustering + Persona)
│   └── 📁 visualizations/              (กราฟ EDA)
└── PROJECT_STATUS.md                    ← ไฟล์นี้
```

