# 📋 HANDOFF GUIDE — RTD Beverage Analytics Dashboard
### สำหรับผู้รับงานต่อ (Web Developer)
> **โปรเจกต์:** AIE324-325 Final Project  
> **สถานะปัจจุบัน:** Phase 1-3 สำเร็จแล้ว 100% — เหลือเพียง Phase 4 (Web Dashboard)  
> **วันที่ส่งงาน:** 5 พฤษภาคม 2026

---

## 🎯 ภาพรวมของโปรเจกต์ (Big Picture)

โปรเจกต์นี้เป็นการสร้าง **Interactive Web Dashboard** สำหรับนำเสนอผลลัพธ์จากการวิเคราะห์ข้อมูลพฤติกรรมผู้บริโภคเครื่องดื่ม RTD (Ready-to-Drink) ให้กับ Stakeholder และอาจารย์ผู้สอน

**เป้าหมายของ Dashboard คือ:**
- แสดง Insight เชิงธุรกิจที่ได้จาก ML Models อย่างครบถ้วน
- ดูดีและมีความเป็น Professional ระดับ Corporate Presentation
- ต้องนำเสนอหน้าจอได้จาก Browser โดยไม่ต้องมีพื้นฐาน Data Science

---

## ✅ งานที่เสร็จสมบูรณ์แล้ว (Phase 1–3)

### Phase 1: Data Collection & Cleaning (`scripts/01_data_cleaning.py`)
- รวบรวมข้อมูลแบบสอบถาม 167 ราย จากไฟล์ `data/raw/BU Data from Survey Cases_final(3).csv`
- ทำความสะอาดข้อมูล: แปลง Multi-select answers, One-hot encoding, จัดการ Missing values
- **Output:** `data/processed/Cleaned_ML_Dataset_v3_clustered.csv` (167 rows × ~300 columns)

### Phase 2: Visualization (`scripts/02_visualization.py`)
- สร้างกราฟ Marketing Insights 7 ชุด
- **Output:** `outputs/visualizations/` (01–07 `.png`)

### Phase 3: Machine Learning (`scripts/03_model_training.py` + `scripts/04_unsupervised.py`)

**Supervised Learning (ทำนาย "ความเต็มใจลอง RTD"):**
- ทดสอบ 5 โมเดล: Logistic Regression, Random Forest, XGBoost, LightGBM, Ensemble
- ใช้ SMOTE สำหรับ Imbalanced Data และ Stratified 5-Fold CV
- **ผู้ชนะ: XGBoost** (F1 = 0.9493, Recall = 0.9804, Accuracy = 0.904)
- **Output:** `outputs/model_results/` (กราฟเปรียบเทียบ + SHAP plots + `results.json`)

**Unsupervised Learning (จัดกลุ่มลูกค้า):**
- K-Means Clustering แบ่งกลุ่มลูกค้าออกเป็น 3 Cluster
  - Cluster 0: **"สายชาเปิดรับ"** (30%) — ดื่มชา, ความเต็มใจลอง 96%
  - Cluster 1: **"กลุ่มระมัดระวัง"** (14%) — เน้นกาแฟ, ลังเลในการลองของใหม่
  - Cluster 2: **"คอกาแฟพร้อมลอง"** (56%) — กลุ่มใหญ่, ดื่มทั้งชาและกาแฟ
- **Output:** `outputs/unsupervised_results/` (7 `.png` + `results.json`)

---

## 🚧 งานที่เหลือ (Phase 4 — หน้าที่ของคุณ)

### เป้าหมาย: สร้าง Web Dashboard ที่แสดงข้อมูลจาก Phase 1–3 ทั้งหมด
