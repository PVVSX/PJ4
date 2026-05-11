# 📄 Data Preprocessing Report

## 1. ข้อมูลดิบ (Raw Data)
- **ไฟล์:** BU Data from Survey Cases_final(3).csv
- **จำนวนแถว:** 1,000 แถว
- **จำนวนคอลัมน์:** 101 คอลัมน์
- **ประเภทคำถาม:** เลือกตอบ, Likert Scale (1-5), เลือกได้หลายข้อ, ข้อความเปิด

---

## 2. ขั้นตอน Data Cleaning

### 2.1 กรองข้อมูล
- ลบแถวที่ไม่มี Timestamp (ไม่ได้ตอบจริง)
- ลบคนที่ไม่ตอบคำถามเรื่องเครื่องดื่ม → **เหลือ 167 แถว**

### 2.2 จัดการ Missing Values (Hybrid Imputation)
| ตัวแปร | วิธีจัดการ | เหตุผล |
|--------|----------|--------|
| เพศ, รายได้ | เติมด้วย Mode (ค่าที่ตอบเยอะสุด) | ตัวแปร Categorical ไม่ควรใช้ค่าเฉลี่ย |
| อายุ, การศึกษา | เติมเป็น "ไม่ระบุ" → encode เป็น 0 | เป็นข้อมูลที่ผู้ตอบเลือกไม่ตอบ |
| คำถาม Likert | เติมด้วย Median ของคอลัมน์ | ค่ากลางเหมาะกับ Ordinal data |

### 2.3 Encoding Categorical Variables
| ประเภท | วิธี Encoding | ตัวอย่าง |
|--------|-------------|---------|
| เพศ | Ordinal (0/1) | หญิง=0, ชาย=1 |
| อายุ, รายได้, การศึกษา | Ordinal (1-8) | ตามลำดับน้อย→มาก |
| อาชีพ | One-Hot Encoding | occ_นักศึกษา=1, occ_ฟรีแลนซ์=0 |
| Likert Scale (1-5) | ใช้ตัวเลขตรงๆ | 1=ไม่สำคัญ, 5=สำคัญมาก |
| Multi-select (เลือกหลายข้อ) | One-Hot Binary | soc_Facebook=1, soc_LINE=1 |
| ข้อความเปิด (ชอบ/ไม่ชอบ) | Keyword Binary | amazon_like_taste=1 |

### 2.4 Feature Engineering
| งาน | รายละเอียด | จำนวนฟีเจอร์ใหม่ |
|-----|----------|----------------|
| Time Slots | แตกช่วงเวลาดูสื่อ (Weekday/Weekend × 4 สื่อ × 5 ช่วง) | +40 |
| Multi-select brands | แตกแบรนด์กาแฟ/ชา/แพลตฟอร์ม | +80 |
| Single-select top choice | ช่องทางซื้อ, แบรนด์ที่ชอบสุด | +40 |
| แก้ Likert text | แปลงภาษาไทย → ตัวเลข 1-5 | แก้ 2 คอลัมน์ |

### 2.5 Feature Scaling
- ใช้ **StandardScaler** (Z-score normalization) ใน Pipeline ของโมเดล
- ทำให้ทุกฟีเจอร์มี mean=0, std=1

---

## 3. สร้าง Target Variable
```
Target_Willing_RTD = 1  ถ้าตอบว่า "เต็มใจลอง" RTD กาแฟ หรือ ชา
Target_Willing_RTD = 0  ถ้าตอบว่า "ไม่สนใจ" ทั้งสองอย่าง
```
- Class 1 (เต็มใจลอง): **153 คน (91.6%)**
- Class 0 (ไม่ลอง): **14 คน (8.4%)**
- **ปัญหา:** Class Imbalance รุนแรง → แก้ด้วย SMOTE

---

## 4. ผลลัพธ์สุดท้าย
| รายการ | ค่า |
|--------|-----|
| จำนวนแถว | 167 |
| จำนวนฟีเจอร์ (ใช้ใน Model) | 287 |
| ฟีเจอร์ที่ drop (Data Leakage) | try_new_rtd_coffee, try_new_rtd_tea |
| ไฟล์ผลลัพธ์ | Cleaned_ML_Dataset_v2.csv |
