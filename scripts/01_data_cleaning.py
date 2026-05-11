import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings("ignore")

# =================================================================
# 1. CONFIGURATION & MAPPINGS
# =================================================================

INPUT_FILE = "BU Data from Survey Cases_final(3).csv"
OUTPUT_FILE = "Cleaned_ML_Dataset.csv"
SKIP_ROWS = 1

# --- Categorical & Ordinal Maps ---
GENDER_MAP = {"ชาย": 1, "หญิง": 0, "ไม่ระบุ": np.nan}

AGE_MAP = {
    "ไม่ระบุ": 0, "ต่ำกว่า 18ปี": 1, "18-22ปี": 2, 
    "23-29ปี": 3, "30-39ปี": 4, "40-49ปี": 5, "50ปี ขึ้นไป": 6
}

INCOME_MAP = {
    "ไม่ระบุ": 0, "ต่ำกว่า 10,000 บาท": 1, "10,001 - 14,999 บาท": 2, 
    "15,000 - 19,999 บาท": 3, "20,000 - 29,999 บาท": 4, "30,000 - 39,999 บาท": 5, 
    "40,000 - 49,999 บาท": 6, "50,000 - 59,999 บาท": 7, "60,000 บาท ขึ้นไป": 8,
}

EDUCATION_MAP = {
    "ไม่ระบุ": 0, "มัธยมศึกษาตอนปลาย / ปวช.": 1, "ปวส. / อนุปริญญาหรือเทียบเท่า": 1,
    "ต่ำกว่าปริญญาตรี": 1, "ปริญญาตรี": 2, "ปริญญาโท": 3, "ปริญญาเอก": 4
}

# --- Behavioral Maps ---
DRINKS_MAP = {"ดื่ม": 1, "ไม่ดื่ม": 0}
CELEBRITY_MAP = {"ไม่มีผล": 0, "มีผล": 1}
FREQUENCY_MAP = {"ไม่ดู/ไม่ใช้": 0, "1-2 ครั้ง/อาทิตย์": 1, "3-4 ครั้ง/อาทิตย์": 2, "5-6 ครั้ง/อาทิตย์": 3, "ทุกวัน": 4}
DURATION_MAP = {"ไม่ดู/ไม่ใช้": 0, "1-2 ชม./วัน": 1, "3-4 ชม./วัน": 2, "5-6 ชม./วัน": 3, "มากกว่า 6 ชม./วัน": 4}

FESTIVAL_MAP = {
    "ไม่ดูโทรทัศน์เลย": 0, "ไม่ฟังเพลง/วิทยุเลย": 0, "ไม่ดูวิดีโอ/หนัง/ซีรีส์เลย": 0, "ไม่ใช้โซเชียลมีเดียเลย": 0,
    "ดูน้อยกว่าปกติ": 1, "ใช้น้อยกว่าปกติ": 1, "ฟังน้อยกว่าปกติ": 1,
    "ดูเท่าเดิม": 2, "ใช้เท่าเดิม": 2, "ฟังเท่าเดิม": 2,
    "ดูมากกว่าปกติ": 3, "ใช้มากกว่าปกติ": 3, "ฟังมากกว่าปกติ": 3,
}

LIKERT_MAP = {"1 ไม่สำคัญเลย": 1, "2 ไม่สำคัญ": 2, "3 เฉยๆ": 3, "4 สำคัญ": 4, "5 สำคัญมากที่สุด": 5}
INFLUENCER_MAP = {
    "1 ไม่มีอิทธิพลเลย": 1, "2 ไม่มีอิทธิพล": 2, "3 ปานกลาง": 3, 
    "4 มีอิทธิพล": 4, "5 มีอิทธิพลมากที่สุด": 5, "5 มีอิทธิพลมาก": 5
}

# --- Open-Ended Keyword Mappings (Standardization) ---
AMAZON_LIKE_KEYWORDS = {
    "amazon_like_convenience": ["หาง่าย", "สะดวก", "ซื้อง่าย", "สาขาเยอะ", "ใกล้", "เจอง่าย", "ปั๊ม", "สาขา"],
    "amazon_like_price":       ["ราคา", "ถูก", "ประหยัด", "คุ้ม", "จับต้อง", "ไม่แพง"],
    "amazon_like_taste":       ["อร่อย", "รสชาติ", "กลมกล่อม", "เข้มข้น"],
    "amazon_like_quality":     ["คุณภาพ", "มาตรฐาน", "น่าเชื่อถือ", "แบรนด์"],
    "amazon_like_aroma":       ["หอม", "กลิ่น"],
}

AMAZON_DISLIKE_KEYWORDS = {
    "amazon_dislike_taste":         ["ไม่อร่อย", "รสชาติ", "ไม่ถูกจริต", "แย่"],
    "amazon_dislike_strong":        ["เข้ม", "ขม", "เปรี้ยว", "หวาน"],
    "amazon_dislike_inconsistency": ["คงที่", "มาตรฐาน", "สาขา", "ไม่เหมือนกัน"],
    "amazon_dislike_burnt":         ["ไหม้", "เหม็น", "คั่วเข้ม"],
    "amazon_dislike_price":         ["แพง", "ราคา"],
    "amazon_dislike_no_exp":        ["ไม่เคย", "ไม่ดื่ม", "ไม่ชอบกาแฟ"],
}

TEA_REASON_KEYWORDS = {
    "tea_reason_taste":       ["อร่อย", "รสชาติ", "กลมกล่อม", "ชุ่มคอ", "สดชื่น"],
    "tea_reason_convenience": ["สะดวก", "ง่าย", "พร้อมดื่ม", "หาง่าย", "ไม่ต้องชง"],
    "tea_reason_aroma":       ["หอม", "กลิ่น"],
    "tea_reason_fresh":       ["สด", "สดใหม่", "ชงสด"],
    "tea_reason_custom":      ["เลือก", "กำหนด", "ตามใจ", "ระดับ", "ความหวาน"],
    "tea_reason_price":       ["ราคา", "ถูก", "ไม่แพง"],
    "tea_reason_health":      ["สุขภาพ", "ไม่หวาน", "ไม่อ้วน", "น้ำตาล"],
    "tea_reason_variety":     ["หลากหลาย", "ชนิด", "เมนู"],
    "tea_reason_quality":     ["คุณภาพ", "น่าเชื่อถือ", "ใบชาแท้", "ธรรมชาติ"],
}

# =================================================================
# 2. COLUMN RENAME RULES
# =================================================================

COLUMN_RENAME_RULES = [
    # Demographics
    ("gender",              lambda c: "เพศ" in c and len(c) < 10),
    ("age",                 lambda c: "อายุ" in c and len(c) < 15),
    ("occupation",          lambda c: "อาชีพ" in c and len(c) < 10),
    ("income",              lambda c: "รายได้" in c),
    ("education",           lambda c: "ระดับการศึกษา" in c),
    # Habits
    ("drinks_coffee",       lambda c: "คุณดื่มกาแฟหรือไม่" in c),
    ("likes_cafe_amazon",   lambda c: "คุณชอบดื่มกาแฟร้าน Cafe Amazon" in c),
    ("try_new_rtd_coffee",  lambda c: "ถ้ามีแบรนด์กาแฟพร้อมดื่ม" in c and "ออกใหม่" in c),
    ("drinks_tea",          lambda c: "คุณดื่มชาหรือไม่" in c),
    ("try_new_rtd_tea",     lambda c: "ถ้ามีแบรนด์ชาพร้อมดื่ม" in c and "ออกใหม่" in c),
    # Media
    ("most_seen_ad_channel", lambda c: "คุณเห็นสื่อโฆษณาผ่านช่องทางใดบ่อยที่สุด" in c),
    ("celebrity_influence",  lambda c: "ดารา/Presenter มีผล" in c),
    ("most_used_social",     lambda c: "คุณใช้โซเชียลมีเดียใดบ่อยที่สุด" in c),
    ("freq_tv",       lambda c: "ความถี่" in c and "โทรทัศน์" in c),
    ("freq_radio",    lambda c: "ความถี่" in c and "วิทยุ" in c),
    ("freq_ooh",      lambda c: "ความถี่" in c and "สื่อนอกบ้าน" in c),
    ("freq_online",   lambda c: "ความถี่" in c and "ออนไลน์" in c),
    ("duration_tv",       lambda c: "ระยะเวลา" in c and "โทรทัศน์" in c),
    ("duration_radio",    lambda c: "ระยะเวลา" in c and "วิทยุ" in c),
    ("duration_ooh",      lambda c: "ระยะเวลา" in c and "สื่อนอกบ้าน" in c),
    ("duration_online",   lambda c: "ระยะเวลา" in c and "ออนไลน์" in c),
    ("festival_social_media", lambda c: "ในวันหยุดยาว" in c and "โซเชียลมีเดีย" in c),
    ("festival_tv",           lambda c: "ในวันหยุดยาว" in c and "โทรทัศน์" in c),
    ("festival_video",        lambda c: "ในวันหยุดยาว" in c and "วิดีโอ" in c),
    ("festival_music",        lambda c: "ในวันหยุดยาว" in c and "เพลง" in c),
    # Importance & Influencers
    ("coffee_imp_taste_fresh",   lambda c: "รสชาติดีเหมือนกาแฟสด" in c),
    ("coffee_imp_strong",        lambda c: "รสชาติเข้มข้น" in c and "กาแฟ" in c),
    ("coffee_imp_smooth",        lambda c: "รสชาตินุ่มละมุน" in c and "กาแฟ" in c),
    ("coffee_imp_sour",          lambda c: "รสชาติเปรี้ยว" in c and "กาแฟ" in c),
    ("coffee_imp_aroma",         lambda c: "กลิ่นหอมกาแฟ" in c),
    ("coffee_imp_caffeine",      lambda c: "ความดีด/ตื่นตัว" in c and "กาแฟ" in c),
    ("coffee_imp_origin",        lambda c: "แหล่งที่มาของเมล็ดกาแฟ" in c),
    ("coffee_imp_convenience",   lambda c: "ความสะดวก/พกพาง่าย" in c and "กาแฟ" in c),
    ("coffee_imp_affordable",    lambda c: "ประหยัดกว่า" in c and "กาแฟ" in c),
    ("coffee_imp_brand_trust",   lambda c: "แบรนด์ดัง น่าเชื่อถือ" in c and "กาแฟ" in c),
    ("coffee_imp_premium_image", lambda c: "ภาพลักษณ์ดูดี" in c and "กาแฟ" in c),
    ("coffee_imp_packaging",     lambda c: "แพ็คเกจ/ขวดสวย" in c and "กาแฟ" in c),
    ("coffee_inf_celebrity",         lambda c: "อิทธิพล" in c and "รีวิวจากดารา" in c and "กาแฟ" in c),
    ("coffee_inf_food_blogger",      lambda c: "อิทธิพล" in c and "บล็อกเกอร์สายอาหาร" in c and "กาแฟ" in c),
    ("coffee_inf_coffee_blogger",    lambda c: "อิทธิพล" in c and "บล็อกเกอร์สายกาแฟ" in c),
    ("coffee_inf_lifestyle_blogger", lambda c: "อิทธิพล" in c and "บล็อกเกอร์สายไลฟ์สไตล์" in c and "กาแฟ" in c),
    ("coffee_inf_friends_family",    lambda c: "อิทธิพล" in c and "เพื่อน ครอบครัว" in c and "กาแฟ" in c),
    ("tea_imp_aroma",         lambda c: "กลิ่นหอม" in c and "ชาพร้อมดื่ม" in c and "กาแฟ" not in c),
    ("tea_imp_strong",        lambda c: "รสชาติชาเขียวเข้มข้น" in c),
    ("tea_imp_no_sugar",      lambda c: "ไม่เติมน้ำตาล" in c and "ชาพร้อมดื่ม" in c),
    ("tea_imp_zero_cal",      lambda c: "ไม่มีแคลอรี่" in c and "ชาพร้อมดื่ม" in c),
    ("tea_imp_origin",        lambda c: "แหล่งที่มาของใบชา" in c),
    ("tea_imp_brewing",       lambda c: "วิธีการชง" in c and "ชาพร้อมดื่ม" in c),
    ("tea_imp_convenience",   lambda c: "ความสะดวก" in c and "ชาพร้อมดื่ม" in c and "กาแฟ" not in c),
    ("tea_imp_brand_trust",   lambda c: "แบรนด์ดัง น่าเชื่อถือ" in c and "ชาพร้อมดื่ม" in c and "กาแฟ" not in c),
    ("tea_imp_premium_image", lambda c: "ภาพลักษณ์ดูดี" in c and "ชาพร้อมดื่ม" in c and "กาแฟ" not in c),
    ("tea_imp_packaging",     lambda c: "แพ็คเกจ" in c and "ชาพร้อมดื่ม" in c and "กาแฟ" not in c),
    ("tea_inf_celebrity",         lambda c: "อิทธิพล" in c and "รีวิวจากดารา" in c and "ชาพร้อมดื่ม" in c and "กาแฟ" not in c),
    ("tea_inf_food_blogger",      lambda c: "อิทธิพล" in c and "บล็อกเกอร์สายอาหาร" in c and "ชาพร้อมดื่ม" in c and "กาแฟ" not in c),
    ("tea_inf_health_blogger",    lambda c: "อิทธิพล" in c and "บล็อกเกอร์สายสุขภาพ" in c and "ชาพร้อมดื่ม" in c),
    ("tea_inf_lifestyle_blogger", lambda c: "อิทธิพล" in c and "บล็อกเกอร์สายไลฟ์สไตล์" in c and "ชาพร้อมดื่ม" in c and "กาแฟ" not in c),
    ("tea_inf_friends_family",    lambda c: "อิทธิพล" in c and "เพื่อน ครอบครัว" in c and "ชาพร้อมดื่ม" in c and "กาแฟ" not in c),
    # Text columns
    ("amazon_like_text",   lambda c: "ชอบดื่มกาแฟ Cafe Amazon" in c and "เหตุผลที่ชอบ" in c),
    ("amazon_dislike_text", lambda c: "ไม่ชอบดื่มกาแฟ Cafe Amazon" in c and "เหตุผล" in c),
    ("tea_pref_text",       lambda c: "ชอบดื่มชาประเภทนั้น" in c or ("เหตุผล" in c and "ชา" in c and "กาแฟ" not in c)),
]

# =================================================================
# 3. HELPER FUNCTIONS
# =================================================================

def classify_text(text, keyword_map):
    """Categorize open-ended text into one-hot categories."""
    result = {cat: 0 for cat in keyword_map}
    if pd.isna(text) or str(text).strip() in ["-", "", "ไม่มี", "ไม่ทราบ"]:
        return result
    text_lower = str(text).lower()
    for cat, keywords in keyword_map.items():
        if any(kw in text_lower for kw in keywords):
            result[cat] = 1
    return result

def encode_willingness(val):
    """Score multi-select willingness responses (0-5)."""
    if pd.isna(val) or val == "ไม่ลอง": return 0
    options = str(val).split(",")
    score = 0
    mapping = {"ลองเลย": 5, "รีวิว": 4, "โฆษณา": 3, "แจก": 2, "โปรโมชั่น": 1}
    for opt in options:
        for key, s in mapping.items():
            if key in opt: score = max(score, s)
    return score

# =================================================================
# 4. PIPELINE STEPS
# =================================================================

def step1_load_and_target(filepath):
    print(" STEP 1 │ Loading Data & Creating Target")
    df = pd.read_csv(filepath, skiprows=SKIP_ROWS)
    df = df.dropna(subset=["Timestamp"]).copy()
    
    # Rename Columns
    col_map = {}
    used = set()
    for col in df.columns:
        for name, fn in COLUMN_RENAME_RULES:
            if fn(col) and name not in used:
                col_map[col] = name
                used.add(name)
                break
    df = df.rename(columns=col_map)
    
    # Create Target
    def is_w(v): return 0 if v == "ไม่ลอง" else (1 if pd.notna(v) else np.nan)
    df["Target_Willing_RTD"] = df.apply(lambda r: 1 if is_w(r.get("try_new_rtd_coffee")) == 1 or is_w(r.get("try_new_rtd_tea")) == 1 else (0 if is_w(r.get("try_new_rtd_coffee")) == 0 or is_w(r.get("try_new_rtd_tea")) == 0 else np.nan), axis=1)
    
    df = df.dropna(subset=["Target_Willing_RTD"]).copy()
    df["Target_Willing_RTD"] = df["Target_Willing_RTD"].astype(int)
    print(f"  ✓ Valid Respondents: {len(df)}")
    return df

def step2_cleaning_and_impute(df):
    print("\n STEP 2 │ Cleaning & Hybrid Imputation")
    
    # Open-Ended Standardization
    for col, kmap in [("amazon_like_text", AMAZON_LIKE_KEYWORDS), 
                      ("amazon_dislike_text", AMAZON_DISLIKE_KEYWORDS), 
                      ("tea_pref_text", TEA_REASON_KEYWORDS)]:
        if col in df.columns:
            cats = df[col].apply(lambda x: classify_text(x, kmap))
            df = pd.concat([df.drop(col, axis=1), pd.DataFrame(cats.tolist(), index=df.index)], axis=1)
    
    # Hybrid Imputation
    # Mode for small missing
    for c in ["gender", "income", "festival_social_media"]:
        if c in df.columns:
            df[c] = df[c].replace("ไม่ระบุ", np.nan)
            df[c] = df[c].fillna(df[c].mode()[0] if not df[c].mode().empty else np.nan)
    
    # Unknown for large missing
    for c in ["age", "education"]:
        if c in df.columns: df[c] = df[c].fillna("ไม่ระบุ")
        
    # Logical for Amazon
    if "likes_cafe_amazon" in df.columns:
        df["likes_cafe_amazon"] = df["likes_cafe_amazon"].fillna("ไม่เคยดื่มเลย")
        
    print("  ✓ Hybrid Imputation & Text Categorization Complete")
    return df

def step3_encoding(df):
    print("\n STEP 3 │ Feature Encoding")
    
    # Ordinal Encoding
    maps = [("gender", GENDER_MAP), ("age", AGE_MAP), ("income", INCOME_MAP), 
            ("education", EDUCATION_MAP), ("drinks_coffee", DRINKS_MAP), ("drinks_tea", DRINKS_MAP),
            ("celebrity_influence", CELEBRITY_MAP)]
    for c, m in maps:
        if c in df.columns: df[c] = df[c].map(m)
        
    if "likes_cafe_amazon" in df.columns:
        df["likes_cafe_amazon"] = df["likes_cafe_amazon"].map({"ชอบดื่ม": 2, "ไม่ชอบดื่ม": 1, "ไม่เคยดื่มเลย": 0})
        
    # Batch Encoding (Likert/Freq)
    for cols, m in [ (["freq_tv", "freq_radio", "freq_ooh", "freq_online"], FREQUENCY_MAP),
                     (["duration_tv", "duration_radio", "duration_ooh", "duration_online"], DURATION_MAP),
                     (["festival_tv", "festival_social_media", "festival_video", "festival_music"], FESTIVAL_MAP),
                     ([c for c in df.columns if "_imp_" in c], LIKERT_MAP),
                     ([c for c in df.columns if "_inf_" in c], INFLUENCER_MAP) ]:
        for c in [x for x in cols if x in df.columns]: df[c] = df[c].map(m)

    # One-Hot Encoding
    for c, p in [("occupation", "occ"), ("most_used_social", "soc"), ("most_seen_ad_channel", "ad")]:
        if c in df.columns:
            df = pd.concat([df.drop(c, axis=1), pd.get_dummies(df[c], prefix=p)], axis=1)
            
    # Willingness Scoring
    for c in ["try_new_rtd_coffee", "try_new_rtd_tea"]:
        if c in df.columns: df[c] = df[c].apply(encode_willingness)

    # Structural Nulls (Non-consumers get 0)
    c_rel = [c for c in df.columns if "coffee_imp" in c or "coffee_inf" in c or c == "try_new_rtd_coffee"]
    t_rel = [c for c in df.columns if "tea_imp" in c or "tea_inf" in c or c == "try_new_rtd_tea"]
    if "drinks_coffee" in df.columns: df.loc[df["drinks_coffee"] == 0, c_rel] = df.loc[df["drinks_coffee"] == 0, c_rel].fillna(0)
    if "drinks_tea" in df.columns: df.loc[df["drinks_tea"] == 0, t_rel] = df.loc[df["drinks_tea"] == 0, t_rel].fillna(0)

    print(f"  ✓ Features Encoded. Final Columns: {len(df.columns)}")
    return df

# =================================================================
# MAIN EXECUTION
# =================================================================

def run_pipeline():
    print("="*65 + "\n BEVERAGE SURVEY DATA PREPARATION PIPELINE\n" + "="*65)
    
    df = step1_load_and_target(INPUT_FILE)
    df = step2_cleaning_and_impute(df)
    df = step3_encoding(df)
    
    # Final Export
    df.to_csv(OUTPUT_FILE, index=False)
    print("\n" + "="*65)
    print(f" ✅ PIPELINE COMPLETE: {OUTPUT_FILE}")
    print(f"    Dimensions: {df.shape[0]} rows x {df.shape[1]} columns")
    print("="*65)
    return df

if __name__ == "__main__":
    run_pipeline()
