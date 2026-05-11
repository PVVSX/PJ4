import pandas as pd
import sqlite3
import os

print("=" * 60)
print(" DATABASE INTEGRATION PIPELINE")
print("=" * 60)

DATA_DIR = "../data/processed"
DB_DIR = "../data"
CSV_FILE = os.path.join(DATA_DIR, "Cleaned_ML_Dataset_v3_clustered.csv")
DB_FILE = os.path.join(DB_DIR, "survey_database.db")

if not os.path.exists(CSV_FILE):
    print(f"❌ Error: Could not find {CSV_FILE}")
    exit(1)

print(f"Loading dataset from {CSV_FILE}...")
df = pd.read_csv(CSV_FILE)
print(f"  ✓ Loaded {df.shape[0]} rows and {df.shape[1]} columns.")

print(f"\nConnecting to SQLite database at {DB_FILE}...")
conn = sqlite3.connect(DB_FILE)

table_name = "survey_data"
print(f"Writing data to table '{table_name}'...")
df.to_sql(table_name, conn, if_exists="replace", index=False)

cursor = conn.cursor()
cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
count = cursor.fetchone()[0]
print(f"  ✓ Successfully verified {count} records in database.")

conn.close()

print("\n" + "=" * 60)
print(" ✅ DATABASE SETUP COMPLETE!")
print("=" * 60)
