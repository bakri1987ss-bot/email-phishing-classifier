
#!/usr/bin/env python3
"""
scripts/parse_emails.py
قراءة data/emails.csv، تحقق من الأعمدة، طباعة ملخّص وحفظ نسخة نظيفة.
"""
import pandas as pd
import sys
import os

CSV_PATH = os.path.join('data','emails.csv')
OUT_PATH = os.path.join('data','emails_clean.csv')

def main(infile=CSV_PATH):
    if not os.path.exists(infile):
        print(f"ERROR: file not found: {infile}")
        sys.exit(1)
    try:
        df = pd.read_csv(infile)
    except Exception as e:
        print("ERROR reading CSV:", e)
        sys.exit(2)

    expected = {'id','subject','body','label'}
    print("Columns found:", list(df.columns))
    if not expected.issubset(set(df.columns)):
        print("ERROR: expected columns:", expected)
        print("Please format the CSV with header: id,subject,body,label")
        sys.exit(3)

    print(f"Loaded {len(df)} emails.")
    if len(df) == 0:
        print("No rows in CSV.")
        sys.exit(0)

    print("\nFirst 5 rows:")
    print(df.head(5).to_string(index=False))

    # تحويل label إن كانت نصية "1"/"0" إلى أعداد صحيحة
    try:
        df['label'] = df['label'].astype(int)
    except Exception:
        print("Warning: could not convert label to int; leaving as-is.")

    # حفظ نسخة نظيفة
    df.to_csv(OUT_PATH, index=False)
    print(f"\nSaved cleaned CSV to: {OUT_PATH}")

if __name__ == "__main__":
    main()
