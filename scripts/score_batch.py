#!/usr/bin/env python3
"""
Batch scoring script for email phishing classifier.
Usage:
    python3 scripts/score_batch.py --input data/test_new_emails.csv --output results/predictions_new.csv
"""

import joblib
import pandas as pd
import re
import argparse
import numpy as np
from bs4 import BeautifulSoup

MODEL = "models/email_logreg.joblib"
VECT = "models/tfidf_vectorizer.joblib"

def clean_text(text):
    if not isinstance(text, str):
        return ''
    text = BeautifulSoup(text, 'lxml').get_text(separator=' ')
    text = re.sub(r'https?://\S+|www\.\S+', ' <URL> ', text)
    text = text.lower()
    text = re.sub(r'[^a-z0-9<> ]+', ' ', text)
    return text.strip()

# ---- Parse command line arguments ----
parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True, help="Path to input CSV file")
parser.add_argument("--output", required=True, help="Path to save output CSV file")
args = parser.parse_args()

# ---- Load model and vectorizer ----
print("Loading model and vectorizer...")
tfidf = joblib.load(VECT)
clf = joblib.load(MODEL)

# ---- Read input data ----
print(f"Reading input data from: {args.input}")
df = pd.read_csv(args.input)

# Ensure required columns exist
if not {'subject', 'body'}.issubset(df.columns):
    raise ValueError("Input CSV must contain 'subject' and 'body' columns")

# ---- Clean and prepare text ----
df['text'] = df['subject'].fillna('') + ' ' + df['body'].fillna('')
df['cleaned_text'] = df['text'].apply(clean_text)

# ---- Transform using saved TF-IDF ----
print("Transforming text with loaded TF-IDF vectorizer...")
X = tfidf.transform(df['cleaned_text'])

# ---- Ensure feature count matches model ----
expected_features = clf.coef_.shape[1]
if X.shape[1] != expected_features:
    print(f"⚠️ Warning: X has {X.shape[1]} features, model expects {expected_features}")
    X_full = np.zeros((X.shape[0], expected_features))
    min_feat = min(X.shape[1], expected_features)
    X_full[:, :min_feat] = X[:, :min_feat].toarray()
    X = X_full

# ---- Predict ----
print("Generating predictions...")
probs = clf.predict_proba(X)[:, 1]
df['phishing_probability'] = probs
df['prediction'] = (df['phishing_probability'] >= 0.5).astype(int)

# ---- Save output ----
df.to_csv(args.output, index=False)
print(f"✅ Saved predictions to: {args.output}")
