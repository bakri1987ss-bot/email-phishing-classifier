#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
score_email.py
Simple CLI tool to score one email using saved model & vectorizer.
Usage:
python3 scripts/score_email.py '{"subject":"...", "body":"..."}'
"""

import sys
import json
from pathlib import Path
import joblib
import re
from bs4 import BeautifulSoup
from scipy import sparse

ROOT = Path.cwd()
MODEL = ROOT / "models" / "email_logreg.joblib"
VECT = ROOT / "models" / "tfidf_vectorizer.joblib"

if not MODEL.exists():
    raise FileNotFoundError("Model not found: models/email_logreg.joblib")
if not VECT.exists():
    raise FileNotFoundError("Vectorizer not found: models/tfidf_vectorizer.joblib")

clf = joblib.load(MODEL)
tfidf = joblib.load(VECT)

def clean_text(text):
    if not isinstance(text, str):
        return ''
    text = BeautifulSoup(text, 'lxml').get_text(separator=' ')
    text = re.sub(r'https?://\S+|www\.\S+', ' <URL> ', text)
    text = text.lower()
    text = re.sub(r'[^a-z0-9<> ]+', ' ', text)
    return " ".join(text.split())

def extract_manual_features(text):
    num_urls = len(re.findall(r'<URL>', text))
    body_len = len(text)
    return [num_urls, body_len]

if __name__ == "__main__":
    raw = sys.argv[1]
    data = json.loads(raw)
    text = (data.get('subject','') + ' ' + data.get('body',''))
    cleaned = clean_text(text)
    X_text = tfidf.transform([cleaned])
    manual = extract_manual_features(cleaned)
    X = sparse.hstack([X_text, sparse.csr_matrix([manual])])
    proba = clf.predict_proba(X)[:,1][0]
    pred = int(proba > 0.5)
    print(json.dumps({'prediction': pred, 'phishing_probability': float(proba)}))
