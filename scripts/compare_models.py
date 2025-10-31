#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compare several models on the training dataset and save results.

This script is a compact version of the compare logic used in the main pipeline.
Run: python3 scripts/compare_models.py
"""

import os
import json
import logging
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from scipy import sparse

# Optional: XGBoost
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("compare_models")

ROOT = Path = os.getcwd()
DATA_PATH = os.path.join(ROOT, "data", "emails.csv")
RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

def simple_clean(s):
    import re
    from bs4 import BeautifulSoup
    s = BeautifulSoup(str(s or ""), "lxml").get_text(separator=" ")
    s = re.sub(r'https?://\S+|www\.\S+', " url ", s)
    s = re.sub(r'[^a-z\s]', ' ', s.lower())
    s = " ".join(s.split())
    return s

df = pd.read_csv(DATA_PATH)
df['cleaned_text'] = df['body'].apply(simple_clean)
vectorizer = TfidfVectorizer(max_features=1000)
X_text = vectorizer.fit_transform(df['cleaned_text'])
# simple manual features
df['num_urls'] = df['body'].str.count(r'http|www')
manual_feats = df[['num_urls']].fillna(0).values
X = sparse.hstack([X_text, sparse.csr_matrix(manual_feats)])
y = df['label'].astype(int).values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

models = {
    "Logistic Regression": LogisticRegression(max_iter=200, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
    "Naive Bayes": MultinomialNB(),
}
if HAS_XGB:
    models["XGBoost"] = XGBClassifier(eval_metric="logloss", use_label_encoder=False, n_estimators=150, max_depth=5, learning_rate=0.1)

results = []
for name, model in models.items():
    log.info(f"Training {name}...")
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else preds
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    auc = roc_auc_score(y_test, probs) if hasattr(model, "predict_proba") else np.nan
    results.append({"Model": name, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1, "ROC-AUC": auc})
    log.info("%s: F1=%.3f, ROC-AUC=%.3f", name, f1, auc if not np.isnan(auc) else 0.0)

results_df = pd.DataFrame(results).sort_values(by="F1", ascending=False)
results_df.to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"), index=False)
plt.figure(figsize=(8, 5))
plt.bar(results_df["Model"], results_df["F1"])
plt.title("Model F1-score Comparison")
plt.ylabel("F1-score")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "model_comparison.png"))
plt.close()
log.info("Saved model comparison to results.")
