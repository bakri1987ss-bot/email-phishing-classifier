#!/usr/bin/env python3
# create_project_structure.py
"""
Create project folder structure and write starter files for the
email-phishing-classifier project. Files include README, requirements,
core pipeline, utils, and deployment stubs (API + UI).

Run:
    python3 create_project_structure.py
"""

import os
from pathlib import Path
import json
import stat

ROOT = Path.cwd()  # current working directory
print("Project root:", ROOT)

# directories to create
dirs = [
    "data",
    "models",
    "results",
    "results/plots",
    "src",
    "deployment",
    "scripts"
]

# files to create with their contents
files = {}

# README.md (Arabic summary with short English notes)
files["README.md"] = """# Email Phishing Classifier

This repository contains an end-to-end pipeline for detecting phishing emails.
It includes:
- text cleaning (HTML removal, URL tokenization, lemmatization via spaCy/NLTK)
- manual feature extraction (num_urls, has_html, attachment_flag, etc.)
- TF-IDF + classical ML models (Logistic Regression, RandomForest, NaiveBayes)
- model comparison and selection (Phase 3)
- scoring, analysis, error reporting and HTML report
- deployment stubs: API (Flask) and UI (Streamlit)

## Quick start

1. Create virtualenv, install requirements:
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

2. Put your `emails.csv` inside the `data/` folder. Required columns:
   id, subject, body, label (0 legit, 1 phishing)

3. Run the pipeline:
    python3 src/email_phishing_pipeline_complete.py

4. Run API (optional):
    cd deployment
    python3 email_phishing_api.py

5. Run UI (optional):
    cd deployment
    streamlit run email_phishing_ui.py

See `src/` for the code and `results/` for outputs.
"""

# requirements.txt
files["requirements.txt"] = """pandas>=1.3
numpy>=1.21
scikit-learn>=1.0
matplotlib>=3.4
seaborn>=0.11
joblib>=1.1
beautifulsoup4>=4.9
lxml>=4.6
nltk>=3.6
spacy>=3.0
flask>=2.0
streamlit>=1.0
xgboost>=1.5
imbalanced-learn>=0.8
tldextract>=3.1
"""

# .gitignore
files[".gitignore"] = """venv/
__pycache__/
*.pyc
models/
results/
.ipynb_checkpoints/
"""

# src/utils.py (helpers)
files["src/utils.py"] = '''"""
Utility functions for the email phishing project.

All comments in English.
"""

import re
from bs4 import BeautifulSoup

def strip_html(text):
    """Remove HTML tags and return plain text."""
    return BeautifulSoup(str(text or ""), "lxml").get_text(separator=" ")

def replace_urls_with_token(text):
    """Replace http(s) and www links with <URL> token."""
    return re.sub(r'https?://\\S+|www\\.\\S+', " <URL> ", str(text or ""))

def is_html_present(text):
    """Return True if the raw text contains HTML tags."""
    return bool(re.search(r'<[^>]+>', str(text or "")))
'''

# src/email_phishing_pipeline_complete.py
# We'll embed the combined pipeline (Phase2 + Phase3) — a slightly trimmed but functional version.
files["src/email_phishing_pipeline_complete.py"] = '''"""
Complete pipeline (Phase 2 + Phase 3) for email phishing detection.

This file:
 - cleans text (spaCy/NLTK fallback)
 - extracts manual features
 - fits TF-IDF and trains a LogisticRegression baseline (Phase2)
 - compares multiple models (Phase3) and saves best model
 - scores dataset and saves reports/plots

Comments are in English.
"""

import os
import re
import sys
import json
import logging
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from scipy import sparse

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve, roc_auc_score, accuracy_score,
    precision_score, recall_score, f1_score
)
from sklearn.model_selection import train_test_split

# Optional libraries (if installed)
HAS_SPACY = False
try:
    import spacy
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    HAS_SPACY = True
except Exception:
    HAS_SPACY = False

HAS_NLTK = False
try:
    import nltk
    from nltk.tokenize import word_tokenize
    from nltk.stem import WordNetLemmatizer
    from nltk.corpus import stopwords
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    HAS_NLTK = True
except Exception:
    HAS_NLTK = False

HAS_XGB = False
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

HAS_SMOTE = False
try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except Exception:
    HAS_SMOTE = False

from bs4 import BeautifulSoup

# logging config
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("pipeline")

ROOT = Path.cwd()
DATA_PATH = ROOT / "data" / "emails.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PHASE2_PATH = MODELS_DIR / "email_logreg_complete.joblib"
VECT_PHASE2_PATH = MODELS_DIR / "tfidf_vectorizer_complete.joblib"
MANUAL_FEATURES_PATH = MODELS_DIR / "manual_features_complete.json"
FINAL_MODEL_PATH = MODELS_DIR / "final_email_model.pkl"
FINAL_VECT_PATH = MODELS_DIR / "final_tfidf_vectorizer.pkl"

THRESHOLD = 0.6
ATTACHMENT_WEIGHT = 2.0
TFIDF_MAX_FEATURES = 20000
TFIDF_NGRAM = (1,2)

MANUAL_FEATURE_NAMES = [
    'num_urls','has_html','num_exclamation','num_words','avg_word_len',
    'attachment_flag','url_has_ip','suspicious_flag','upper_ratio','digit_ratio'
]

SUSPICIOUS_WORDS = [
    'verify','confirm','billing','account','password','urgent','payment','reset','suspend','click here','confirm billing'
]

# -----------------------
# Text cleaning & lemmatization
# -----------------------
def strip_html(text):
    return BeautifulSoup(str(text or ""), "lxml").get_text(separator=" ")

def pos_lemmatize_spacy(text):
    doc = nlp(text)
    toks = []
    for tok in doc:
        if tok.is_space or tok.is_punct:
            continue
        t = tok.lemma_.lower().strip()
        if t:
            toks.append(t)
    return " ".join(toks)

wnl = WordNetLemmatizer() if HAS_NLTK else None
STOP_WORDS = set(stopwords.words('english')) if HAS_NLTK else set()

def simple_lemmatize_nltk(text):
    toks = []
    for t in word_tokenize(text):
        t = t.lower().strip()
        if len(t) <= 1:
            continue
        if t in STOP_WORDS:
            continue
        toks.append(wnl.lemmatize(t) if wnl else t)
    return " ".join(toks)

def clean_text(text):
    if not isinstance(text, str):
        text = ""
    s = strip_html(text)
    s = re.sub(r'https?://\\S+|www\\.\\S+', " <URL> ", s)
    s = s.lower()
    s = re.sub(r'[^a-z0-9<> ]+', ' ', s)
    s = re.sub(r'\\s+', ' ', s).strip()
    if HAS_SPACY:
        return pos_lemmatize_spacy(s)
    elif HAS_NLTK:
        return simple_lemmatize_nltk(s)
    else:
        return " ".join([t for t in s.split() if len(t) > 1])

# -----------------------
# Feature extraction
# -----------------------
def extract_manual_features_pair(cleaned_text, raw_text):
    raw = str(raw_text or "")
    num_urls = int(cleaned_text.lower().count('<url>'))
    has_html = int(bool(re.search(r'<[^>]+>', raw)))
    num_exclamation = raw.count('!')
    words = cleaned_text.split()
    num_words = len(words)
    avg_word_len = float(np.mean([len(w) for w in words])) if num_words > 0 else 0.0
    attachment_flag = int(bool(re.search(r'\\b(attached|attachment|invoice\\.zip|invoice|attachment:|\\.zip|\\.rar|\\.pdf)\\b', raw, flags=re.I)))
    url_has_ip = int(bool(re.search(r'https?://\\d+\\.\\d+\\.\\d+\\.\\d+', raw)))
    txt_lower = raw.lower()
    suspicious_flag = int(any(w in txt_lower for w in SUSPICIOUS_WORDS))
    letters = [c for c in raw if c.isalpha()]
    upper_ratio = (sum(1 for c in letters if c.isupper()) / len(letters)) if len(letters) > 0 else 0.0
    digits = [c for c in raw if c.isdigit()]
    digit_ratio = (len(digits) / (len(raw) + 1e-9))
    return [num_urls, has_html, num_exclamation, num_words, avg_word_len, attachment_flag, url_has_ip, suspicious_flag, upper_ratio, digit_ratio]

# -----------------------
# Phase2 training
# -----------------------
def train_phase2_and_save(data_path=DATA_PATH):
    log.info("Phase2: Loading data from %s", data_path)
    df = pd.read_csv(data_path)
    if 'subject' not in df.columns: df['subject'] = ''
    if 'body' not in df.columns: df['body'] = ''
    df['text_combined'] = df['subject'].fillna('') + ' ' + df['body'].fillna('')
    log.info("Phase2: Cleaning texts...")
    df['cleaned_text'] = df['text_combined'].apply(clean_text)
    log.info("Phase2: Extracting manual features...")
    manual_feats = np.array([extract_manual_features_pair(c, r) for c, r in zip(df['cleaned_text'], df['body'])])
    with open(MANUAL_FEATURES_PATH, 'w', encoding='utf-8') as f:
        json.dump(MANUAL_FEATURE_NAMES, f, indent=2)
    log.info("Saved manual features list to %s", MANUAL_FEATURES_PATH)
    log.info("Phase2: Fitting TF-IDF...")
    tfidf = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, ngram_range=TFIDF_NGRAM, stop_words='english')
    X_text = tfidf.fit_transform(df['cleaned_text'].astype(str))
    X = sparse.hstack([X_text, sparse.csr_matrix(manual_feats)])
    if 'label' not in df.columns:
        raise ValueError("Dataset must contain 'label' column for supervised training.")
    y = df['label'].astype(int).values
    sample_weights = np.ones(len(y))
    try:
        attach_idx = MANUAL_FEATURE_NAMES.index('attachment_flag')
        sample_weights[manual_feats[:, attach_idx] == 1] = ATTACHMENT_WEIGHT
        log.info("Applied attachment sample weight = %.2f", ATTACHMENT_WEIGHT)
    except Exception as e:
        log.warning("Could not apply attachment sample weight: %s", e)
    log.info("Phase2: Training LogisticRegression (baseline)...")
    clf = LogisticRegression(max_iter=1000, class_weight='balanced')
    clf.fit(X, y, sample_weight=sample_weights)
    joblib.dump(clf, MODEL_PHASE2_PATH)
    joblib.dump(tfidf, VECT_PHASE2_PATH)
    log.info("Saved Phase2 model to %s and vectorizer to %s", MODEL_PHASE2_PATH, VECT_PHASE2_PATH)
    try:
        y_pred = clf.predict(X)
        report = classification_report(y, y_pred, zero_division=0)
        log.info("Phase2 training report:\\n%s", report)
    except Exception as e:
        log.warning("Could not compute training report: %s", e)
    return df, manual_feats, clf, tfidf

# -----------------------
# Scoring with a model
# -----------------------
def score_using_model(model_path, vect_path, input_path=DATA_PATH, output_path=RESULTS_DIR / "predictions_phase.csv", threshold=THRESHOLD):
    log.info("Scoring: Loading model %s and vectorizer %s", model_path, vect_path)
    clf = joblib.load(model_path)
    tfidf = joblib.load(vect_path)
    df = pd.read_csv(input_path)
    if 'subject' not in df.columns: df['subject'] = ''
    if 'body' not in df.columns: df['body'] = ''
    df['text_combined'] = df['subject'].fillna('') + ' ' + df['body'].fillna('')
    df['cleaned_text'] = df['text_combined'].apply(clean_text)
    manual_feats = np.array([extract_manual_features_pair(c, r) for c, r in zip(df['cleaned_text'], df['body'])])
    X_text = tfidf.transform(df['cleaned_text'].astype(str))
    X_combined = sparse.hstack([X_text, sparse.csr_matrix(manual_feats)])
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X_combined)[:, 1]
    else:
        try:
            decision = clf.decision_function(X_combined)
            probs = 1 / (1 + np.exp(-decision))
            if probs.ndim > 1:
                probs = probs[:, 1]
        except Exception:
            preds = clf.predict(X_combined)
            probs = preds
    def post_reply_fwd(subj, body, p):
        s = (subj or "").lower().strip()
        b = (body or "").lower()
        if s.startswith('re:') or s.startswith('fwd:'):
            if '<url>' not in b and not any(k in b for k in ['invoice','payment','confirm','verify']):
                return max(0.0, p - 0.25)
        return p
    probs_post = np.array([post_reply_fwd(s, b, p) for s, b, p in zip(df['subject'], df['body'], probs)])
    try:
        att_idx = MANUAL_FEATURE_NAMES.index('attachment_flag')
        ip_idx = MANUAL_FEATURE_NAMES.index('url_has_ip')
        susp_idx = MANUAL_FEATURE_NAMES.index('suspicious_flag')
    except Exception:
        att_idx, ip_idx, susp_idx = 5, 6, 7
    boosted = []
    for i, p in enumerate(probs_post):
        mf = manual_feats[i]
        attachment_flag = int(mf[att_idx])
        url_has_ip = int(mf[ip_idx])
        suspicious_flag = int(mf[susp_idx])
        num_urls = int(mf[0])
        if attachment_flag == 1:
            if suspicious_flag == 1 or url_has_ip == 1 or num_urls > 0:
                p = max(p, 0.70)
            else:
                p = min(1.0, p + 0.15)
        if url_has_ip == 1:
            p = max(p, 0.65)
        boosted.append(p)
    probs_final = np.array(boosted)
    df['phishing_probability'] = probs_final
    df['prediction'] = (df['phishing_probability'] >= threshold).astype(int)
    df.to_csv(output_path, index=False)
    log.info("Saved scoring output to %s", output_path)
    if 'label' in df.columns:
        errs = df[df['label'].astype(int) != df['prediction'].astype(int)]
        errs_path = RESULTS_DIR / "error_cases_phase.csv"
        errs.to_csv(errs_path, index=False)
        log.info("Saved error cases to %s (count=%d)", errs_path, len(errs))
    return df, manual_feats

# -----------------------
# Phase3: model comparison and saving best model
# -----------------------
def compare_models_and_save(X_text_matrix, manual_feats_matrix, y_array, vectorizer_obj, use_smote=False, random_state=42):
    log.info("Phase3: Preparing feature matrix for model comparison...")
    X_full = sparse.hstack([X_text_matrix, sparse.csr_matrix(manual_feats_matrix)])
    X_train, X_test, y_train, y_test = train_test_split(X_full, y_array, test_size=0.25, random_state=random_state, stratify=y_array)
    if use_smote and HAS_SMOTE:
        log.info("Phase3: Applying SMOTE to training set...")
        try:
            sm = SMOTE(random_state=random_state)
            X_train_dense = X_train.toarray()
            X_res, y_res = sm.fit_resample(X_train_dense, y_train)
            X_train = sparse.csr_matrix(X_res)
            y_train = y_res
            log.info("Phase3: SMOTE applied, new train shape: %s", X_train.shape)
        except Exception as e:
            log.warning("SMOTE failed: %s (continuing without SMOTE)", e)
    elif use_smote and not HAS_SMOTE:
        log.warning("SMOTE requested but imblearn not available.")
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight='balanced'),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=random_state),
        "Naive Bayes": MultinomialNB()
    }
    if HAS_XGB:
        pos = np.sum(y_train == 1)
        neg = np.sum(y_train == 0)
        spw = float(neg / (pos + 1e-9)) if pos > 0 else 1.0
        models["XGBoost"] = XGBClassifier(eval_metric="logloss", use_label_encoder=False, scale_pos_weight=spw, n_estimators=150, max_depth=5, learning_rate=0.1, random_state=random_state)
    results = []
    trained_models = {}
    for name, m in models.items():
        log.info("Phase3: Training model: %s", name)
        try:
            m.fit(X_train, y_train)
        except Exception as e:
            log.error("Model %s failed to fit: %s", name, e)
            continue
        trained_models[name] = m
        preds = m.predict(X_test)
        if hasattr(m, "predict_proba"):
            probs = m.predict_proba(X_test)[:, 1]
        else:
            try:
                dec = m.decision_function(X_test)
                probs = 1 / (1 + np.exp(-dec))
                if probs.ndim > 1:
                    probs = probs[:, 1]
            except Exception:
                probs = preds
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        try:
            rocauc = roc_auc_score(y_test, probs)
        except Exception:
            rocauc = float('nan')
        results.append({"Model": name, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1, "ROC-AUC": rocauc})
        log.info("Phase3: %s -> F1=%.3f ROC-AUC=%.3f", name, f1, rocauc)
    results_df = pd.DataFrame(results).sort_values(by=["F1", "ROC-AUC"], ascending=False)
    results_csv = RESULTS_DIR / "model_comparison.csv"
    results_df.to_csv(results_csv, index=False)
    log.info("Phase3: Saved model comparison to %s", results_csv)
    try:
        plt.figure(figsize=(8,5))
        plt.bar(results_df['Model'], results_df['F1'])
        plt.title("Model F1-score Comparison")
        plt.ylabel("F1-score")
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "model_comparison_f1.png")
        plt.close()
    except Exception as e:
        log.warning("Could not save comparison plot: %s", e)
    if results_df.empty:
        raise RuntimeError("No models successfully trained in Phase3.")
    best_name = results_df.iloc[0]['Model']
    best_model = trained_models[best_name]
    joblib.dump(best_model, FINAL_MODEL_PATH)
    joblib.dump(vectorizer_obj, FINAL_VECT_PATH)
    log.info("Phase3: Best model: %s (saved to %s)", best_name, FINAL_MODEL_PATH)
    return results_df, best_name, best_model

# -----------------------
# Analysis & plots & HTML report
# -----------------------
def analyze_errors_and_plots(preds_df, manual_feats):
    try:
        for i, nm in enumerate(MANUAL_FEATURE_NAMES):
            preds_df[nm] = manual_feats[:, i]
    except Exception:
        log.debug("Could not attach manual features as columns.")
    metrics = {}
    if 'label' in preds_df.columns:
        y_true = preds_df['label'].astype(int).values
        y_pred = preds_df['prediction'].astype(int).values
        y_prob = preds_df['phishing_probability'].astype(float).values
        metrics['classification_report'] = classification_report(y_true, y_pred, zero_division=0, output_dict=True)
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred).tolist()
        try:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            metrics['roc_auc'] = float(auc(fpr, tpr))
        except Exception:
            metrics['roc_auc'] = None
    plot_files = []
    for feat in ['num_urls', 'upper_ratio', 'digit_ratio', 'num_exclamation', 'num_words', 'avg_word_len']:
        try:
            plt.figure(figsize=(6,4))
            preds_df[feat].hist(bins=20)
            plt.title(f"{feat} distribution")
            plt.xlabel(feat)
            plt.tight_layout()
            pfn = PLOTS_DIR / f"{feat}.png"
            plt.savefig(pfn); plt.close()
            plot_files.append(str(pfn))
        except Exception as e:
            log.warning("Could not plot %s: %s", feat, e)
    if 'label' in preds_df.columns:
        try:
            y_true = preds_df['label'].astype(int).values
            y_prob = preds_df['phishing_probability'].astype(float).values
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_auc = auc(fpr, tpr)
            plt.figure(figsize=(6,5))
            plt.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.3f}")
            plt.plot([0,1],[0,1],'k--', lw=1)
            plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC Curve"); plt.legend()
            roc_path = PLOTS_DIR / "roc.png"
            plt.savefig(roc_path); plt.close()
            plot_files.append(str(roc_path))
        except Exception as e:
            log.warning("Could not plot ROC: %s", e)
        try:
            precision, recall, _ = precision_recall_curve(y_true, y_prob)
            plt.figure(figsize=(6,5))
            plt.plot(recall, precision, lw=2)
            plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall Curve")
            pr_path = PLOTS_DIR / "pr.png"
            plt.savefig(pr_path); plt.close()
            plot_files.append(str(pr_path))
        except Exception as e:
            log.warning("Could not plot PR: %s", e)
    top_words_df = None
    if 'label' in preds_df.columns:
        errs = preds_df[preds_df['label'].astype(int) != preds_df['prediction'].astype(int)]
        if not errs.empty:
            all_words = " ".join(errs['cleaned_text'].fillna('')).split()
            c = Counter(all_words)
            top = c.most_common(200)
            top_words_df = pd.DataFrame(top, columns=['word', 'count'])
            top_words_df.to_csv(RESULTS_DIR / "error_top_words.csv", index=False)
            log.info("Saved top error words to %s", RESULTS_DIR / "error_top_words.csv")
    report_html = "<html><head><meta charset='utf-8'><title>Report</title></head><body>"
    report_html += "<h1>Email Phishing Pipeline Report</h1>"
    if 'classification_report' in metrics:
        report_html += "<h2>Classification Report</h2>"
        report_html += pd.DataFrame(metrics['classification_report']).to_html()
    if 'confusion_matrix' in metrics:
        report_html += "<h2>Confusion Matrix</h2><pre>%s</pre>" % metrics['confusion_matrix']
    if top_words_df is not None:
        report_html += "<h2>Top words in error cases</h2>"
        report_html += top_words_df.head(50).to_html(index=False)
    report_html += "<h2>Plots</h2>"
    for p in plot_files:
        rel = os.path.relpath(p, RESULTS_DIR)
        report_html += f"<div><img src='{rel}' style='max-width:700px;'></div>"
    report_html += "</body></html>"
    with open(RESULTS_DIR / "report_phase_complete.html", "w", encoding="utf-8") as f:
        f.write(report_html)
    log.info("Saved HTML report to %s", RESULTS_DIR / "report_phase_complete.html")
    return metrics, plot_files, top_words_df

# -----------------------
# Main runner
# -----------------------
def main(run_phase3=True, use_smote=False):
    log.info("Starting full pipeline. spaCy=%s, NLTK=%s, XGBoost=%s, SMOTE=%s", HAS_SPACY, HAS_NLTK, HAS_XGB, HAS_SMOTE)
    try:
        df, manual_feats, clf_phase2, tfidf_phase2 = train_phase2_and_save(DATA_PATH)
    except Exception as e:
        log.error("Phase2 training failed: %s", e)
        sys.exit(1)
    try:
        preds_df, manual_feats_score = score_using_model(MODEL_PHASE2_PATH, VECT_PHASE2_PATH, DATA_PATH, RESULTS_DIR / "predictions_phase2.csv", THRESHOLD)
    except Exception as e:
        log.error("Phase2 scoring failed: %s", e); sys.exit(1)
    try:
        metrics2, plots2, top_words2 = analyze_errors_and_plots(preds_df, manual_feats_score)
        log.info("Phase2 analysis done. Plots: %s", plots2)
    except Exception as e:
        log.error("Phase2 analysis failed: %s", e); sys.exit(1)
    if run_phase3:
        log.info("Starting Phase3: model comparison and selection (use_smote=%s)", use_smote)
        try:
            X_text_full = tfidf_phase2.transform(df['cleaned_text'].astype(str))
            y_full = df['label'].astype(int).values
            results_df, best_name, best_model = compare_models_and_save(X_text_full, manual_feats, y_full, tfidf_phase2, use_smote=use_smote)
            log.info("Phase3 results:\\n%s", results_df)
        except Exception as e:
            log.error("Phase3 failed: %s", e)
            results_df = None
    if FINAL_MODEL_PATH.exists() and FINAL_VECT_PATH.exists():
        try:
            preds_final_df, mf_final = score_using_model(FINAL_MODEL_PATH, FINAL_VECT_PATH, DATA_PATH, RESULTS_DIR / "predictions_final.csv", THRESHOLD)
            log.info("Saved final predictions to %s", RESULTS_DIR / "predictions_final.csv")
            analyze_errors_and_plots(preds_final_df, mf_final)
        except Exception as e:
            log.error("Final scoring / analysis failed: %s", e)
    else:
        log.info("Final model not found; skipping final scoring.")
    log.info("Pipeline finished.")

if __name__ == "__main__":
    use_sm = True if HAS_SMOTE else False
    main(run_phase3=True, use_smote=use_sm)
'''

# deployment/email_phishing_api.py (basic Flask API)
files["deployment/email_phishing_api.py"] = '''"""
Simple Flask API for scoring emails.

This file provides a /predict endpoint that accepts JSON payloads:
{
  "subject": "...",
  "body": "..."
}

and returns {"prediction": 0/1, "phishing_probability": float}.
"""

from flask import Flask, request, jsonify
import joblib
import os
import re
from bs4 import BeautifulSoup
from scipy import sparse
import numpy as np

app = Flask(__name__)

# model paths (adjust if needed)
MODEL_PATH = os.path.join("models", "final_email_model.pkl")
VECT_PATH = os.path.join("models", "final_tfidf_vectorizer.pkl")

model = None
vect = None

def load_artifacts():
    global model, vect
    if model is None:
        model = joblib.load(MODEL_PATH)
    if vect is None:
        vect = joblib.load(VECT_PATH)

def clean_text(text):
    text = BeautifulSoup(str(text or ""), "lxml").get_text(separator=" ")
    text = re.sub(r'https?://\\S+|www\\.\\S+', " <URL> ", text)
    text = text.lower()
    text = re.sub(r'[^a-z0-9<> ]+', ' ', text)
    return " ".join(text.split())

def extract_manual_features(text_raw, cleaned_text):
    # minimal features to avoid heavy dependencies here
    num_urls = int(cleaned_text.count('<url>'))
    attachment_flag = 1 if re.search(r'(attached|attachment|invoice|\\.zip|\\.pdf)', str(text_raw), flags=re.I) else 0
    num_words = len(cleaned_text.split())
    return [num_urls, attachment_flag, num_words]

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        subject = data.get("subject", "")
        body = data.get("body", "")
        full = (subject or "") + " " + (body or "")
        cleaned = clean_text(full)
        load_artifacts()
        X_text = vect.transform([cleaned])
        manual = extract_manual_features(body, cleaned)
        X = sparse.hstack([X_text, sparse.csr_matrix([manual])])
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)[:,1][0]
        else:
            proba = float(model.predict(X)[0])
        pred = int(proba >= 0.5)
        return jsonify({"prediction": pred, "phishing_probability": float(proba)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # run local dev server
    app.run(host="0.0.0.0", port=5000, debug=True)
'''

# deployment/email_phishing_ui.py (Streamlit minimal UI)
files["deployment/email_phishing_ui.py"] = '''"""
Streamlit UI for the email phishing classifier.
It calls the local API /predict by default (change endpoint if deployed elsewhere).
"""

import streamlit as st
import requests
import json

API_URL = "http://localhost:5000/predict"

st.title("Email Phishing Classifier - Demo UI")

subject = st.text_input("Subject")
body = st.text_area("Body", height=200)

if st.button("Check email"):
    payload = {"subject": subject, "body": body}
    try:
        res = requests.post(API_URL, json=payload, timeout=5)
        if res.status_code == 200:
            out = res.json()
            ph = out.get("phishing_probability", None)
            pred = out.get("prediction", None)
            st.write("Prediction:", "PHISHING" if pred == 1 else "LEGIT")
            st.write("Phishing probability:", ph)
        else:
            st.error(f"API error: {res.text}")
    except Exception as e:
        st.error(f"Request failed: {e}")
'''

# scripts/compare_models.py (simple wrapper)
files["scripts/compare_models.py"] = '''"""
Simple wrapper to run the model comparison step by importing the pipeline module.
Usage:
    python3 scripts/compare_models.py
"""
import sys
from pathlib import Path
root = Path.cwd()
sys.path.insert(0, str(root / "src"))
from email_phishing_pipeline_complete import train_phase2_and_save, compare_models_and_save

if __name__ == "__main__":
    df, manual_feats, clf, tfidf = train_phase2_and_save(root / "data" / "emails.csv")
    X_text = tfidf.transform(df['cleaned_text'].astype(str))
    y = df['label'].astype(int).values
    results, best_name, best_model = compare_models_and_save(X_text, manual_feats, y, tfidf, use_smote=False)
    print("Comparison results:\\n", results)
'''

# scripts/prepare_data.py (placeholder)
files["scripts/prepare_data.py"] = '''"""
Data preparation helper (placeholder).
Implement parsing of raw mailboxes, headers extraction, etc.
"""
import pandas as pd
print("prepare_data.py placeholder - edit as needed")
'''

# create directories
for d in dirs:
    p = ROOT / d
    if not p.exists():
        p.mkdir(parents=True, exist_ok=True)
        print("Created dir:", p)
    else:
        print("Dir exists:", p)

# write files (do not overwrite existing files)
for rel_path, content in files.items():
    p = ROOT / rel_path
    if p.exists():
        print("Skipped existing file:", p)
        continue
    # ensure parent exists
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(content)
    print("Wrote file:", p)

# make the create_project_structure script executable (optional)
st = os.stat(__file__)
os.chmod(__file__, st.st_mode | stat.S_IXUSR)

print("\\nProject scaffold created. Next steps:")
print("1) Put your data CSV at: data/emails.csv")
print("2) Create and activate a virtualenv; install requirements.txt")
print("3) Run the pipeline: python3 src/email_phishing_pipeline_complete.py")
print("4) Start API: python3 deployment/email_phishing_api.py")
print("5) Run UI: streamlit run deployment/email_phishing_ui.py")
