#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
email_phishing_pipeline_complete.py
Full pipeline (Phase 2 + Phase 3): cleaning, manual features, TF-IDF,
Phase2 baseline training (LogReg), Phase3 model comparison (RF, NB, optionally XGBoost, LightGBM),
analysis (plots, error cases), and saving artifacts.

This updated version:
- preserves the original pipeline functionality
- adds enhanced cleaning (numbers -> <NUM>, URLs -> <URL>, optional stopword removal)
- adds textual-numeric features (length, links, warning-word counts, exclamations)
- adds keyword count features
- integrates these numeric features with TF-IDF and manual features
- supports XGBoost and LightGBM (if installed) and builds a soft-voting Ensemble
- exposes CLI flags to set threshold, input file, skip phase3, enable SMOTE
- saves models, vectorizers, and results
- comments and docstrings in English
"""

import os
import re
import sys
import json
import logging
import argparse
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

# Optional: spaCy
HAS_SPACY = False
try:
    import spacy
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    HAS_SPACY = True
except Exception:
    HAS_SPACY = False

# Optional: NLTK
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

# Optional: XGBoost
HAS_XGB = False
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

# Optional: LightGBM
HAS_LGB = False
try:
    from lightgbm import LGBMClassifier
    HAS_LGB = True
except Exception:
    HAS_LGB = False

# Optional: SMOTE
HAS_SMOTE = False
try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except Exception:
    HAS_SMOTE = False

from bs4 import BeautifulSoup

# Logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("email_pipeline_complete")

# Paths & defaults
ROOT = Path.cwd()
DEFAULT_DATA_PATH = ROOT / "data" / "test_new_emails_clean.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PHASE2_PATH = MODELS_DIR / "email_logreg_complete.joblib"
VECT_PHASE2_PATH = MODELS_DIR / "tfidf_vectorizer_complete.joblib"
MANUAL_FEATURES_PATH = MODELS_DIR / "manual_features_complete.json"

FINAL_MODEL_PATH = MODELS_DIR / "final_email_model.joblib"
FINAL_VECT_PATH = MODELS_DIR / "final_tfidf_vectorizer.joblib"
KEYWORD_LIST_PATH = MODELS_DIR / "keyword_counts_list.joblib"

# Config defaults (override via CLI)
DEFAULT_THRESHOLD = 0.55
ATTACHMENT_WEIGHT = 2.0
TFIDF_MAX_FEATURES = 20000
TFIDF_NGRAM = (1, 2)

MANUAL_FEATURE_NAMES = [
    'num_urls','has_html','num_exclamation','num_words','avg_word_len',
    'attachment_flag','url_has_ip','suspicious_flag','upper_ratio','digit_ratio'
]

SUSPICIOUS_WORDS = [
    'verify','confirm','billing','account','password','urgent','payment','reset','suspend',
    'click here','confirm billing','verify account','account suspended','reactivate','invoice',
    'prize','winner','win','claim','free','limited','offer'
]

# Additional keywords to produce count-features (persisted)
KEYWORD_COUNT_LIST = ['password','reset','win','cash','offer','limited','free','urgent','click','<NUM>','verify','account','suspend','invoice','claim','prize']

# -----------------------
# Cleaning utils (original + enhanced)
# -----------------------
def strip_html(text):
    """Remove HTML tags using BeautifulSoup."""
    return BeautifulSoup(str(text or ""), "lxml").get_text(separator=" ")

def pos_lemmatize_spacy(text):
    """Use spaCy to lemmatize text (if available)."""
    doc = nlp(text)
    toks = []
    for tok in doc:
        if tok.is_space or tok.is_punct:
            continue
        t = tok.lemma_.lower().strip()
        if t:
            toks.append(t)
    return " ".join(toks)

wnl = None
STOP_WORDS = set()
if HAS_NLTK:
    wnl = WordNetLemmatizer()
    STOP_WORDS = set(stopwords.words('english'))

def simple_lemmatize_nltk(text):
    """NLTK-based minimal lemmatization and stopword removal."""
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
    """
    Backwards-compatible cleaning used historically.
    - strip HTML
    - replace URLs with <URL>
    - lowercase and keep letters/numbers/<> and spaces
    - lemmatize (spaCy > NLTK > simple)
    """
    if not isinstance(text, str):
        text = ""
    s = strip_html(text)
    s = re.sub(r'https?://\S+|www\.\S+', " <URL> ", s)
    s = s.lower()
    s = re.sub(r'[^a-z0-9<> ]+', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    if HAS_SPACY:
        return pos_lemmatize_spacy(s)
    elif HAS_NLTK:
        return simple_lemmatize_nltk(s)
    else:
        return " ".join([t for t in s.split() if len(t) > 1])

# Enhanced cleaning: numbers -> <NUM>, urls -> <URL>, optional stopwords removal
if HAS_NLTK:
    ENHANCED_STOP_WORDS = set(stopwords.words('english'))
else:
    ENHANCED_STOP_WORDS = set()

def enhanced_clean_text(text):
    """
    - strip html
    - lowercase
    - replace urls -> <URL>
    - replace numbers -> <NUM>
    - remove punctuation (but keep <URL>, <NUM>)
    - remove stopwords if available
    - collapse whitespace
    """
    if not isinstance(text, str):
        text = ""
    s = strip_html(text)
    s = s.lower()
    s = re.sub(r'https?://\S+|www\.\S+', '<URL>', s)
    s = re.sub(r'\d+', '<NUM>', s)
    # protect token forms
    s = s.replace('<url>', '<<URL>>').replace('<num>', '<<NUM>>')
    s = re.sub(r'[^\w\s<>]', ' ', s)
    s = s.replace('<<URL>>', '<URL>').replace('<<NUM>>', '<NUM>')
    tokens = [tok for tok in s.split() if tok and tok not in ENHANCED_STOP_WORDS]
    s = " ".join(tokens)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

# -----------------------
# Manual & count features
# -----------------------
def extract_manual_features_pair(cleaned_text, raw_text):
    """
    Extract manual security-related features from cleaned_text and raw/raw_text.
    Returned order matches MANUAL_FEATURE_NAMES.
    """
    raw = str(raw_text or "")
    try:
        num_urls = int(cleaned_text.lower().count('<url>'))
    except Exception:
        num_urls = 0
    has_html = int(bool(re.search(r'<[^>]+>', raw)))
    num_exclamation = raw.count('!')
    words = cleaned_text.split()
    num_words = len(words)
    avg_word_len = float(np.mean([len(w) for w in words])) if num_words > 0 else 0.0
    attachment_flag = int(bool(re.search(r'\b(attached|attachment|invoice\.zip|invoice|attachment:|\.zip|\.rar|\.pdf)\b', raw, flags=re.I)))
    url_has_ip = int(bool(re.search(r'https?://\d+\.\d+\.\d+\.\d+', raw)))
    txt_lower = raw.lower()
    suspicious_flag = int(any(w in txt_lower for w in SUSPICIOUS_WORDS))
    letters = [c for c in raw if c.isalpha()]
    upper_ratio = (sum(1 for c in letters if c.isupper()) / len(letters)) if len(letters) > 0 else 0.0
    digits = [c for c in raw if c.isdigit()]
    digit_ratio = (len(digits) / (len(raw) + 1e-9))
    return [num_urls, has_html, num_exclamation, num_words, avg_word_len, attachment_flag, url_has_ip, suspicious_flag, upper_ratio, digit_ratio]

def compute_keyword_counts(text, keywords=KEYWORD_COUNT_LIST):
    """
    Return a list of counts of keywords in the text (text should be cleaned/enhanced).
    """
    if not isinstance(text, str):
        text = ""
    tokens = text.split()
    counts = [tokens.count(k) for k in keywords]
    return counts

# -----------------------
# New textual-numeric features for reducing false positives
# -----------------------
def extract_textual_numeric_features(text):
    """
    Extract numeric/textual features from raw text.
    Returns dict with keys:
      - text_length
      - num_links
      - num_warning_words
      - num_exclamations
    """
    if not isinstance(text, str):
        text = ""
    text_lower = text.lower()
    text_length = len(text)
    # count http(s) and www occurrences
    num_links = len(re.findall(r'https?://|www\.', text_lower))
    # warning words that often appear in phishing or marketing
    warning_words = ['urgent','free','claim','win','verify','password','suspend','reactivate','invoice','prize','limited','offer','click','payment']
    num_warning_words = sum(text_lower.count(w) for w in warning_words)
    num_exclamations = text.count('!')
    return {
        'text_length': text_length,
        'num_links': num_links,
        'num_warning_words': num_warning_words,
        'num_exclamations': num_exclamations
    }

def compute_textual_numeric_matrix(df):
    """
    Given a dataframe with 'text_combined' column, return numpy array (n_samples x 4)
    Order: [text_length, num_links, num_warning_words, num_exclamations]
    """
    rows = []
    for t in df['text_combined'].astype(str):
        f = extract_textual_numeric_features(t)
        rows.append([f['text_length'], f['num_links'], f['num_warning_words'], f['num_exclamations']])
    return np.array(rows, dtype=float)

# -----------------------
# Phase2 training
# -----------------------
def train_phase2_and_save(data_path, tfidf_max_features=TFIDF_MAX_FEATURES, tfidf_ngram=TFIDF_NGRAM, attachment_weight=ATTACHMENT_WEIGHT):
    """
    Train baseline Logistic Regression on the whole dataset and save model + TF-IDF.
    Now includes keyword counts and textual-numeric features.
    """
    log.info("Phase2: Loading data from %s", data_path)
    df = pd.read_csv(data_path)
    if 'subject' not in df.columns: df['subject'] = ''
    if 'body' not in df.columns: df['body'] = ''
    df['text_combined'] = df['subject'].fillna('') + ' ' + df['body'].fillna('')

    log.info("Phase2: Cleaning texts (original + enhanced)...")
    df['cleaned_text'] = df['text_combined'].apply(clean_text)
    df['cleaned_text_enhanced'] = df['text_combined'].apply(enhanced_clean_text)
    # prefer enhanced when available
    df['cleaned_text'] = df['cleaned_text_enhanced'].fillna(df['cleaned_text'])

    log.info("Phase2: Extracting manual features...")
    manual_feats = np.array([extract_manual_features_pair(c, r) for c, r in zip(df['cleaned_text'], df['body'])])

    log.info("Phase2: Computing keyword counts and textual numeric features...")
    keyword_counts = np.array([compute_keyword_counts(t) for t in df['cleaned_text']])
    textual_numeric = compute_textual_numeric_matrix(df)

    # create column names for counts and numeric features for analysis
    count_col_names = [f'count_kw_{k}' for k in KEYWORD_COUNT_LIST]
    for i, col in enumerate(count_col_names):
        df[col] = keyword_counts[:, i]
    df['text_length'] = textual_numeric[:, 0]
    df['num_links'] = textual_numeric[:, 1]
    df['num_warning_words'] = textual_numeric[:, 2]
    df['num_exclamations'] = textual_numeric[:, 3]

    # save manual features list
    with open(MANUAL_FEATURES_PATH, 'w', encoding='utf-8') as f:
        json.dump(MANUAL_FEATURE_NAMES, f, indent=2)
    log.info("Saved manual features list to %s", MANUAL_FEATURES_PATH)

    # TF-IDF fit
    log.info("Phase2: Fitting TF-IDF...")
    tfidf = TfidfVectorizer(max_features=tfidf_max_features, ngram_range=tfidf_ngram, stop_words='english')
    X_text = tfidf.fit_transform(df['cleaned_text'].astype(str))

    # combine TF-IDF, manual features, keyword counts, and textual numeric features
    X = sparse.hstack([X_text, sparse.csr_matrix(manual_feats), sparse.csr_matrix(keyword_counts), sparse.csr_matrix(textual_numeric)])
    log.info("Phase2: Feature matrix shape: %s", X.shape)

    # labels - accept 'spam'/'not_spam' or 1/0
    if 'label' not in df.columns:
        raise ValueError("Dataset must contain 'label' column for supervised training.")
    df['label'] = df['label'].map({'not_spam': 0, 'spam': 1}).fillna(df['label'])
    try:
        y = df['label'].astype(int).values
    except Exception as e:
        raise ValueError("Could not convert 'label' column to integers. Acceptable values: 'spam','not_spam', 1, 0.") from e

    # sample weights: boost attachments
    sample_weights = np.ones(len(y))
    try:
        attach_idx = MANUAL_FEATURE_NAMES.index('attachment_flag')
        sample_weights[manual_feats[:, attach_idx] == 1] = attachment_weight
        log.info("Applied attachment sample weight = %.2f", attachment_weight)
    except Exception as e:
        log.warning("Could not apply attachment sample weight: %s", e)

    # train classifier baseline (Logistic Regression)
    log.info("Phase2: Training LogisticRegression (baseline)...")
    clf = LogisticRegression(max_iter=1000, class_weight='balanced')
    clf.fit(X, y, sample_weight=sample_weights)
    joblib.dump(clf, MODEL_PHASE2_PATH)
    joblib.dump(tfidf, VECT_PHASE2_PATH)
    joblib.dump(KEYWORD_COUNT_LIST, KEYWORD_LIST_PATH)
    log.info("Saved Phase2 model to %s and vectorizer to %s", MODEL_PHASE2_PATH, VECT_PHASE2_PATH)

    try:
        y_pred = clf.predict(X)
        report = classification_report(y, y_pred, zero_division=0)
        log.info("Phase2 training report:\n%s", report)
    except Exception as e:
        log.warning("Could not compute training report: %s", e)

    return df, manual_feats, keyword_counts, textual_numeric, clf, tfidf

# -----------------------
# Scoring helper used by both API/CLI
# -----------------------
def score_using_model(model_path, vect_path, input_path, output_path=RESULTS_DIR / "predictions_phase.csv", threshold=DEFAULT_THRESHOLD):
    """
    Load model & vectorizer, score the input file, apply post-processing rules
    (reply/fwd lowering, attachment boosts), save results CSV and error cases.
    """
    log.info("Scoring: Loading model %s and vectorizer %s", model_path, vect_path)
    clf = joblib.load(model_path)
    tfidf = joblib.load(vect_path)
    # try load keyword list
    try:
        kw_list = joblib.load(KEYWORD_LIST_PATH)
    except Exception:
        kw_list = KEYWORD_COUNT_LIST

    df = pd.read_csv(input_path)
    if 'subject' not in df.columns: df['subject'] = ''
    if 'body' not in df.columns: df['body'] = ''
    df['text_combined'] = df['subject'].fillna('') + ' ' + df['body'].fillna('')

    df['cleaned_text'] = df['text_combined'].apply(clean_text)
    df['cleaned_text_enhanced'] = df['text_combined'].apply(enhanced_clean_text)
    df['cleaned_text'] = df['cleaned_text_enhanced'].fillna(df['cleaned_text'])

    manual_feats = np.array([extract_manual_features_pair(c, r) for c, r in zip(df['cleaned_text'], df['body'])])
    keyword_counts = np.array([compute_keyword_counts(t, keywords=kw_list) for t in df['cleaned_text']])
    textual_numeric = compute_textual_numeric_matrix(df)

    X_text = tfidf.transform(df['cleaned_text'].astype(str))
    X_combined = sparse.hstack([X_text, sparse.csr_matrix(manual_feats), sparse.csr_matrix(keyword_counts), sparse.csr_matrix(textual_numeric)])

    # predict probabilities robustly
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
            probs = preds.astype(float)

    # post-processing reply/fwd heuristics
    def post_reply_fwd(subj, body, p):
        s = (subj or "").lower().strip()
        b = (body or "").lower()
        if s.startswith('re:') or s.startswith('fwd:'):
            if '<url>' not in b and not any(k in b for k in ['invoice','payment','confirm','verify']):
                return max(0.0, p - 0.25)
        return p

    probs_post = np.array([post_reply_fwd(s, b, p) for s, b, p in zip(df['subject'], df['body'], probs)])

    # boosting heuristics
    try:
        att_idx = MANUAL_FEATURE_NAMES.index('attachment_flag')
        ip_idx = MANUAL_FEATURE_NAMES.index('url_has_ip')
        susp_idx = MANUAL_FEATURE_NAMES.index('suspicious_flag')
    except Exception:
        att_idx, ip_idx, susp_idx = 5, 6, 7

      # --- new: whitelist phrases to reduce false positives for common legit templates
    WHITELIST_PHRASES = [
        'invoice correction', 'corrected invoice', 'invoice', 'tax document', 'password reset',
        'password reset request', 'course enrollment', 'meeting notes', 'conference registration',
        'project plan', 'project proposal', 'class schedule', 'appointment reminder'
    ]

    def looks_formal_and_legit(subject, body):
        # heuristic: short subject that contains whitelist phrase OR body contains formal markers
        s = (subject or "").lower()
        b = (body or "").lower()
        # presence of polite words common in legit notifications
        polite = any(w in b for w in ['please', 'kindly', 'thank you', 'attached', 'attached is', 'sincerely'])
        # whitelist phrase present?
        wl = any(p in s or p in b for p in WHITELIST_PHRASES)
        # few links and no suspicious 'click here' pattern
        links = len(re.findall(r'https?://|www\\.', b))
        clicky = 'click here' in b or 'reactivate' in b
        # short subject that starts with usual forms (e.g., 'invoice', 'password')
        short_subj = len(s.split()) <= 6
        return wl and polite and links <= 1 and not clicky and short_subj

       # --- improved deboost + fix indexing bug (use iloc) + skip sensitive boosts for whitelist phrases
    WHITELIST_PHRASES = [
        'invoice correction', 'corrected invoice', 'invoice', 'tax document', 'password reset',
        'password reset request', 'course enrollment', 'meeting notes', 'conference registration',
        'project plan', 'project proposal', 'class schedule', 'appointment reminder'
    ]

    def looks_formal_and_legit(subject, body):
        s = (subject or "").lower()
        b = (body or "").lower()
        polite = any(w in b for w in ['please', 'kindly', 'thank you', 'attached', 'attached is', 'sincerely'])
        wl = any(p in s or p in b for p in WHITELIST_PHRASES)
        links = len(re.findall(r'https?://|www\.', b))
        clicky = ('click here' in b) or ('reactivate' in b) or ('verify' in b and 'click' in b)
        short_subj = len(s.split()) <= 8
        return wl and (polite or short_subj) and links <= 1 and not clicky

    boosted = []
    for i, p in enumerate(probs_post):
        # use positional indexing to match the same row we transformed earlier
        row = df.iloc[i]  # <-- important fix (was df.loc[i] before)
        subj = row['subject'] if 'subject' in row.index else ''
        body = row['body'] if 'body' in row.index else ''

        mf = manual_feats[i]
        attachment_flag = int(mf[att_idx])
        url_has_ip = int(mf[ip_idx])
        suspicious_flag = int(mf[susp_idx])
        num_urls = int(mf[0])

        # base boosts from attachments / ip
        if attachment_flag == 1:
            if suspicious_flag == 1 or url_has_ip == 1 or num_urls > 0:
                p = max(p, 0.70)
            else:
                p = min(1.0, p + 0.15)
        if url_has_ip == 1:
            p = max(p, 0.65)

        # textual numeric heuristics: many links -> push up
        try:
            num_links = int(textual_numeric[i, 1])
            if num_links > 1:
                p = max(p, 0.70)
            elif num_links == 1:
                p = max(p, 0.60)
        except Exception:
            pass

        # If message matches whitelist/formal heuristic -> DEBOOST and SKIP sensitive-word boosting
        try:
            if looks_formal_and_legit(subj, body):
                # reduce probability strongly for formal whitelist templates
                p = min(p, 0.35)
                boosted.append(max(0.0, p))
                continue
        except Exception:
            pass

        # keyword counts boost (sensitive words) -- only applied if NOT whitelist/formal
        try:
            kw_counts = keyword_counts[i]
            extra = 0.0
            # only consider sensitive words not part of whitelist phrases
            for w in ('password','reset','verify'):
                if w in kw_list:
                    idx = kw_list.index(w)
                    extra += 0.03 * min(kw_counts[idx], 5)  # smaller per-word effect
            p = min(1.0, p + extra)
        except Exception:
            pass

        # final clamp and append
        p = max(0.0, min(1.0, p))
        boosted.append(p)

    probs_final = np.array(boosted)



    df['phishing_probability'] = probs_final
    df['prediction'] = (df['phishing_probability'] >= threshold).astype(int)

    df.to_csv(output_path, index=False)
    log.info("Saved scoring output to %s", output_path)

    if 'label' in df.columns:
        # normalize labels
        df['label'] = df['label'].map({'not_spam': 0, 'spam': 1}).fillna(df['label'])
        try:
            df['label'] = df['label'].astype(int)
        except Exception:
            log.warning("Could not coerce 'label' column to integer for error case extraction.")
        errs = df[df['label'].astype(int) != df['prediction'].astype(int)]
        errs_path = RESULTS_DIR / "error_cases_phase.csv"
        errs.to_csv(errs_path, index=False)
        log.info("Saved error cases to %s (count=%d)", errs_path, len(errs))

    return df, manual_feats, keyword_counts, textual_numeric

# -----------------------
# Phase3: compare models and save best
# -----------------------
def compare_models_and_save(X_text_matrix, manual_feats_matrix, keyword_counts_matrix, textual_numeric_matrix, y_array, vectorizer_obj, use_smote=False, random_state=42):
    """
    Compare models (LogisticRegression, RandomForest, MultinomialNB, optional XGBoost, LightGBM).
    Optionally apply SMOTE on training set. Saves results CSV and best model.
    Also attempts to build a soft-voting Ensemble from trained models.
    """
    log.info("Phase3: Preparing feature matrix for model comparison...")
    X_full = sparse.hstack([X_text_matrix, sparse.csr_matrix(manual_feats_matrix), sparse.csr_matrix(keyword_counts_matrix), sparse.csr_matrix(textual_numeric_matrix)])
    X_train, X_test, y_train, y_test = train_test_split(X_full, y_array, test_size=0.25, random_state=random_state, stratify=y_array)

    # SMOTE (optional)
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

    # model definitions
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight='balanced'),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=random_state),
        "Naive Bayes": MultinomialNB()
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(eval_metric="logloss", use_label_encoder=False, random_state=random_state)
    if HAS_LGB:
        models["LightGBM"] = LGBMClassifier(random_state=random_state)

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
                probs = preds.astype(float)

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

    # Optionally build a soft-voting ensemble from trained models (if >=2 models trained)
    try:
        from sklearn.ensemble import VotingClassifier
        if len(trained_models) >= 2:
            ensemble_estimators = [(name, m) for name, m in trained_models.items()]
            vote = VotingClassifier(estimators=ensemble_estimators, voting='soft')
            log.info("Phase3: Training soft-voting ensemble on training data...")
            vote.fit(X_train, y_train)
            preds = vote.predict(X_test)
            probs = vote.predict_proba(X_test)[:, 1]
            acc = accuracy_score(y_test, preds)
            prec = precision_score(y_test, preds, zero_division=0)
            rec = recall_score(y_test, preds, zero_division=0)
            f1 = f1_score(y_test, preds, zero_division=0)
            rocauc = roc_auc_score(y_test, probs)
            results.append({"Model": "Ensemble (soft vote)", "Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1, "ROC-AUC": rocauc})
            trained_models["Ensemble"] = vote
            log.info("Phase3: Ensemble (soft vote) -> F1=%.3f ROC-AUC=%.3f", f1, rocauc)
    except Exception as e:
        log.warning("Could not build ensemble: %s", e)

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
        raise RuntimeError("No models trained successfully in Phase3.")

    best_name = results_df.iloc[0]['Model']
    best_model = trained_models[best_name]

    # save best model and vectorizer
    joblib.dump(best_model, FINAL_MODEL_PATH)
    joblib.dump(vectorizer_obj, FINAL_VECT_PATH)
    log.info("Phase3: Best model: %s (saved to %s)", best_name, FINAL_MODEL_PATH)

    return results_df, best_name, best_model

# -----------------------
# Analysis & reporting
# -----------------------
def analyze_errors_and_plots(preds_df, manual_feats):
    """Create plots, compute metrics, save an HTML report and top error words."""
    try:
        for i, nm in enumerate(MANUAL_FEATURE_NAMES):
            preds_df[nm] = manual_feats[:, i]
    except Exception:
        log.debug("Could not attach manual features as columns.")

    metrics = {}
    if 'label' in preds_df.columns:
        preds_df['label'] = preds_df['label'].map({'not_spam': 0, 'spam': 1}).fillna(preds_df['label'])
        try:
            preds_df['label'] = preds_df['label'].astype(int)
        except Exception:
            log.warning("Could not coerce 'label' to int for metrics calculation.")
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
    for feat in ['num_urls', 'upper_ratio', 'digit_ratio', 'num_exclamation', 'num_words', 'avg_word_len', 'num_links', 'num_warning_words', 'text_length']:
        try:
            plt.figure(figsize=(6,4))
            preds_df[feat].hist(bins=20)
            plt.title(f"{feat} distribution")
            plt.xlabel(feat)
            plt.tight_layout()
            pfn = PLOTS_DIR / f"{feat}.png"
            plt.savefig(pfn); plt.close(); plot_files.append(str(pfn))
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
            plt.savefig(roc_path); plt.close(); plot_files.append(str(roc_path))
        except Exception as e:
            log.warning("Could not plot ROC: %s", e)
        try:
            precision, recall, _ = precision_recall_curve(y_true, y_prob)
            plt.figure(figsize=(6,5))
            plt.plot(recall, precision, lw=2)
            plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall Curve")
            pr_path = PLOTS_DIR / "pr.png"
            plt.savefig(pr_path); plt.close(); plot_files.append(str(pr_path))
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

    # HTML report
    report_html = "<html><head><meta charset='utf-8'><title>Phase Report</title></head><body>"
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
def main(input_file=None, run_phase3=True, use_smote=False, threshold=DEFAULT_THRESHOLD):
    log.info("Starting full pipeline. spaCy=%s, NLTK=%s, XGBoost=%s, LightGBM=%s, SMOTE=%s", HAS_SPACY, HAS_NLTK, HAS_XGB, HAS_LGB, HAS_SMOTE)
    data_path = Path(input_file) if input_file else DEFAULT_DATA_PATH

    try:
        df, manual_feats, keyword_counts, textual_numeric, clf_phase2, tfidf_phase2 = train_phase2_and_save(data_path)
    except Exception as e:
        log.error("Phase2 training failed: %s", e); sys.exit(1)

    try:
        preds_df, manual_feats_score, keyword_counts_score, textual_numeric_score = score_using_model(MODEL_PHASE2_PATH, VECT_PHASE2_PATH, data_path, RESULTS_DIR / "predictions_phase2.csv", threshold)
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
            y_full = df['label'].map({'not_spam': 0, 'spam': 1}).fillna(df['label']).astype(int).values
            results_df, best_name, best_model = compare_models_and_save(X_text_full, manual_feats, keyword_counts, textual_numeric, y_full, tfidf_phase2, use_smote=use_smote)
            log.info("Phase3 results:\n%s", results_df)
        except Exception as e:
            log.error("Phase3 failed: %s", e)
            results_df = None

    if FINAL_MODEL_PATH.exists() and FINAL_VECT_PATH.exists():
        try:
            preds_final_df, mf_final, kw_final, tn_final = score_using_model(FINAL_MODEL_PATH, FINAL_VECT_PATH, data_path, RESULTS_DIR / "predictions_final.csv", threshold)
            log.info("Saved final predictions to %s", RESULTS_DIR / "predictions_final.csv")
            analyze_errors_and_plots(preds_final_df, mf_final)
        except Exception as e:
            log.error("Final scoring / analysis failed: %s", e)
    else:
        log.info("Final model not found; skipping final scoring.")

    log.info("Pipeline finished.")

# -----------------------
# CLI
# -----------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Full email phishing pipeline (Phase2 + Phase3)")
    parser.add_argument("--input", "-i", help="Path to input CSV file (default: data/test_new_emails_clean.csv)", default=None)
    parser.add_argument("--no-phase3", action="store_true", help="Skip Phase3 model comparison")
    parser.add_argument("--use-smote", action="store_true", help="Use SMOTE in Phase3 if imblearn available")
    parser.add_argument("--threshold", "-t", type=float, default=DEFAULT_THRESHOLD, help=f"Classification threshold (default: {DEFAULT_THRESHOLD})")
    args = parser.parse_args()

    use_sm = args.use_smote and HAS_SMOTE
    run_p3 = not args.no_phase3

    main(input_file=args.input, run_phase3=run_p3, use_smote=use_sm, threshold=args.threshold)
