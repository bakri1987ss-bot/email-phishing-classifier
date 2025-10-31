# train_email_model_from_test.py
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from pathlib import Path

# --- Paths ---
DATA_FILE = "data/test_new_emails_clean.csv"
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

# --- Load data ---
df = pd.read_csv(DATA_FILE)
print("Columns found:", df.columns.tolist())

# Ensure label exists and has more than one class
if "label" not in df.columns:
    raise ValueError("No 'label' column found in CSV!")

if df["label"].nunique() < 2:
    raise ValueError("Need at least 2 classes to train, found only:", df["label"].unique())

# Combine subject and body into one text column
df["text"] = df.get("subject", "").fillna("") + " " + df["body"].fillna("")

# Map labels to 0/1 if they are strings
if df["label"].dtype == object:
    df["label"] = df["label"].str.lower().map(lambda x: 1 if "phish" in x else 0)

X_text = df["text"].tolist()
y = df["label"].values

# --- TF-IDF ---
vectorizer = TfidfVectorizer(
    max_features=1000,  # can adjust
    ngram_range=(1,2),
    stop_words='english'
)
X = vectorizer.fit_transform(X_text)
print("TF-IDF features:", X.shape[1])

# --- Train model ---
model = LogisticRegression(max_iter=1000)
model.fit(X, y)
print("Model trained. Classes:", model.classes_)

# --- Save ---
joblib.dump(model, MODELS_DIR / "final_email_model_new.joblib")
joblib.dump(vectorizer, MODELS_DIR / "final_tfidf_vectorizer_new.joblib")
print("Saved model & vectorizer in 'models/'")
