import os
import shutil
import argparse
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
import json

# ----------------------------------------
# إعداد المسارات
# ----------------------------------------
MODELS_DIR = "models"
OLD_MODELS_DIR = os.path.join(MODELS_DIR, "old_models")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OLD_MODELS_DIR, exist_ok=True)

# ----------------------------------------
# نقل النماذج القديمة
# ----------------------------------------
for f in os.listdir(MODELS_DIR):
    if f.endswith(".joblib") or f.endswith(".pkl") or f.endswith(".json"):
        shutil.move(os.path.join(MODELS_DIR, f), os.path.join(OLD_MODELS_DIR, f))
print(f"✅ Old models moved to: {OLD_MODELS_DIR}")

# ----------------------------------------
# استقبال ملف الإدخال
# ----------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True, help="Path to cleaned CSV file")
args = parser.parse_args()
DATA_FILE = args.input

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(f"❌ Data file not found: {DATA_FILE}")

# ----------------------------------------
# تحميل البيانات
# ----------------------------------------
df = pd.read_csv(DATA_FILE)
print("📊 Columns found:", df.columns.tolist())

if 'subject' not in df.columns or 'body' not in df.columns or 'label' not in df.columns:
    raise ValueError("CSV must contain 'subject', 'body', and 'label' columns.")

# ----------------------------------------
# التحقق من وجود أكثر من فئة
# ----------------------------------------
label_counts = df['label'].value_counts().to_dict()
print("📈 Labels distribution:", label_counts)
if len(label_counts) < 2:
    raise ValueError("❌ Dataset must contain at least 2 classes for training.")

# ----------------------------------------
# إنشاء النص الكامل
# ----------------------------------------
df['text'] = df['subject'].fillna('') + " " + df['body'].fillna('')
texts = df['text'].tolist()
labels = df['label'].astype(int).tolist()

# ----------------------------------------
# استخراج الميزات اليدوية
# ----------------------------------------
class ManualFeatureExtractor:
    def __init__(self):
        self.keywords = [
            "verify", "account", "click", "login", "urgent",
            "update", "confirm", "secure", "password", "payment", "invoice"
        ]

    def transform(self, text):
        t = text.lower()
        return [int(k in t) for k in self.keywords]

    def get_feature_names(self):
        return self.keywords

manual_extractor = ManualFeatureExtractor()
manual_features = [manual_extractor.transform(t) for t in texts]
manual_features_path = os.path.join(MODELS_DIR, "manual_features_complete.json")
with open(manual_features_path, "w") as f:
    json.dump(manual_extractor.get_feature_names(), f, indent=2)
print(f"💾 Manual features file saved to: {manual_features_path}")

# ----------------------------------------
# بناء TF-IDF
# ----------------------------------------
vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
X = vectorizer.fit_transform(texts)
print(f"🔠 TF-IDF vocab size: {len(vectorizer.vocabulary_)}")

# ----------------------------------------
# تدريب النموذج
# ----------------------------------------
model = LogisticRegression(max_iter=500)
model.fit(X, labels)
print("✅ Model trained successfully.")

# ----------------------------------------
# حفظ النماذج
# ----------------------------------------
VEC_FILE = os.path.join(MODELS_DIR, "final_tfidf_vectorizer.joblib")
MODEL_FILE = os.path.join(MODELS_DIR, "final_email_model.joblib")
joblib.dump(vectorizer, VEC_FILE)
joblib.dump(model, MODEL_FILE)
print(f"💾 Vectorizer saved to: {VEC_FILE}")
print(f"💾 Model saved to: {MODEL_FILE}")

# ----------------------------------------
# حفظ قائمة الكلمات المشبوهة (keywords)
# ----------------------------------------
SUSPICIOUS_WORDS = manual_extractor.get_feature_names()
KEYWORD_FILE = os.path.join(MODELS_DIR, "keyword_counts_list.joblib")
joblib.dump(SUSPICIOUS_WORDS, KEYWORD_FILE)
print(f"💾 keyword_counts_list saved to: {KEYWORD_FILE}")

print("\n✅ Training pipeline completed cleanly. Only final model files are present.")
