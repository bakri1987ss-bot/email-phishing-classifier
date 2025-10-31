from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Optional
import joblib
import os
import io
import pandas as pd
import numpy as np
import traceback

app = FastAPI(title="Email Phishing Detection API (Fixed)")

# --- تحميل النموذج والمتجه والكلمات اليدوية ---
MODEL_PATH = "models/final_email_model.joblib"
VECT_PATH = "models/final_tfidf_vectorizer.joblib"
KEYWORD_PATH = "models/keyword_counts_list.joblib"

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECT_PATH)
manual_extractor = joblib.load(KEYWORD_PATH)

# 🧠 إصلاح تلقائي إذا كان مجرد قائمة كلمات
if isinstance(manual_extractor, list):
    class ManualFeatureExtractor:
        def __init__(self, keywords):
            self.keywords = keywords
        def transform(self, text):
            t = text.lower()
            return [int(k in t) for k in self.keywords]
        def get_feature_names(self):
            return self.keywords

    manual_extractor = ManualFeatureExtractor(manual_extractor)

print("✅ Model, vectorizer, and manual features loaded.")

# --- Heuristic fallback (للموثوقية) ---
SUSPICIOUS_WORDS = manual_extractor if isinstance(manual_extractor, list) else manual_extractor.keywords
def heuristic_score(text: str) -> float:
    if not text:
        return 0.0
    t = text.lower()
    links = len([w for w in ["http://", "https://", "www."] if w in t])
    sus = sum(1 for w in SUSPICIOUS_WORDS if w in t)
    excls = t.count("!")
    return min(links*0.28 + sus*0.18 + min(excls,3)*0.04, 1.0)

def safe_vectorize_and_predict_prob(texts: List[str]) -> List[float]:
    try:
        X_tfidf = vectorizer.transform(texts)
        X_manual = np.array([manual_extractor.transform(t) for t in texts])
        X_combined = np.hstack([X_tfidf.toarray(), X_manual])
        probs = model.predict_proba(X_combined)[:, 1]
        return [float(p) for p in probs]
    except Exception:
        print("Prediction failed, using heuristic fallback.")
        traceback.print_exc()
        return [heuristic_score(t) for t in texts]

# --- Pydantic models ---
class EmailRequest(BaseModel):
    subject: Optional[str] = ""
    body: str

class EmailItem(BaseModel):
    subject: Optional[str] = ""
    body: str

# --- Endpoints ---
@app.post("/predict")
def predict_email(request: EmailRequest):
    combined = (request.subject or "") + " " + (request.body or "")
    prob = float(safe_vectorize_and_predict_prob([combined])[0])
    label = "Phishing" if prob >= 0.5 else "Legitimate"
    return {"result": {"label": label, "probability": round(prob, 6)}}

@app.post("/predict_batch_json")
def predict_batch_json(items: List[EmailItem]):
    combined = [(it.subject or "") + " " + (it.body or "") for it in items]
    CHUNK = 512
    probs = []
    for i in range(0, len(combined), CHUNK):
        probs.extend(safe_vectorize_and_predict_prob(combined[i:i+CHUNK]))
    results = [{"label": "Phishing" if p >= 0.5 else "Legitimate", "probability": round(float(p),6)} for p in probs]
    return {"results": results, "count": len(results)}

@app.get("/health")
def health_check():
    return {"status":"ok","model_loaded":True,"vectorizer_loaded":True}
