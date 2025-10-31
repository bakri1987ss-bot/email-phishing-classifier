# deployment/email_phishing_ui.py
"""
Streamlit UI for the phishing detector (enhanced).

Improvements:
- Supports batch POST to API endpoint /predict_batch_json for CSV uploads.
- Falls back to single-row POST to /predict if batch endpoint not available.
- Final fallback to a local heuristic when API fails.
- Chunking for large CSVs (configurable batch_size).
- Progress bar and robust error handling.
- Shows manual features, table preview, and CSV download.
- All network calls use configurable timeouts.
"""

import streamlit as st
import pandas as pd
import requests
import re
import io
from typing import Tuple, List, Dict

st.set_page_config(page_title="Phishing Detector (CSV + Single) — Enhanced", layout="wide")

# Default API endpoint (change here if your API is on another host/port)
API_URL = "http://127.0.0.1:8000/predict"  # single-item endpoint
# UI will auto-derive batch endpoint as API_URL_BASE + /predict_batch_json
BATCH_ENDPOINT_SUFFIX = "/predict_batch_json"

# Words used by local heuristic/features
SUSPICIOUS_WORDS = [
    "verify", "account", "password", "click", "login", "urgent",
    "bank", "confirm", "update", "ssn", "secure", "immediately",
    "invoice", "payment", "billing", "suspend", "verify-account", "reactivate", "prize"
]

# ---------- Utilities ----------
def extract_manual_features(text: str) -> dict:
    """Extract simple, interpretable features from text."""
    t = text or ""
    num_links = len(re.findall(r"https?://|www\.", t))
    suspicious_hits = [w for w in SUSPICIOUS_WORDS if w in t.lower()]
    num_suspicious = len(suspicious_hits)
    letters = re.findall(r"[A-Za-z]", t)
    uppercase = sum(1 for c in letters if c.isupper())
    uppercase_ratio = (uppercase / len(letters)) if letters else 0.0
    exclamations = t.count("!")
    emails = len(re.findall(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", t))
    length = len(t)
    return {
        "num_links": num_links,
        "num_suspicious_words": num_suspicious,
        "suspicious_words_list": ", ".join(suspicious_hits),
        "uppercase_ratio": round(uppercase_ratio, 3),
        "exclamations": exclamations,
        "emails_mentioned": emails,
        "length": length
    }

def heuristic_prob(text: str) -> float:
    """Local heuristic probability (fast fallback)."""
    t = (text or "").lower()
    links = len(re.findall(r"https?://|www\.", t))
    sus = sum(word in t for word in SUSPICIOUS_WORDS)
    score = min(links * 0.35 + sus * 0.25, 1.0)
    return round(score, 3)

# Note: the above heuristic is intentionally simple — API model is preferred.

# ---------- API call helpers ----------
def call_api_single(api_url: str, subject: str, body: str, timeout: float = 6.0) -> Tuple[str, float]:
    """
    Call single-item API (/predict). Returns (label, probability) or (None, None) on failure.
    """
    payload = {"subject": subject or "", "body": body or ""}
    try:
        resp = requests.post(api_url, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        # Support either {"result": {"label":..., "probability":...}} or {"label":..., "probability":...}
        if isinstance(data, dict) and "result" in data and isinstance(data["result"], dict):
            res = data["result"]
            return res.get("label"), float(res.get("probability"))
        else:
            # try top-level
            return data.get("label"), float(data.get("probability"))
    except Exception:
        return None, None

def call_api_batch(api_url_batch: str, items: List[Dict[str, str]], threshold: float = 0.5, timeout: float = 20.0) -> List[Dict]:
    """
    Call batch API endpoint. Expects payload:
      {"items": [{"subject":"", "body":""}, ...], "threshold": 0.5}
    Returns list of results in same order: [{"label": "...", "probability": 0.123}, ...]
    On failure, raises exception to allow caller to fallback.
    """
    payload = {"items": items, "threshold": threshold}
    resp = requests.post(api_url_batch, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    # Expect {"results": [...]} or {"items": [...results...]} or {"result": [...]} — try to be flexible
    if isinstance(data, dict):
        for key in ("results", "items", "result"):
            if key in data and isinstance(data[key], list):
                return data[key]
    # If API returns a plain list
    if isinstance(data, list):
        return data
    # Unexpected format
    raise ValueError("Unexpected batch API response format")

# ---------- Streamlit UI ----------
st.title("🔍 Email Phishing Detector — CSV & Single (Batch-enabled UI)")
st.write("Upload a CSV (columns: `subject`, `body`) or paste a message. Uses API batch endpoint when available for much faster CSV processing.")

left, right = st.columns([2, 1])

with right:
    st.header("Settings")
    use_api = st.checkbox("Use API (fallback to local heuristic if API not available)", value=True)
    api_input = st.text_input("API base URL (single predict endpoint)", API_URL)
    if api_input.strip():
        API_URL = api_input.strip()
    batch_size = st.number_input("Batch size (for CSV -> batch requests)", min_value=10, max_value=2000, value=200, step=10)
    timeout_single = st.number_input("Timeout seconds (single request)", min_value=1.0, max_value=60.0, value=6.0, step=0.5)
    timeout_batch = st.number_input("Timeout seconds (batch request)", min_value=5.0, max_value=300.0, value=20.0, step=1.0)
    threshold = st.slider("Classification threshold (Phishing if >=)", 0.0, 1.0, 0.5, 0.01)
    force_single_calls = st.checkbox("Force per-row single API calls (disable batch attempt)", value=False)
    show_debug = st.checkbox("Show debug info / API failures", value=False)

with left:
    uploaded = st.file_uploader("Upload CSV file to analyze (supports 'subject' & 'body')", type=["csv"])
    st.markdown("**Or analyze a single message manually**")
    subj_manual = st.text_input("Subject (manual)")
    body_manual = st.text_area("Body (manual)", height=180)
    analyze_manual = st.button("Analyze single message")

# Manual single analysis
if analyze_manual:
    st.subheader("Manual message analysis")
    combined_text = ((subj_manual or "") + " " + (body_manual or "")).strip()
    label, prob = (None, None)
    if use_api:
        # try API single
        label, prob = call_api_single(API_URL, subj_manual, body_manual, timeout=timeout_single)
        if label is None:
            if show_debug:
                st.warning("Single API call failed — using local heuristic.")
    if label is None:
        prob = heuristic_prob(combined_text)
        label = "Phishing" if prob >= threshold else "Legitimate"

    st.write(f"**Result:** {'⚠️ Phishing' if label == 'Phishing' else '✅ Legitimate'} — probability {prob:.2f}")
    feats = extract_manual_features(combined_text)
    c1, c2, c3 = st.columns(3)
    c1.metric("Links", feats["num_links"])
    c2.metric("Suspicious words", feats["num_suspicious_words"])
    c3.metric("Uppercase ratio", f"{feats['uppercase_ratio']:.2f}", delta=f"{feats['exclamations']} !")
    st.write("🔎 Suspicious words:", feats["suspicious_words_list"] or "None")
    st.write("📧 Emails mentioned:", feats["emails_mentioned"])
    st.write("✂️ Message length:", feats["length"])

st.markdown("---")

# CSV processing
if uploaded:
    st.subheader("CSV processing results")
    try:
        df = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Failed to read CSV: {e}")
        st.stop()

    # Determine subject/body columns automatically
    cols_lower = [c.lower() for c in df.columns]
    if "subject" in cols_lower and "body" in cols_lower:
        subj_col = df.columns[cols_lower.index("subject")]
        body_col = df.columns[cols_lower.index("body")]
    else:
        # fallback: first textual column becomes body, optionally second becomes subject
        text_candidates = [c for c in df.columns if df[c].dtype == object]
        if len(text_candidates) == 0:
            st.error("No text column found in CSV. Please include a textual column.")
            st.stop()
        if len(text_candidates) == 1:
            subj_col = None
            body_col = text_candidates[0]
        else:
            subj_col = text_candidates[1] if len(text_candidates) > 1 else None
            body_col = text_candidates[0]

    st.write(f"Using columns — subject: `{subj_col}` , body: `{body_col}`")
    total = len(df)
    st.write(f"Rows in uploaded CSV: {total}")

    results = []
    progress_bar = st.progress(0)
    status_text = st.empty()

    api_used_batch = False
    api_used_single = False
    failed_batch = False

    # Build batch endpoint from API_URL base
    base = API_URL.rstrip('/')
    api_url_batch = base + BATCH_ENDPOINT_SUFFIX

    # Prepare items list
    items_all = []
    for _, row in df.iterrows():
        subject = str(row[subj_col]) if subj_col else ""
        body = str(row[body_col]) if body_col else ""
        items_all.append({"subject": subject, "body": body})

    # Try batch if enabled and not forced to single
    if use_api and (not force_single_calls):
        try:
            status_text.text("Attempting batch API call...")
            # chunking to avoid too-large payloads
            chunk_size = int(batch_size) if batch_size > 0 else 200
            results_accum = []
            for start in range(0, total, chunk_size):
                end = min(start + chunk_size, total)
                subset = items_all[start:end]
                # call batch endpoint with timeout
                try:
                    batch_results = call_api_batch(api_url_batch, subset, threshold=threshold, timeout=timeout_batch)
                    # batch_results expected to be list of dicts with label/probability
                    if not isinstance(batch_results, list) or len(batch_results) != len(subset):
                        raise ValueError("Batch API returned unexpected shape/length")
                    results_accum.extend(batch_results)
                except Exception as e:
                    # If any chunk fails, abort batch strategy and fallback to single
                    failed_batch = True
                    if show_debug:
                        st.warning(f"Batch chunk failed: {e}")
                    break
                # update progress partial (reflect overall progress)
                progress_bar.progress(min(1.0, end / total))
            if not failed_batch:
                api_used_batch = True
                # use results_accum as final
                results_list = results_accum
        except Exception as e:
            failed_batch = True
            if show_debug:
                st.warning(f"Batch API attempt failed: {e}")

    # If batch failed or not used, try per-row single calls to /predict
    if use_api and (not api_used_batch):
        status_text.text("Using per-row single API calls (this is slower)...")
        results_list = []
        for i, it in enumerate(items_all):
            label, prob = call_api_single(API_URL, it.get("subject", ""), it.get("body", ""), timeout=timeout_single)
            if label is None:
                # API failed for this row; mark None to later fall back to heuristic
                results_list.append({"label": None, "probability": None})
            else:
                results_list.append({"label": label, "probability": prob})
            if total > 0:
                progress_bar.progress(min(1.0, (i+1) / total))
        api_used_single = True

    # Final fallback: if API not used or returned None for some rows -> use heuristic locally
    final_results = []
    for i, (row_item, res) in enumerate(zip(items_all, results_list if (use_api and (api_used_batch or api_used_single) and not failed_batch) else [None]*total)):
        subj = row_item.get("subject", "")
        body = row_item.get("body", "")
        combined = (subj or "") + " " + (body or "")
        if use_api and not failed_batch and (api_used_batch or api_used_single):
            # use res - but may be None
            if res is None or res.get("label") is None:
                prob = heuristic_prob(combined)
                label_str = "Phishing" if prob >= threshold else "Legitimate"
            else:
                # accept both {"label":..., "probability":...} or {"pred_label":..., "pred_prob":...}
                prob = float(res.get("probability") or res.get("pred_prob") or 0.0)
                label_str = res.get("label") or res.get("pred_label") or ("Phishing" if prob >= threshold else "Legitimate")
        else:
            # API not used / failed: use local heuristic
            prob = heuristic_prob(combined)
            label_str = "Phishing" if prob >= threshold else "Legitimate"

        feats = extract_manual_features(combined)
        final_results.append({
            "subject": subj,
            "body": body,
            "pred_label": label_str,
            "pred_prob": prob,
            **feats
        })
        # update progress (in case batch path skipped earlier)
        if not (api_used_batch and not failed_batch):
            progress_bar.progress(min(1.0, (i+1) / total))

    progress_bar.empty()
    status_text.empty()

    out_df = pd.DataFrame(final_results)
    st.markdown("### Summary")
    counts = out_df["pred_label"].value_counts().to_dict()
    st.write(counts)
    st.dataframe(out_df.head(200))

    # debug info about which path was used
    info_lines = []
    if use_api:
        if api_used_batch and not failed_batch:
            info_lines.append(f"Used batch API endpoint: {api_url_batch}")
        elif api_used_single:
            info_lines.append(f"Used single-item API endpoint: {API_URL}")
        else:
            info_lines.append("API was enabled but both batch and single calls failed; used local heuristic.")
    else:
        info_lines.append("API disabled — used local heuristic.")
    if show_debug:
        st.info("\n".join(info_lines))

    # Download results CSV
    csv_bytes = out_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download results CSV", data=csv_bytes, file_name="results_from_streamlit.csv", mime="text/csv")

    # Optional simple probability distribution chart (Altair if available)
    try:
        import altair as alt
        chart = alt.Chart(out_df).mark_bar().encode(
            alt.X("pred_prob:Q", bin=alt.Bin(maxbins=20), title="Probability (binned)"),
            y='count()'
        ).properties(width=600, height=250, title="Distribution of predicted probabilities")
        st.altair_chart(chart)
    except Exception:
        pass

st.markdown("---")
st.caption("Note: Batch endpoint improves CSV throughput. If your API does not implement /predict_batch_json, the UI will fallback to per-row calls or a local heuristic.")
