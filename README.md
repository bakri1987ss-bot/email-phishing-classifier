# 📧 Email Phishing Classifier

A complete end-to-end **Machine Learning project** for detecting **phishing emails**, built with **Python, scikit-learn, FastAPI**, and an interactive **Streamlit UI**.

---

## 🚀 Overview

This project automatically detects whether an email is **Phishing** or **Legitimate** using a combination of **TF-IDF vectorization**, **manual keyword features**, and a **Logistic Regression model**.

It provides:
1. 🧩 A **training pipeline** to build and retrain models  
2. ⚙️ A **FastAPI-based REST API** for model serving  
3. 💻 A **Streamlit web interface** for interactive testing  
4. 🧮 Batch processing and evaluation utilities  

---

## 🧰 Tech Stack

| Component | Description |
|------------|-------------|
| **Python 3.12** | Main programming language |
| **scikit-learn** | Core ML framework |
| **pandas, numpy** | Data preprocessing and numerical analysis |
| **FastAPI + Uvicorn** | Backend API for predictions |
| **Streamlit** | Web-based UI for user interaction |
| **NLTK, BeautifulSoup4** | Text cleaning and preprocessing |
| **Joblib** | Model and vectorizer persistence |
| **XGBoost (optional)** | Optional model for experimentation |
| **imbalanced-learn** | For SMOTE and data balancing |

---

## 🧱 Project Structure

email-phishing-classifier/
├── email_phishing_pipeline_complete.py 
├── data/ # Training and test datasets
│ └── test_new_emails_clean.csv
│
├── models/ # Saved models and vectorizers
│ ├── final_email_model.joblib
│ ├── final_tfidf_vectorizer.joblib
│ ├── manual_features_complete.json
│ └── keyword_counts_list.joblib
│
├── scripts/
│ └── train_email_model_full.py # Training script
│
├── deployment/
│ └── email_phishing_api.py # FastAPI-based prediction service
│ └── email_phishing_ui.py # Streamlit web interface
│
├── requirements.txt
└── README.md

---

## 🧪 Model Training

The model is trained using a CSV dataset with the following columns:

| subject | body | label |
|----------|-------|--------|
| ... | ... | 0 or 1 |

- **Label 0 → Legitimate**
- **Label 1 → Phishing**

### Example Command:
```bash
python3 scripts/train_email_model_full.py --input data/test_new_emails_clean.csv
After training, the following files are automatically saved in the models/ folder:

final_email_model.joblib

final_tfidf_vectorizer.joblib

manual_features_complete.json

keyword_counts_list.joblib

🌐 Running the FastAPI Server

Launch the REST API server locally on port 8000:
uvicorn deployment.email_phishing_api:app --reload --port 8000

Example Requests
Single Email
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"subject": "Urgent: Verify your account now!", "body": "Click the link to confirm..."}'

Batch of Emails
curl -X POST "http://127.0.0.1:8000/predict_batch_json" \
  -H "Content-Type: application/json" \
  -d '[{"subject": "Update billing", "body": "Please verify account info"}, {"subject": "Welcome", "body": "Thank you for joining"}]'


💻 Streamlit User Interface

The Streamlit app provides a simple web interface to test emails manually and visualize predictions.

Run the UI:
streamlit run deployment/email_phishing_ui.py --server.address 0.0.0.0
Once running, open your browser and go to:
http://localhost:8501

Example Output
| Subject                          | Probability | Label          |
| -------------------------------- | ----------- | -------------- |
| Urgent: Verify your account now! | 0.87        | **Phishing**   |
| Welcome to our service           | 0.22        | **Legitimate** |

⚙️ Installation & Setup
Step 1: Create and activate a virtual environment
python3 -m venv sec-env
source sec-env/bin/activate

Step 2: Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

🧠 Troubleshooting
⚠️ Warning: “feature matrix columns mismatch”

If you see:
Warning: feature matrix columns 232 != model expects 207

→ This means the TF-IDF vocabulary used during training differs from the one used in deployment.

Fix:
Delete all old model files in /models/
Retrain using the latest dataset
Ensure the same preprocessing code is used in both training and API

🔧 Heuristic Fallback Mode
If the model or vectorizer fails to load, the API automatically switches to a keyword-based heuristic detector, ensuring the system remains functional (though with lower accuracy).

📈 Model Features
| Feature Type             | Description                                                                         |
| ------------------------ | ----------------------------------------------------------------------------------- |
| **TF-IDF**               | Weighted word importance across training corpus                                     |
| **Manual Keywords**      | Presence of suspicious terms such as “verify”, “urgent”, “password”, “update”, etc. |
| **Hybrid Vectorization** | Combines text embeddings and handcrafted signals                                    |
| **Probabilistic Output** | Returns phishing likelihood (0.0–1.0)                                               |

🧮 Evaluation Example
| Metric    | Value |
| --------- | ----- |
| Accuracy  | 0.94  |
| Precision | 0.91  |
| Recall    | 0.96  |
| F1-score  | 0.93  |


📦 Deployment Options

Local Deployment: Run via FastAPI + Streamlit as described above.
Docker (optional): You can easily containerize this project if needed.
Cloud Deployment: Deploy to platforms like Render, HuggingFace Spaces, or AWS Lambda.

🏗️ Future Improvements

Use BERT-based embeddings for better contextual understanding
Add URL analysis and header inspection
Build a dashboard for monitoring real-time phishing detection statistics

📄 License

This project is created for educational and demonstration purposes.
© 2025 Bakri. All rights reserved.

