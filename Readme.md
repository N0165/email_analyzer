# 🛡️ Spam & Phishing Email Classifier (NLP-Based)

An NLP-powered spam and phishing detection system that analyzes email content, urgency language, suspicious links, and sender spoofing signals to classify emails as **Spam** or **Legitimate (Ham)** — with a live web dashboard for real-time testing.

Built using the **Enron-Spam dataset**, TF-IDF vectorization, and a Naive Bayes classifier, combined with rule-based phishing heuristics.

---

## 🚀 Features

- **Core NLP Text Classifier** — TF-IDF + Multinomial Naive Bayes, trained on 33,716 real emails (98.4% accuracy)
- **Urgency Keyword Detection** — flags manipulative/pressure language ("act now", "verify your account", "suspended")
- **Suspicious Link Analyzer** — detects IP-based links, URL shorteners, typosquatted domains, excessive subdomains, and `@` tricks
- **Sender Spoofing Detector** — flags mismatched display names vs domains, brand impersonation, and suspicious TLDs
- **Interactive Web Dashboard** — paste an email, get an instant verdict with explanations
- **Explainable Output** — every prediction comes with human-readable reasons, not just a label

---

## 🧱 Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| ML / NLP | scikit-learn (TF-IDF, Naive Bayes) |
| Backend | Flask |
| Frontend | HTML, CSS, vanilla JavaScript |
| Data handling | pandas, NumPy |
| Model persistence | joblib |
| Dataset | Enron-Spam Dataset (33,716 labeled emails) |

---

## 📁 Project Structure

```
NLP Email/
├── Data/
│   └── enron_spam_data.csv     # Training dataset
├── main.py                     # Training pipeline (data → model)
├── utils.py                    # Shared NLP + rule-based functions
├── app.py                      # Flask web server
├── spam_model.pkl              # Trained Naive Bayes model
├── vectorizer.pkl              # Fitted TF-IDF vectorizer
└── templates/
    └── index.html              # Dashboard UI
```

---

## ⚙️ Setup & Installation

```bash
# 1. Clone / open the project folder
cd "NLP Email"

# 2. Install dependencies
pip install pandas numpy scikit-learn nltk flask joblib

# 3. Train the model (only needed once, or after changing the dataset)
python main.py

# 4. Run the web app
python app.py

# 5. Open your browser
http://127.0.0.1:5000
```

---

## 🧠 How It Works

1. **Text Preprocessing** — email subject + body are lowercased, cleaned of HTML/punctuation, and normalized.
2. **Feature Extraction** — cleaned text is converted into TF-IDF vectors (top 5,000 informative words).
3. **Classification** — a Multinomial Naive Bayes model predicts spam probability from the vector.
4. **Rule-Based Enrichment** — urgency keywords, suspicious links, and sender spoofing are analyzed independently and layered on top as explainability signals.
5. **Verdict + Explanation** — the dashboard shows the prediction, spam probability, and the specific reasons behind the flag.

---

## 📊 Model Performance

| Metric | Score |
|---|---|
| Accuracy | 98.4% |
| Precision (Spam) | 0.98 |
| Recall (Spam) | 0.99 |
| F1-Score | 0.98 |

Trained/tested on an 80/20 stratified split of 33,716 emails (17,171 spam / 16,545 ham).

---

## 🔮 Future Scope

- Deep learning models (LSTM / BERT) for context-aware classification
- Real email inbox integration (Gmail/Outlook API) for live scanning
- Browser extension for real-time phishing alerts
- Expanded brand database and dynamic domain-reputation lookups
- User accounts with classification history and analytics

---

## 👤 Team RLBRK

Built as an academic NLP project demonstrating spam/phishing detection using classical machine learning and rule-based heuristics.

## 📄 License

For academic/educational use.