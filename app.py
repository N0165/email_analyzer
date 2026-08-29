from flask import Flask, render_template, request, jsonify
import joblib
from utils import clean_text, urgency_score, extract_urls, suspicious_link_score, spoof_score

app = Flask(__name__)

model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

def predict_email(subject, message, sender_name="", sender_email=""):
    full_text = (subject or "") + " " + (message or "")
    cleaned = clean_text(full_text)

    text_vector = vectorizer.transform([cleaned])
    prediction = model.predict(text_vector)[0]
    probability = model.predict_proba(text_vector)[0]
    spam_prob = probability[list(model.classes_).index('spam')]

    urgency = urgency_score(cleaned)
    urls = extract_urls(full_text)
    link_score = suspicious_link_score(urls)
    spoof = spoof_score(sender_name, sender_email)

    reasons = []
    if urgency > 0:
        reasons.append(f"Urgency language detected ({urgency} phrase(s))")
    if link_score > 0:
        reasons.append(f"Suspicious link(s) detected (score: {link_score})")
    if spoof > 0:
        reasons.append(f"Sender spoofing signals detected (score: {spoof})")
    if not reasons:
        reasons.append("No red flags beyond text content")

    return {
        "prediction": str(prediction),
        "spam_probability": round(float(spam_prob) * 100, 1),
        "urgency_score": urgency,
        "suspicious_link_score": link_score,
        "spoof_score": spoof,
        "reasons": reasons,
        "detected_urls": urls
    }

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    result = predict_email(
        subject=data.get("subject", ""),
        message=data.get("message", ""),
        sender_name=data.get("sender_name", ""),
        sender_email=data.get("sender_email", "")
    )
    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=True)