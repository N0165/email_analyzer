from flask import Flask, render_template, request, jsonify
import joblib
import io

from utils import (
    clean_text,
    urgency_score,
    extract_urls,
    suspicious_link_score,
    spoof_score,
    extract_text_from_pdf,
    extract_email_fields,
    parse_eml_file,
)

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


@app.before_request
def log_request():
    print(f">>> {request.method} {request.path}", flush=True)


@app.route("/ping")
def ping():
    return "flask-ok: this response came from the app.py you just started"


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


@app.route("/predict_file", methods=["POST"])
def predict_file():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']
    filename = file.filename.lower()

    try:
        if filename.endswith('.pdf'):
            raw_text = extract_text_from_pdf(io.BytesIO(file.read()))
            fields = extract_email_fields(raw_text)
        elif filename.endswith('.eml'):
            fields = parse_eml_file(file.read())
        elif filename.endswith('.txt'):
            raw_text = file.read().decode('utf-8', errors='ignore')
            fields = extract_email_fields(raw_text)
        else:
            return jsonify({"error": "Unsupported file type. Please upload a .pdf, .eml, or .txt file."}), 400
    except Exception as e:
        return jsonify({"error": f"Could not read file: {str(e)}"}), 400

    result = predict_email(
        subject=fields['subject'],
        message=fields['body'],
        sender_name=fields['sender_name'],
        sender_email=fields['sender_email']
    )
    result['extracted'] = fields
    return jsonify(result)


if __name__ == "__main__":
    # New port + no auto-reloader: avoids the stuck old process on 5000
    app.run(debug=True, use_reloader=False, port=5001)