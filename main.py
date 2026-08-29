import pandas as pd
import re
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from scipy.sparse import hstack

from utils import (
    clean_text,
    urgency_score,
    extract_urls,
    suspicious_link_score,
    spoof_score,
)

# ============================================================
# STEP 1-3: LOAD DATA
# ============================================================
df = pd.read_csv("Data/enron_spam_data.csv")

print(df.shape)
print(df.columns)
print(df.head())
print(df['Spam/Ham'].value_counts())

# ============================================================
# STEP 4: CLEAN TEXT
# ============================================================
df['full_text'] = df['Subject'].fillna('') + ' ' + df['Message'].fillna('')
df['clean_text'] = df['full_text'].apply(clean_text)

print(df[['full_text', 'clean_text']].head())

# ============================================================
# STEP 5: TRAIN/TEST SPLIT
# ============================================================
X = df['clean_text']
y = df['Spam/Ham']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train size:", X_train.shape[0])
print("Test size:", X_test.shape[0])
print(y_train.value_counts())
print(y_test.value_counts())

# ============================================================
# STEP 6: TF-IDF VECTORIZATION
# ============================================================
vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words='english'
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("Train TF-IDF shape:", X_train_tfidf.shape)
print("Test TF-IDF shape:", X_test_tfidf.shape)
print(vectorizer.get_feature_names_out()[:20])

# ============================================================
# STEP 7: TRAIN BASELINE MODEL (this is the model we deploy)
# ============================================================
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)
print("Model trained!")

# ============================================================
# STEP 8: EVALUATE BASELINE MODEL
# ============================================================
y_pred = model.predict(X_test_tfidf)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ============================================================
# STEP 9-11: URGENCY KEYWORD DETECTION
# ============================================================
df['urgency_score'] = df['clean_text'].apply(urgency_score)

print(df[['clean_text', 'urgency_score']].head(10))
print(df.groupby('Spam/Ham')['urgency_score'].mean())

# ============================================================
# STEP 12-14: SUSPICIOUS LINK DETECTION
# ============================================================
df['urls'] = df['full_text'].apply(extract_urls)

print("Emails with at least one URL:", (df['urls'].apply(len) > 0).sum())
print(df[df['urls'].apply(len) > 0][['full_text', 'urls']].head(5))

df['suspicious_link_score'] = df['urls'].apply(suspicious_link_score)

# Test on example emails (Enron itself has no real links, so we validate on constructed examples)
test_examples = [
    "Please verify your account at http://paypa1.com/verify",
    "Click here http://192.168.4.55/login to confirm your identity",
    "Special offer: bit.ly/3xyzab claim now",
    "Login at http://secure.amaz0n.com.verify-user.ru/account",
    "Meeting notes attached, see you at 3pm",
    "Check our site at http://google.com for more info"
]

for email in test_examples:
    urls = extract_urls(email)
    score = suspicious_link_score(urls)
    print(f"Score: {score} | URLs: {urls} | Text: {email}")

# ============================================================
# STEP 15-17: SENDER SPOOFING DETECTION
# ============================================================
from_pattern = re.compile(r'from\s*:\s*([^\n]+)', re.IGNORECASE)

def extract_from_field(text):
    if pd.isna(text):
        return None
    match = from_pattern.search(str(text))
    return match.group(1).strip() if match else None

df['extracted_from'] = df['Message'].apply(extract_from_field)

print("Emails with a detectable From: field:", df['extracted_from'].notna().sum())
print(df[df['extracted_from'].notna()][['Message', 'extracted_from']].head(5))

# Test on example senders (Enron has no real sender/domain data, so we validate on constructed examples)
test_senders = [
    ("PayPal Support", "support@paypa1-security.com"),
    ("Amazon", "orders@amaz0n-alerts.ru"),
    ("Bank of America", "alerts@randomxyz123.tk"),
    ("George Weissman", "george.weissman@enron.com"),
    ("Netflix", "billing@netflix.com"),
]

for name, email in test_senders:
    score = spoof_score(name, email)
    print(f"Score: {score} | Name: '{name}' | Email: {email}")

# ============================================================
# STEP 18-20: COMBINED MODEL (TF-IDF + urgency_score)
# NOTE: this combined version scored slightly lower (98.21%) than
# the pure text baseline (98.43%), because urgency words are already
# captured individually inside the TF-IDF vocabulary. We keep this
# code for reference/comparison, but we DEPLOY the baseline `model`
# above (Step 7), not `model_combined`.
# ============================================================
X_train_combined = hstack([X_train_tfidf, df.loc[X_train.index, ['urgency_score']].values])
X_test_combined = hstack([X_test_tfidf, df.loc[X_test.index, ['urgency_score']].values])

print("Combined train shape:", X_train_combined.shape)
print("Combined test shape:", X_test_combined.shape)

model_combined = MultinomialNB()
model_combined.fit(X_train_combined, y_train)

y_pred_combined = model_combined.predict(X_test_combined)

print("Combined Accuracy:", accuracy_score(y_test, y_pred_combined))
print("\nCombined Classification Report:\n", classification_report(y_test, y_pred_combined))

# ============================================================
# STEP 21-22: FINAL PREDICT FUNCTION (uses baseline model + all 3 rule-based signals)
# ============================================================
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
        reasons.append(f"urgency language detected ({urgency} phrase(s))")
    if link_score > 0:
        reasons.append(f"suspicious link(s) detected (score: {link_score})")
    if spoof > 0:
        reasons.append(f"sender spoofing signals detected (score: {spoof})")

    return {
        "prediction": prediction,
        "spam_probability": round(float(spam_prob), 3),
        "urgency_score": urgency,
        "suspicious_link_score": link_score,
        "spoof_score": spoof,
        "reasons": reasons if reasons else ["no red flags beyond text content"]
    }

test_emails = [
    {
        "subject": "URGENT: Verify your account now",
        "message": "Your account will be suspended. Click here to verify: http://paypa1-security.com/verify",
        "sender_name": "PayPal Support",
        "sender_email": "support@paypa1-security.com"
    },
    {
        "subject": "Meeting notes from today",
        "message": "Hi team, attached are the notes from our 3pm meeting. Let me know if I missed anything.",
        "sender_name": "George Weissman",
        "sender_email": "george.weissman@enron.com"
    },
    {
        "subject": "Congratulations! You won a prize",
        "message": "Claim your prize now, limited time offer, act fast before it expires today!",
        "sender_name": "Prize Center",
        "sender_email": "winner@prizesnow.xyz"
    }
]

for email in test_emails:
    result = predict_email(**email)
    print(f"\nSubject: {email['subject']}")
    print(result)

# ============================================================
# SAVE MODEL + VECTORIZER FOR THE FLASK APP
# ============================================================
joblib.dump(model, "spam_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
print("\nModel and vectorizer saved to disk.")