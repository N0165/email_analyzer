import re
import pandas as pd
from urllib.parse import urlparse

# ---------- TEXT CLEANING ----------
def clean_text(text):
    if pd.isna(text):
        text = ""
    text = str(text).lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ---------- URGENCY DETECTION ----------
urgency_keywords = [
    'urgent', 'immediately', 'act now', 'verify your account', 'suspended',
    'limited time', 'click here', 'confirm your identity', 'password expires',
    'action required', 'account will be closed', 'winner', 'congratulations',
    'claim your prize', 'risk free', 'guarantee', 'act fast', 'expires today',
    'final notice', 'urgent response required'
]

def urgency_score(text):
    text = text.lower()
    return sum(1 for phrase in urgency_keywords if phrase in text)

# ---------- LINK EXTRACTION & SCORING ----------
url_pattern = re.compile(
    r'(https?://[^\s]+|www\.[^\s]+|\b[a-z0-9-]+\.(?:com|net|org|ru|info|xyz|ly)(?:/[^\s]*)?)',
    re.IGNORECASE
)

shortener_domains = ['bit.ly', 'tinyurl.com', 'goo.gl', 't.co', 'ow.ly', 'is.gd']
known_brands = ['paypal', 'amazon', 'microsoft', 'apple', 'google', 'bankofamerica', 'ebay', 'netflix']

def extract_urls(text):
    if pd.isna(text):
        return []
    return url_pattern.findall(str(text))

def is_ip_address(domain):
    return bool(re.match(r'^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$', domain))

def levenshtein(a, b):
    if len(a) < len(b):
        return levenshtein(b, a)
    if len(b) == 0:
        return len(a)
    previous_row = range(len(b) + 1)
    for i, ca in enumerate(a):
        current_row = [i + 1]
        for j, cb in enumerate(b):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (ca != cb)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]

def suspicious_link_score(urls):
    score = 0
    for url in urls:
        try:
            domain = urlparse(url if url.startswith('http') else 'http://' + url).netloc.lower()
            if not domain:
                domain = url.lower().split('/')[0]
        except:
            continue

        if is_ip_address(domain):
            score += 2

        if any(short in domain for short in shortener_domains):
            score += 1

        domain_root = domain.split('.')[0]
        matched_brand = False
        for brand in known_brands:
            if brand in domain_root and domain_root != brand:
                score += 2
                matched_brand = True
                break
            dist = levenshtein(domain_root, brand)
            if 0 < dist <= 2:
                score += 2
                matched_brand = True
                break
        if not matched_brand:
            for part in re.split(r'[-.]', domain_root):
                for brand in known_brands:
                    dist = levenshtein(part, brand)
                    if 0 < dist <= 2:
                        score += 2
                        matched_brand = True
                        break
                if matched_brand:
                    break

        if domain.count('.') > 3:
            score += 1

        if '@' in url:
            score += 2

    return score

# ---------- SENDER SPOOFING ----------
def spoof_score(display_name, sender_email):
    score = 0
    if not sender_email or '@' not in sender_email:
        return 0

    domain = sender_email.split('@')[-1].lower().strip()
    display_name = (display_name or '').lower().strip()

    for brand in known_brands:
        if brand in display_name and brand not in domain:
            score += 3

    domain_root = domain.split('.')[0]
    for brand in known_brands:
        dist = levenshtein(domain_root, brand)
        if 0 < dist <= 2:
            score += 2

    suspicious_tlds = ['.ru', '.tk', '.top', '.xyz', '.info', '.click']
    if any(domain.endswith(tld) for tld in suspicious_tlds):
        score += 1

    if re.match(r'^[a-z]{8,}\d{2,}\.', domain) or re.match(r'^\d+[a-z]*\.', domain):
        score += 1

    return score