import hashlib
import json
import math
import re
from datetime import datetime, timezone
from urllib.parse import urlparse


def clean_text(value):
    if value is None:
        return ""
    value = str(value)
    value = value.replace("\xa0", " ")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def safe_float(value):
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return float(value)
    try:
        x = float(value)
        if math.isnan(x) or math.isinf(x):
            return None
        return x
    except (TypeError, ValueError):
        return None


def normalize_bool(value):
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in {"true", "1", "yes", "y"}:
        return True
    if s in {"false", "0", "no", "n"}:
        return False
    return None


def profile_hash(url):
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)


def extract_email_addresses(text):
    return sorted(set(re.findall(
        r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        text or "",
        flags=re.I,
    )))


def extract_urls(text):
    return sorted(set(re.findall(
        r"https?://[^\s<>\"]+",
        text or "",
        flags=re.I,
    )))


def normalize_input_url(raw):
    raw = clean_text(raw)
    # Users sometimes paste Markdown links: [text](url)
    m = re.search(r"https?://[^\s\]\)]+", raw)
    if m:
        raw = m.group(0)
    if not re.match(r"^https?://", raw, re.I):
        raw = "https://" + raw
    return raw.rstrip(" ,.;")


def print_section(title):
    print("\n" + "-" * 80)
    print(title)
    print("-" * 80)


def print_field(name, value):
    print(f"{name:<30}: {value}")
