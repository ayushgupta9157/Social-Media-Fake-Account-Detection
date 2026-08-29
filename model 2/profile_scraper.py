# =============================================================================
# AUTOMATED HYBRID FAKE PROFILE DETECTION
# PUBLIC SOCIAL-MEDIA PROFILE SCRAPER V5
#
# Pipeline:
#   URL
#     -> Platform Detection
#     -> Requests
#     -> Playwright
#     -> Metadata / Visible Text Extraction
#     -> Platform-specific evidence extraction
#     -> Evidence scoring
#     -> Exact 42 Tier-1 features
#     -> Existing V2 XGBoost model
#     -> Tier-1 decision
#     -> Tier-2 escalation decision
#
# Supported:
#   Instagram
#   Facebook
#   X / Twitter
#   LinkedIn
#
# Existing model:
#   fake_profile_tier1_model_v2.joblib
#
# Existing feature contract:
#   42 raw features
# =============================================================================

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
import requests


# =============================================================================
# CONFIGURATION
# =============================================================================

MODEL_PATH = "fake_profile_tier1_model_v2.joblib"

OUTPUT_DIR = "scraper_output"
SCREENSHOT_DIR = os.path.join(OUTPUT_DIR, "screenshots")

TIER1_THRESHOLD = 0.65

REQUEST_TIMEOUT = 20
PLAYWRIGHT_TIMEOUT = 30000

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(SCREENSHOT_DIR, exist_ok=True)


# =============================================================================
# EXACT 42 FEATURES REQUIRED BY YOUR V2 MODEL
# =============================================================================

FEATURE_COLUMNS = [
    "statuses_count",
    "followers_count",
    "friends_count",
    "favourites_count",
    "listed_count",

    "default_profile",
    "default_profile_image",
    "geo_enabled",
    "profile_background_tile",
    "protected",
    "verified",

    "follower_following_ratio",
    "log_followers",
    "log_friends",
    "log_statuses",
    "log_favourites",

    "statuses_per_friend",
    "favourites_per_status",
    "followers_per_status",

    "has_profile_image",
    "has_banner",
    "has_background_image",
    "has_https_profile_image",

    "bio_length",
    "bio_word_count",
    "bio_has_url",
    "bio_has_email",
    "bio_digit_count",
    "bio_exclamation_count",

    "screen_name_length",
    "screen_name_digit_count",
    "screen_name_has_digits",
    "screen_name_special_count",

    "name_length",
    "name_word_count",

    "has_location",
    "location_length",

    "account_age_days",
    "statuses_per_day",
    "followers_per_day",
    "friends_per_day",

    "profile_completeness",
]


# =============================================================================
# USER AGENT
# =============================================================================

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/151.0.0.0 Safari/537.36"
)


# =============================================================================
# BASIC HELPERS
# =============================================================================

def clean_text(value):
    if value is None:
        return ""

    value = str(value)

    value = value.replace("\xa0", " ")
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def safe_float(value):
    if value is None:
        return None

    if isinstance(value, float) and math.isnan(value):
        return None

    try:
        return float(value)
    except Exception:
        return None


def safe_int(value):
    value = safe_float(value)

    if value is None:
        return None

    return int(value)


def normalize_bool(value):
    if value is None:
        return None

    if isinstance(value, bool):
        return 1.0 if value else 0.0

    text = str(value).lower().strip()

    if text in {"true", "yes", "1", "verified"}:
        return 1.0

    if text in {"false", "no", "0", "unverified"}:
        return 0.0

    return None


def log1p_safe(value):
    value = safe_float(value)

    if value is None:
        return np.nan

    if value < 0:
        return np.nan

    return math.log1p(value)


def ratio(a, b):
    a = safe_float(a)
    b = safe_float(b)

    if a is None or b is None:
        return np.nan

    if b == 0:
        return np.nan

    return a / b


def text_word_count(text):
    text = clean_text(text)

    if not text:
        return 0

    return len(re.findall(r"\b[\w'-]+\b", text, flags=re.UNICODE))


def extract_number(text):
    """
    Extract numbers such as:

        2,443
        2.4K
        1.2M
        850
    """

    if not text:
        return None

    text = str(text).strip().upper()
    text = text.replace(",", "")

    match = re.search(
        r"(?<![\w.])(\d+(?:\.\d+)?)\s*([KMB])?\+?",
        text
    )

    if not match:
        return None

    number = float(match.group(1))
    suffix = match.group(2)

    multiplier = {
        "K": 1_000,
        "M": 1_000_000,
        "B": 1_000_000_000,
    }.get(suffix, 1)

    return number * multiplier


def extract_metric(text, patterns):
    """
    Try multiple regex patterns and return the first numerical value.
    """

    if not text:
        return None

    for pattern in patterns:
        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE | re.MULTILINE
        )

        if match:
            number = extract_number(match.group(1))

            if number is not None:
                return number

    return None


def unique_keep_order(items):
    result = []

    for item in items:
        item = clean_text(item)

        if item and item not in result:
            result.append(item)

    return result


# =============================================================================
# URL / PLATFORM DETECTION
# =============================================================================

def detect_platform(url):
    parsed = urlparse(url)

    host = parsed.netloc.lower()

    if host.startswith("www."):
        host = host[4:]

    path = parsed.path.strip("/")

    if "instagram.com" in host:
        username = path.split("/")[0] if path else ""

        return "instagram", username

    if "facebook.com" in host or host == "fb.com":
        username = path.split("/")[0] if path else ""

        return "facebook", username

    if host in {"twitter.com", "x.com", "mobile.twitter.com"}:
        username = path.split("/")[0] if path else ""

        return "x", username

    if "linkedin.com" in host:
        parts = path.split("/")

        username = ""

        if len(parts) >= 2 and parts[0] in {"in", "company"}:
            username = parts[1]

        return "linkedin", username

    return "unknown", ""


def normalize_url(url):
    url = clean_text(url)

    if not url:
        return ""

    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    return url


# =============================================================================
# REQUESTS SCRAPER
# =============================================================================

def requests_fetch(url):
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": (
            "text/html,application/xhtml+xml,"
            "application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8"
        ),
        "Accept-Language": "en-US,en;q=0.9",
        "Cache-Control": "no-cache",
    }

    try:
        response = requests.get(
            url,
            headers=headers,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=True,
        )

        return {
            "success": True,
            "status_code": response.status_code,
            "final_url": response.url,
            "html": response.text,
            "error": None,
        }

    except Exception as exc:

        return {
            "success": False,
            "status_code": None,
            "final_url": url,
            "html": "",
            "error": str(exc),
        }


# =============================================================================
# PLAYWRIGHT SCRAPER
# =============================================================================

def playwright_fetch(url, screenshot_path):
    """
    Uses a normal public browser context.

    Does NOT attempt to bypass authentication or CAPTCHA.
    """

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:

        return {
            "success": False,
            "status_code": None,
            "final_url": url,
            "html": "",
            "text": "",
            "screenshot": None,
            "error": (
                "Playwright not installed. "
                "Run: pip install playwright && playwright install chromium"
            ),
        }

    try:

        with sync_playwright() as p:

            browser = p.chromium.launch(
                headless=True
            )

            context = browser.new_context(
                user_agent=USER_AGENT,
                viewport={
                    "width": 1440,
                    "height": 1000,
                },
                locale="en-US",
                timezone_id="Asia/Kolkata",
            )

            page = context.new_page()

            response = page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=PLAYWRIGHT_TIMEOUT,
            )

            # Give dynamic public content a chance to render.
            try:
                page.wait_for_load_state(
                    "networkidle",
                    timeout=10000
                )
            except Exception:
                pass

            # Small delay for JS-generated metadata.
            page.wait_for_timeout(2500)

            final_url = page.url

            status_code = (
                response.status
                if response is not None
                else 200
            )

            try:
                page.screenshot(
                    path=screenshot_path,
                    full_page=True,
                )
            except Exception:
                pass

            html = page.content()

            try:
                text = page.locator("body").inner_text(
                    timeout=5000
                )
            except Exception:
                text = ""

            browser.close()

            return {
                "success": True,
                "status_code": status_code,
                "final_url": final_url,
                "html": html,
                "text": text,
                "screenshot": screenshot_path,
                "error": None,
            }

    except Exception as exc:

        return {
            "success": False,
            "status_code": None,
            "final_url": url,
            "html": "",
            "text": "",
            "screenshot": None,
            "error": str(exc),
        }


# =============================================================================
# HTML / METADATA EXTRACTION
# =============================================================================

def extract_meta_tags(html):
    """
    Extract OpenGraph, Twitter cards and standard meta tags.
    """

    result = {}

    if not html:
        return result

    # name/content
    for match in re.finditer(
        r'<meta[^>]+(?:name|property)=["\']([^"\']+)["\'][^>]+'
        r'content=["\']([^"\']*)["\']',
        html,
        flags=re.IGNORECASE,
    ):

        key = clean_text(match.group(1)).lower()
        value = clean_text(match.group(2))

        if key and value:
            result[key] = value

    # Reverse attribute order
    for match in re.finditer(
        r'<meta[^>]+content=["\']([^"\']*)["\'][^>]+'
        r'(?:name|property)=["\']([^"\']+)["\']',
        html,
        flags=re.IGNORECASE,
    ):

        value = clean_text(match.group(1))
        key = clean_text(match.group(2)).lower()

        if key and value and key not in result:
            result[key] = value

    return result


def extract_title(html):
    if not html:
        return ""

    match = re.search(
        r"<title[^>]*>(.*?)</title>",
        html,
        flags=re.IGNORECASE | re.DOTALL,
    )

    if not match:
        return ""

    return clean_text(
        re.sub("<[^>]+>", " ", match.group(1))
    )


def extract_json_ld(html):
    data = []

    if not html:
        return data

    matches = re.findall(
        r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>'
        r'(.*?)</script>',
        html,
        flags=re.IGNORECASE | re.DOTALL,
    )

    for raw in matches:

        raw = raw.strip()

        try:
            parsed = json.loads(raw)

            if isinstance(parsed, list):
                data.extend(parsed)
            else:
                data.append(parsed)

        except Exception:
            continue

    return data


def find_image_from_metadata(meta):
    candidates = [
        "og:image",
        "twitter:image",
        "twitter:image:src",
    ]

    for key in candidates:

        value = meta.get(key)

        if value:
            return value

    return ""


# =============================================================================
# PLATFORM-SPECIFIC EXTRACTION
# =============================================================================

def extract_instagram_evidence(
    url,
    username,
    html,
    visible_text,
    meta,
):
    evidence = {}

    evidence["platform"] = "instagram"
    evidence["profile_url"] = url
    evidence["screen_name"] = username

    title = extract_title(html)

    og_title = meta.get("og:title", "")
    og_description = meta.get("og:description", "")
    description = meta.get("description", "")

    name = ""

    # Instagram commonly exposes:
    #
    # VIVEK KUMAR (@username) • Instagram photos...
    #
    title_source = og_title or title

    if title_source:
        match = re.search(
            r"(.+?)\s*\(@([^)]+)\)",
            title_source,
            flags=re.IGNORECASE,
        )

        if match:
            name = clean_text(match.group(1))

    if not name:
        name = clean_text(
            re.sub(
                r"\s*\(@.*$",
                "",
                title_source
            )
        )

    text = "\n".join(
        [
            clean_text(og_description),
            clean_text(description),
            clean_text(visible_text),
        ]
    )

    followers = extract_metric(
        text,
        [
            r"([\d.,]+[KMB]?)\s+Followers",
            r"Followers[^\d]{0,20}([\d.,]+[KMB]?)",
        ],
    )

    following = extract_metric(
        text,
        [
            r"([\d.,]+[KMB]?)\s+Following",
            r"Following[^\d]{0,20}([\d.,]+[KMB]?)",
        ],
    )

    posts = extract_metric(
        text,
        [
            r"([\d.,]+[KMB]?)\s+Posts",
            r"Posts[^\d]{0,20}([\d.,]+[KMB]?)",
        ],
    )

    # Some pages have "X Followers, Y Following, Z Posts".
    evidence["name"] = name
    evidence["description"] = (
        og_description
        or description
        or ""
    )

    evidence["followers_count"] = followers
    evidence["friends_count"] = following
    evidence["statuses_count"] = posts

    evidence["location"] = None

    image = find_image_from_metadata(meta)

    evidence["profile_image_url"] = image

    evidence["verified"] = None
    evidence["protected"] = None

    return evidence


def extract_facebook_evidence(
    url,
    username,
    html,
    visible_text,
    meta,
):
    evidence = {}

    evidence["platform"] = "facebook"
    evidence["profile_url"] = url
    evidence["screen_name"] = username

    title = extract_title(html)

    og_title = meta.get("og:title", "")
    og_description = meta.get("og:description", "")
    description = meta.get("description", "")

    name = clean_text(og_title or title)

    # Remove common Facebook suffixes.
    name = re.sub(
        r"\s*\|\s*Facebook.*$",
        "",
        name,
        flags=re.IGNORECASE,
    )

    name = re.sub(
        r"\s*-\s*Facebook.*$",
        "",
        name,
        flags=re.IGNORECASE,
    )

    text = "\n".join(
        [
            clean_text(og_description),
            clean_text(description),
            clean_text(visible_text),
            clean_text(title),
        ]
    )

    # Facebook pages frequently expose:
    #
    # 2,443 likes
    # 1 talking about this
    #
    likes = extract_metric(
        text,
        [
            r"([\d.,]+[KMB]?)\s+likes?",
            r"([\d.,]+[KMB]?)\s+people like this",
        ],
    )

    talking_about = extract_metric(
        text,
        [
            r"([\d.,]+[KMB]?)\s+talking about this",
            r"([\d.,]+[KMB]?)\s+people talking about this",
        ],
    )

    followers = extract_metric(
        text,
        [
            r"([\d.,]+[KMB]?)\s+followers?",
            r"followers?[^\d]{0,20}([\d.,]+[KMB]?)",
        ],
    )

    posts = extract_metric(
        text,
        [
            r"([\d.,]+[KMB]?)\s+posts?",
        ],
    )

    # IMPORTANT:
    #
    # Facebook likes are not identical to Twitter followers.
    # But when no follower count exists, likes are a public audience
    # measurement and can be used as a derived audience feature.
    #
    # We preserve this in the audit metadata.
    derived_audience = False

    if followers is None and likes is not None:
        followers = likes
        derived_audience = True

    evidence["name"] = name
    evidence["description"] = (
        og_description
        or description
        or ""
    )

    evidence["followers_count"] = followers

    evidence["friends_count"] = None

    # For a Facebook page, "posts" may be available.
    evidence["statuses_count"] = posts

    evidence["favourites_count"] = None
    evidence["listed_count"] = None

    evidence["location"] = None

    evidence["profile_image_url"] = find_image_from_metadata(meta)

    evidence["verified"] = None
    evidence["protected"] = None

    evidence["_facebook_likes"] = likes
    evidence["_facebook_talking_about"] = talking_about
    evidence["_derived_audience_from_likes"] = derived_audience

    # Extract emails and external profiles.
    emails = sorted(
        set(
            re.findall(
                r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
                text,
                flags=re.IGNORECASE,
            )
        )
    )

    evidence["_emails"] = emails

    external_links = []

    for domain in [
        "youtube.com",
        "youtu.be",
        "instagram.com",
        "snapchat.com",
        "x.com",
        "twitter.com",
        "linkedin.com",
    ]:

        if domain.lower() in text.lower():
            external_links.append(domain)

    evidence["_external_platforms"] = unique_keep_order(
        external_links
    )

    return evidence


def extract_x_evidence(
    url,
    username,
    html,
    visible_text,
    meta,
):
    evidence = {}

    evidence["platform"] = "x"
    evidence["profile_url"] = url
    evidence["screen_name"] = username

    title = extract_title(html)

    og_title = meta.get("og:title", "")
    og_description = meta.get("og:description", "")
    description = meta.get("description", "")

    title_source = og_title or title

    name = ""

    match = re.search(
        r"(.+?)\s*\(@([^)]+)\)",
        title_source,
    )

    if match:
        name = clean_text(match.group(1))

    if not name:
        name = clean_text(
            re.sub(
                r"\s*\(@.*$",
                "",
                title_source
            )
        )

    text = "\n".join(
        [
            clean_text(og_description),
            clean_text(description),
            clean_text(visible_text),
        ]
    )

    followers = extract_metric(
        text,
        [
            r"([\d.,]+[KMB]?)\s+Followers",
            r"Followers[^\d]{0,20}([\d.,]+[KMB]?)",
        ],
    )

    following = extract_metric(
        text,
        [
            r"([\d.,]+[KMB]?)\s+Following",
            r"Following[^\d]{0,20}([\d.,]+[KMB]?)",
        ],
    )

    posts = extract_metric(
        text,
        [
            r"([\d.,]+[KMB]?)\s+Posts",
            r"Posts[^\d]{0,20}([\d.,]+[KMB]?)",
        ],
    )

    evidence["name"] = name

    evidence["description"] = (
        og_description
        or description
        or ""
    )

    evidence["followers_count"] = followers
    evidence["friends_count"] = following
    evidence["statuses_count"] = posts

    evidence["location"] = None

    evidence["profile_image_url"] = find_image_from_metadata(meta)

    evidence["verified"] = None
    evidence["protected"] = None

    return evidence


def extract_linkedin_evidence(
    url,
    username,
    html,
    visible_text,
    meta,
):
    evidence = {}

    evidence["platform"] = "linkedin"
    evidence["profile_url"] = url
    evidence["screen_name"] = username

    title = extract_title(html)

    og_title = meta.get("og:title", "")
    og_description = meta.get("og:description", "")
    description = meta.get("description", "")

    title_source = og_title or title

    name = clean_text(title_source)

    # Remove common LinkedIn suffixes.
    name = re.sub(
        r"\s*\|\s*LinkedIn.*$",
        "",
        name,
        flags=re.IGNORECASE,
    )

    name = re.sub(
        r"\s*-\s*LinkedIn.*$",
        "",
        name,
        flags=re.IGNORECASE,
    )

    text = "\n".join(
        [
            clean_text(og_description),
            clean_text(description),
            clean_text(visible_text),
        ]
    )

    followers = extract_metric(
        text,
        [
            r"([\d.,]+[KMB]?)\s+followers?",
            r"followers?[^\d]{0,20}([\d.,]+[KMB]?)",
        ],
    )

    connections = extract_metric(
        text,
        [
            r"([\d.,]+[KMB]?)\s+connections?",
            r"connections?[^\d]{0,20}([\d.,]+[KMB]?)",
        ],
    )

    # LinkedIn does not expose a Twitter-style post count consistently.
    posts = None

    evidence["name"] = name

    evidence["description"] = (
        og_description
        or description
        or ""
    )

    evidence["followers_count"] = followers

    evidence["friends_count"] = connections

    evidence["statuses_count"] = posts

    evidence["location"] = None

    evidence["profile_image_url"] = find_image_from_metadata(meta)

    evidence["verified"] = None
    evidence["protected"] = None

    return evidence


# =============================================================================
# PLATFORM DISPATCHER
# =============================================================================

def extract_platform_evidence(
    platform,
    url,
    username,
    html,
    visible_text,
    meta,
):
    if platform == "instagram":

        return extract_instagram_evidence(
            url,
            username,
            html,
            visible_text,
            meta,
        )

    if platform == "facebook":

        return extract_facebook_evidence(
            url,
            username,
            html,
            visible_text,
            meta,
        )

    if platform == "x":

        return extract_x_evidence(
            url,
            username,
            html,
            visible_text,
            meta,
        )

    if platform == "linkedin":

        return extract_linkedin_evidence(
            url,
            username,
            html,
            visible_text,
            meta,
        )

    return {
        "platform": platform,
        "profile_url": url,
        "screen_name": username,
    }


# =============================================================================
# EVIDENCE NORMALIZATION
# =============================================================================

def normalize_evidence(evidence, html, visible_text, meta):
    result = dict(evidence)

    # Make sure required fields exist.
    defaults = {
        "platform": "",
        "profile_url": "",
        "name": "",
        "screen_name": "",
        "description": "",
        "location": None,
        "followers_count": None,
        "friends_count": None,
        "statuses_count": None,
        "favourites_count": None,
        "listed_count": None,
        "created_at": "",
        "profile_image_url": "",
        "verified": None,
        "protected": None,
    }

    for key, default in defaults.items():

        if key not in result:
            result[key] = default

    # Clean textual fields.
    for key in [
        "platform",
        "profile_url",
        "name",
        "screen_name",
        "description",
        "created_at",
        "profile_image_url",
    ]:

        result[key] = clean_text(result.get(key))

    # Numeric fields.
    for key in [
        "followers_count",
        "friends_count",
        "statuses_count",
        "favourites_count",
        "listed_count",
    ]:

        result[key] = safe_float(result.get(key))

    # Boolean fields.
    result["verified"] = normalize_bool(
        result.get("verified")
    )

    result["protected"] = normalize_bool(
        result.get("protected")
    )

    # Metadata-derived evidence.
    result["_title"] = extract_title(html)

    result["_meta"] = meta

    result["_visible_text_length"] = len(
        clean_text(visible_text)
    )

    return result


# =============================================================================
# EVIDENCE SCORING
# =============================================================================

def evidence_score(evidence):
    """
    Score public evidence quality.

    This is NOT a fake/real prediction.

    It measures whether we have enough information to responsibly
    hand the profile to Tier-1.
    """

    score = 0
    fields = []

    def add(points, field, condition):

        nonlocal score

        if condition:
            score += points
            fields.append(field)

    add(
        20,
        "screen_name",
        bool(evidence.get("screen_name")),
    )

    add(
        15,
        "name",
        bool(evidence.get("name")),
    )

    add(
        15,
        "description",
        bool(evidence.get("description")),
    )

    add(
        15,
        "followers_count",
        evidence.get("followers_count") is not None,
    )

    add(
        10,
        "friends_count",
        evidence.get("friends_count") is not None,
    )

    add(
        10,
        "statuses_count",
        evidence.get("statuses_count") is not None,
    )

    add(
        5,
        "profile_image_url",
        bool(evidence.get("profile_image_url")),
    )

    add(
        5,
        "metadata",
        bool(evidence.get("_meta")),
    )

    add(
        5,
        "visible_text",
        evidence.get("_visible_text_length", 0) > 100,
    )

    return min(score, 100), fields


# =============================================================================
# TIER-1 FEATURE ENGINEERING
# =============================================================================

def build_tier1_features(evidence):
    """
    Build EXACTLY the 42 raw features expected by the existing model.

    IMPORTANT:
    Missing information is kept as NaN where appropriate.
    We do not fabricate account age or activity.
    """

    name = clean_text(evidence.get("name"))
    screen_name = clean_text(
        evidence.get("screen_name")
    )
    bio = clean_text(
        evidence.get("description")
    )
    location = clean_text(
        evidence.get("location")
    )

    statuses = safe_float(
        evidence.get("statuses_count")
    )

    followers = safe_float(
        evidence.get("followers_count")
    )

    friends = safe_float(
        evidence.get("friends_count")
    )

    favourites = safe_float(
        evidence.get("favourites_count")
    )

    listed = safe_float(
        evidence.get("listed_count")
    )

    profile_image = clean_text(
        evidence.get("profile_image_url")
    )

    verified = normalize_bool(
        evidence.get("verified")
    )

    protected = normalize_bool(
        evidence.get("protected")
    )

    # -------------------------------------------------------------------------
    # Basic account features
    # -------------------------------------------------------------------------

    default_profile = 0.0
    default_profile_image = (
        0.0
        if profile_image
        else 1.0
    )

    geo_enabled = 0.0
    profile_background_tile = 0.0

    # -------------------------------------------------------------------------
    # Ratios
    # -------------------------------------------------------------------------

    follower_following_ratio = ratio(
        followers,
        friends,
    )

    statuses_per_friend = ratio(
        statuses,
        friends,
    )

    favourites_per_status = ratio(
        favourites,
        statuses,
    )

    followers_per_status = ratio(
        followers,
        statuses,
    )

    # -------------------------------------------------------------------------
    # Log features
    # -------------------------------------------------------------------------

    log_followers = log1p_safe(
        followers
    )

    log_friends = log1p_safe(
        friends
    )

    log_statuses = log1p_safe(
        statuses
    )

    log_favourites = log1p_safe(
        favourites
    )

    # -------------------------------------------------------------------------
    # Profile image
    # -------------------------------------------------------------------------

    has_profile_image = (
        1.0
        if profile_image
        else 0.0
    )

    has_https_profile_image = (
        1.0
        if profile_image.lower().startswith("https://")
        else 0.0
    )

    # -------------------------------------------------------------------------
    # Banner / background
    #
    # Public social platforms don't consistently expose these fields.
    # Do not invent them.
    # -------------------------------------------------------------------------

    has_banner = 0.0
    has_background_image = 0.0

    # -------------------------------------------------------------------------
    # Bio
    # -------------------------------------------------------------------------

    bio_length = float(len(bio))

    bio_word_count = float(
        text_word_count(bio)
    )

    bio_has_url = (
        1.0
        if re.search(
            r"https?://|www\.",
            bio,
            flags=re.IGNORECASE,
        )
        else 0.0
    )

    bio_has_email = (
        1.0
        if re.search(
            r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
            bio,
            flags=re.IGNORECASE,
        )
        else 0.0
    )

    bio_digit_count = float(
        len(re.findall(r"\d", bio))
    )

    bio_exclamation_count = float(
        bio.count("!")
    )

    # -------------------------------------------------------------------------
    # Screen name
    # -------------------------------------------------------------------------

    screen_name_length = float(
        len(screen_name)
    )

    screen_name_digit_count = float(
        len(re.findall(r"\d", screen_name))
    )

    screen_name_has_digits = (
        1.0
        if re.search(r"\d", screen_name)
        else 0.0
    )

    screen_name_special_count = float(
        len(
            re.findall(
                r"[^A-Za-z0-9_]",
                screen_name,
            )
        )
    )

    # -------------------------------------------------------------------------
    # Name
    # -------------------------------------------------------------------------

    name_length = float(
        len(name)
    )

    name_word_count = float(
        text_word_count(name)
    )

    # -------------------------------------------------------------------------
    # Location
    # -------------------------------------------------------------------------

    has_location = (
        1.0
        if location
        else 0.0
    )

    location_length = float(
        len(location)
    )

    # -------------------------------------------------------------------------
    # Account age
    #
    # We DO NOT invent this.
    # Public pages frequently don't expose account creation dates.
    # -------------------------------------------------------------------------

    account_age_days = np.nan

    created_at = clean_text(
        evidence.get("created_at")
    )

    if created_at:

        try:

            parsed = pd.to_datetime(
                created_at,
                utc=True,
                errors="coerce",
            )

            if not pd.isna(parsed):

                now = pd.Timestamp.now(
                    tz="UTC"
                )

                account_age_days = (
                    now - parsed
                ).total_seconds() / 86400.0

        except Exception:
            account_age_days = np.nan

    # -------------------------------------------------------------------------
    # Per-day features
    # -------------------------------------------------------------------------

    statuses_per_day = np.nan
    followers_per_day = np.nan
    friends_per_day = np.nan

    if (
        account_age_days is not np.nan
        and safe_float(account_age_days) is not None
        and account_age_days > 0
    ):

        if statuses is not None:
            statuses_per_day = (
                statuses / account_age_days
            )

        if followers is not None:
            followers_per_day = (
                followers / account_age_days
            )

        if friends is not None:
            friends_per_day = (
                friends / account_age_days
            )

    # -------------------------------------------------------------------------
    # Profile completeness
    #
    # Measured against useful public profile fields.
    # -------------------------------------------------------------------------

    completeness_fields = [
        name,
        screen_name,
        bio,
        followers,
        friends,
        statuses,
        location,
        profile_image,
    ]

    available = 0

    for value in completeness_fields:

        if value is None:
            continue

        if isinstance(value, float) and math.isnan(value):
            continue

        if isinstance(value, str):
            if value.strip():
                available += 1
        else:
            available += 1

    profile_completeness = (
        available / len(completeness_fields)
    )

    features = {
        "statuses_count": statuses,
        "followers_count": followers,
        "friends_count": friends,
        "favourites_count": favourites,
        "listed_count": listed,

        "default_profile": default_profile,
        "default_profile_image": default_profile_image,
        "geo_enabled": geo_enabled,
        "profile_background_tile": profile_background_tile,
        "protected": (
            0.0
            if protected is None
            else protected
        ),
        "verified": (
            0.0
            if verified is None
            else verified
        ),

        "follower_following_ratio":
            follower_following_ratio,

        "log_followers":
            log_followers,

        "log_friends":
            log_friends,

        "log_statuses":
            log_statuses,

        "log_favourites":
            log_favourites,

        "statuses_per_friend":
            statuses_per_friend,

        "favourites_per_status":
            favourites_per_status,

        "followers_per_status":
            followers_per_status,

        "has_profile_image":
            has_profile_image,

        "has_banner":
            has_banner,

        "has_background_image":
            has_background_image,

        "has_https_profile_image":
            has_https_profile_image,

        "bio_length":
            bio_length,

        "bio_word_count":
            bio_word_count,

        "bio_has_url":
            bio_has_url,

        "bio_has_email":
            bio_has_email,

        "bio_digit_count":
            bio_digit_count,

        "bio_exclamation_count":
            bio_exclamation_count,

        "screen_name_length":
            screen_name_length,

        "screen_name_digit_count":
            screen_name_digit_count,

        "screen_name_has_digits":
            screen_name_has_digits,

        "screen_name_special_count":
            screen_name_special_count,

        "name_length":
            name_length,

        "name_word_count":
            name_word_count,

        "has_location":
            has_location,

        "location_length":
            location_length,

        "account_age_days":
            account_age_days,

        "statuses_per_day":
            statuses_per_day,

        "followers_per_day":
            followers_per_day,

        "friends_per_day":
            friends_per_day,

        "profile_completeness":
            profile_completeness,
    }

    # EXACT FEATURE CHECK
    missing = [
        c
        for c in FEATURE_COLUMNS
        if c not in features
    ]

    extra = [
        c
        for c in features
        if c not in FEATURE_COLUMNS
    ]

    if missing:
        raise ValueError(
            f"Missing Tier-1 features: {missing}"
        )

    if extra:
        for column in extra:
            features.pop(column, None)

    # Force exact ordering.
    features = {
        column: features[column]
        for column in FEATURE_COLUMNS
    }

    return features


# =============================================================================
# MODEL LOADING
# =============================================================================

def load_model(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    model = joblib.load(model_path)

    return model


# =============================================================================
# TIER-1 PREDICTION
# =============================================================================

def run_tier1(model, features):
    X = pd.DataFrame(
        [features],
        columns=FEATURE_COLUMNS,
    )

    # -------------------------------------------------------------------------
    # Exact feature handoff verification
    # -------------------------------------------------------------------------

    if list(X.columns) != FEATURE_COLUMNS:
        raise ValueError(
            "Tier-1 feature order mismatch."
        )

    if len(X.columns) != 42:
        raise ValueError(
            f"Expected 42 features, got {len(X.columns)}"
        )

    # -------------------------------------------------------------------------
    # Prediction
    # -------------------------------------------------------------------------

    probabilities = model.predict_proba(X)[0]

    classes = list(
        getattr(
            model,
            "classes_",
            [0, 1],
        )
    )

    # Determine fake class.
    #
    # Your training convention appears to use:
    #   0 = REAL
    #   1 = FAKE
    #
    # But we handle both string and numeric classes.
    fake_index = None

    for i, cls in enumerate(classes):

        text = str(cls).upper()

        if text in {
            "1",
            "FAKE",
            "TRUE",
        }:

            fake_index = i
            break

    if fake_index is None:

        # Fallback for conventional binary classifiers.
        if len(probabilities) == 2:
            fake_index = 1
        else:
            fake_index = int(
                np.argmax(probabilities)
            )

    fake_probability = float(
        probabilities[fake_index]
    )

    real_probability = float(
        1.0 - fake_probability
    )

    prediction = (
        "FAKE"
        if fake_probability >= TIER1_THRESHOLD
        else "REAL"
    )

    return {
        "fake_probability": fake_probability,
        "real_probability": real_probability,
        "prediction": prediction,
        "threshold": TIER1_THRESHOLD,
        "features_generated": len(X.columns),
    }


# =============================================================================
# SAFETY / DATA QUALITY CHECK
# =============================================================================

def data_quality_assessment(
    evidence,
    features,
    evidence_score_value,
):
    """
    Determine whether Tier-1 output should be treated as strong enough
    for an automatic REAL decision.

    This does NOT replace the trained model.
    It prevents a mostly-empty scraped profile from being treated as
    highly reliable simply because the model produced a low probability.
    """

    important = [
        "followers_count",
        "friends_count",
        "statuses_count",
        "description",
        "profile_image_url",
    ]

    available = 0

    for field in important:

        value = evidence.get(field)

        if value is None:
            continue

        if isinstance(value, str):
            if value.strip():
                available += 1
        else:
            available += 1

    missing_important = (
        len(important) - available
    )

    profile_completeness = safe_float(
        features.get(
            "profile_completeness"
        )
    )

    if profile_completeness is None:
        profile_completeness = 0.0

    # Good public evidence.
    if evidence_score_value >= 70:
        quality = "GOOD"

    elif evidence_score_value >= 50:
        quality = "MODERATE"

    else:
        quality = "LOW"

    return {
        "quality": quality,
        "evidence_score": evidence_score_value,
        "important_fields_available": available,
        "important_fields_total": len(important),
        "missing_important_fields": missing_important,
        "profile_completeness": profile_completeness,
    }


# =============================================================================
# DECISION LOGIC
# =============================================================================

def determine_escalation(
    tier1,
    quality,
):
    """
    Tier-2 is required when:

      1. Tier-1 says FAKE, OR
      2. Model is borderline, OR
      3. Evidence is weak/moderate enough that an automatic REAL
         decision should not be considered high confidence.

    For your current architecture, Tier-2 remains primarily an
    escalation layer rather than a replacement for Tier-1.
    """

    fake_probability = tier1["fake_probability"]

    evidence_score_value = quality[
        "evidence_score"
    ]

    # Strong fake signal.
    if fake_probability >= TIER1_THRESHOLD:

        return {
            "tier2_required": True,
            "reason": "TIER-1 FAKE THRESHOLD EXCEEDED",
        }

    # Borderline model result.
    if (
        fake_probability >= 0.50
        and fake_probability < TIER1_THRESHOLD
    ):

        return {
            "tier2_required": True,
            "reason": "BORDERLINE TIER-1 PROBABILITY",
        }

    # Very weak scraping evidence.
    if evidence_score_value < 50:

        return {
            "tier2_required": True,
            "reason": "INSUFFICIENT PUBLIC EVIDENCE",
        }

    return {
        "tier2_required": False,
        "reason": "LOW TIER-1 FAKE PROBABILITY WITH SUFFICIENT EVIDENCE",
    }


# =============================================================================
# JSON SERIALIZATION
# =============================================================================

def json_safe(value):
    if isinstance(value, dict):

        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, list):

        return [
            json_safe(v)
            for v in value
        ]

    if isinstance(value, tuple):

        return [
            json_safe(v)
            for v in value
        ]

    if isinstance(value, np.ndarray):

        return [
            json_safe(v)
            for v in value.tolist()
        ]

    if isinstance(value, np.generic):

        value = value.item()

    if isinstance(value, float):

        if math.isnan(value) or math.isinf(value):
            return None

        return value

    return value


def save_json(data, path):

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            json_safe(data),
            f,
            indent=2,
            ensure_ascii=False,
        )


# =============================================================================
# PRINT HELPERS
# =============================================================================

def print_section(title):
    print()
    print("=" * 80)
    print(title)
    print("=" * 80)


def print_subsection(title):
    print()
    print("-" * 80)
    print(title)
    print("-" * 80)


# =============================================================================
# MAIN
# =============================================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Public social-media profile scraper "
            "with Tier-1 XGBoost handoff."
        )
    )

    parser.add_argument(
        "--url",
        type=str,
        help="Public social-media profile URL",
    )

    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_PATH,
        help="Tier-1 model path",
    )

    args = parser.parse_args()

    print(
        "=" * 80
    )

    print(
        "AUTOMATED HYBRID FAKE PROFILE DETECTION"
    )

    print(
        "PUBLIC SOCIAL-MEDIA PROFILE SCRAPER V5"
    )

    print(
        "=" * 80
    )

    # =========================================================================
    # URL
    # =========================================================================

    url = args.url

    if not url:

        print()

        url = input(
            "Enter a public social-media profile URL:\n> "
        ).strip()

    url = normalize_url(url)

    if not url:

        print(
            "ERROR: URL is empty."
        )

        sys.exit(1)

    platform, username = detect_platform(url)

    print_subsection(
        "[1] URL ANALYSIS"
    )

    print(
        f"URL      : {url}"
    )

    print(
        f"Platform : {platform}"
    )

    print(
        f"Username : {username}"
    )

    if platform == "unknown":

        print()
        print(
            "Unsupported social-media platform."
        )

        print(
            "Supported: Instagram, Facebook, X/Twitter, LinkedIn"
        )

        sys.exit(1)

    # =========================================================================
    # REQUESTS
    # =========================================================================

    print_subsection(
        "[2] REQUESTS FALLBACK"
    )

    requests_result = requests_fetch(url)

    print(
        f"HTTP status : "
        f"{requests_result['status_code']}"
    )

    print(
        f"Final URL   : "
        f"{requests_result['final_url']}"
    )

    print(
        f"HTML size   : "
        f"{len(requests_result['html']):,} bytes"
    )

    if requests_result["error"]:

        print(
            f"Requests error: "
            f"{requests_result['error']}"
        )

    requests_html = requests_result["html"]

    requests_meta = extract_meta_tags(
        requests_html
    )

    requests_text = clean_text(
        re.sub(
            r"<[^>]+>",
            " ",
            requests_html,
        )
    )

    requests_evidence = extract_platform_evidence(
        platform,
        url,
        username,
        requests_html,
        requests_text,
        requests_meta,
    )

    requests_evidence = normalize_evidence(
        requests_evidence,
        requests_html,
        requests_text,
        requests_meta,
    )

    requests_score, _ = evidence_score(
        requests_evidence
    )

    print(
        f"Requests evidence score: "
        f"{requests_score}/100"
    )

    # =========================================================================
    # PLAYWRIGHT
    # =========================================================================

    print_subsection(
        "[3] PLAYWRIGHT RENDERED SCRAPER"
    )

    profile_hash = hashlib.sha256(
        url.encode("utf-8")
    ).hexdigest()[:16]

    screenshot_path = os.path.join(
        SCREENSHOT_DIR,
        f"{profile_hash}.png",
    )

    playwright_result = playwright_fetch(
        url,
        screenshot_path,
    )

    print(
        f"HTTP status : "
        f"{playwright_result['status_code']}"
    )

    print(
        f"Final URL   : "
        f"{playwright_result['final_url']}"
    )

    if playwright_result["screenshot"]:

        print(
            f"Screenshot  : "
            f"{playwright_result['screenshot']}"
        )

    if playwright_result["error"]:

        print(
            f"Playwright error: "
            f"{playwright_result['error']}"
        )

    # =========================================================================
    # SELECT BEST SOURCE
    # =========================================================================

    if playwright_result["success"]:

        final_html = playwright_result["html"]

        final_text = playwright_result["text"]

        final_url = playwright_result["final_url"]

        final_meta = extract_meta_tags(
            final_html
        )

        rendered_evidence = extract_platform_evidence(
            platform,
            final_url,
            username,
            final_html,
            final_text,
            final_meta,
        )

        rendered_evidence = normalize_evidence(
            rendered_evidence,
            final_html,
            final_text,
            final_meta,
        )

        rendered_score, rendered_fields = (
            evidence_score(
                rendered_evidence
            )
        )

        # Use Playwright if it gives at least as much evidence.
        if rendered_score >= requests_score:

            evidence = rendered_evidence
            selected_source = "playwright"
            selected_score = rendered_score
            selected_fields = rendered_fields

        else:

            evidence = requests_evidence
            selected_source = "requests"
            selected_score = requests_score

            _, selected_fields = evidence_score(
                requests_evidence
            )

    else:

        evidence = requests_evidence

        selected_source = "requests"

        selected_score = requests_score

        _, selected_fields = evidence_score(
            requests_evidence
        )

    # =========================================================================
    # EVIDENCE
    # =========================================================================

    print_subsection(
        "[4] PROFILE EVIDENCE"
    )

    display_fields = [
        "platform",
        "profile_url",
        "name",
        "screen_name",
        "description",
        "location",
        "followers_count",
        "friends_count",
        "statuses_count",
        "favourites_count",
        "listed_count",
        "created_at",
        "profile_image_url",
        "verified",
        "protected",
    ]

    for field in display_fields:

        value = evidence.get(field)

        print(
            f"{field:<30}: {value}"
        )

    # =========================================================================
    # PLATFORM-SPECIFIC EXTRA EVIDENCE
    # =========================================================================

    if platform == "facebook":

        print_subsection(
            "[FACEBOOK PUBLIC EVIDENCE]"
        )

        print(
            "Likes                      : "
            f"{evidence.get('_facebook_likes')}"
        )

        print(
            "Talking about              : "
            f"{evidence.get('_facebook_talking_about')}"
        )

        print(
            "Audience derived from likes: "
            f"{evidence.get('_derived_audience_from_likes')}"
        )

        print(
            "Emails found               : "
            f"{evidence.get('_emails', [])}"
        )

        print(
            "External platforms         : "
            f"{evidence.get('_external_platforms', [])}"
        )

    # =========================================================================
    # EVIDENCE QUALITY
    # =========================================================================

    print_subsection(
        "[5] EVIDENCE QUALITY"
    )

    print(
        f"Score : {selected_score}/100"
    )

    print(
        "Source: "
        f"{selected_source}"
    )

    print(
        "Fields:"
    )

    for field in selected_fields:

        print(
            f"  + {field}"
        )

    # =========================================================================
    # VALIDATION
    # =========================================================================

    print_subsection(
        "[6] SCRAPING VALIDATION"
    )

    if selected_score >= 50:

        scraping_status = (
            "SCRAPING_SUCCESS"
        )

        scraping_reason = (
            f"Evidence score acceptable: "
            f"{selected_score}/100."
        )

    else:

        scraping_status = (
            "SCRAPING_INSUFFICIENT"
        )

        scraping_reason = (
            f"Evidence score too low: "
            f"{selected_score}/100."
        )

    print(
        f"Status: {scraping_status}"
    )

    print(
        f"Reason: {scraping_reason}"
    )

    # =========================================================================
    # BUILD FEATURES
    # =========================================================================

    print_subsection(
        "[7] TIER-1 FEATURE GENERATION"
    )

    try:

        features = build_tier1_features(
            evidence
        )

    except Exception as exc:

        print(
            "FEATURE GENERATION ERROR"
        )

        print(
            str(exc)
        )

        sys.exit(1)

    print(
        f"Generated features: "
        f"{len(features)}"
    )

    if len(features) != 42:

        print(
            "ERROR: Feature count is not 42."
        )

        sys.exit(1)

    for feature in FEATURE_COLUMNS:

        value = features.get(
            feature
        )

        print(
            f"{feature:<35}: {value}"
        )

    # =========================================================================
    # DATA QUALITY
    # =========================================================================

    quality = data_quality_assessment(
        evidence,
        features,
        selected_score,
    )

    print_subsection(
        "[8] DATA QUALITY"
    )

    print(
        f"Evidence quality           : "
        f"{quality['quality']}"
    )

    print(
        f"Evidence score             : "
        f"{quality['evidence_score']}/100"
    )

    print(
        f"Important fields available : "
        f"{quality['important_fields_available']}/"
        f"{quality['important_fields_total']}"
    )

    print(
        f"Profile completeness       : "
        f"{quality['profile_completeness']:.3f}"
    )

    # =========================================================================
    # TIER-1 MODEL
    # =========================================================================

    print_subsection(
        "[9] TIER-1 XGBOOST"
    )

    try:

        model = load_model(
            args.model
        )

        print(
            f"Model loaded: "
            f"{args.model}"
        )

        print(
            f"Model type  : "
            f"{type(model)}"
        )

    except Exception as exc:

        print(
            f"MODEL LOAD ERROR: {exc}"
        )

        sys.exit(1)

    try:

        tier1 = run_tier1(
            model,
            features,
        )

    except Exception as exc:

        print(
            "TIER-1 MODEL ERROR"
        )

        print(
            f"{type(exc).__name__}: {exc}"
        )

        print()
        print(
            "The scraper generated the exact 42 features, "
            "but the model rejected the data."
        )

        sys.exit(1)

    print_subsection(
        "[FEATURE HANDOFF CHECK]"
    )

    print(
        f"Features generated : "
        f"{tier1['features_generated']}"
    )

    print(
        "Expected features  : 42"
    )

    if tier1["features_generated"] == 42:

        print(
            "PASS: Exact 42-feature handoff."
        )

    print(
        f"P(Fake) : "
        f"{tier1['fake_probability']:.6f}"
    )

    print(
        f"P(Real) : "
        f"{tier1['real_probability']:.6f}"
    )

    print(
        f"Threshold: "
        f"{tier1['threshold']}"
    )

    print(
        f"Prediction: "
        f"{tier1['prediction']}"
    )

    # =========================================================================
    # TIER-2 DECISION
    # =========================================================================

    escalation = determine_escalation(
        tier1,
        quality,
    )

    print_subsection(
        "[10] TIER-2 ESCALATION"
    )

    print(
        f"Tier-2 required: "
        f"{escalation['tier2_required']}"
    )

    print(
        f"Reason: "
        f"{escalation['reason']}"
    )

    # =========================================================================
    # FINAL DECISION
    # =========================================================================

    if escalation["tier2_required"]:

        final_decision = (
            "TIER-2_ANALYSIS_REQUIRED"
        )

        print_subsection(
            "[TIER-2 REQUIRED]"
        )

        print(
            "This profile should be sent to "
            "tier2_gemini.py."
        )

        print(
            "Do NOT treat the Tier-1 prediction as "
            "the final decision."
        )

    else:

        if tier1["prediction"] == "REAL":

            final_decision = (
                "LIKELY_REAL"
            )

        else:

            final_decision = (
                "LIKELY_FAKE"
            )

        print_subsection(
            "[FINAL DECISION]"
        )

        print(
            f"{final_decision}"
        )

    # =========================================================================
    # COMPLETE AUDIT
    # =========================================================================

    timestamp = datetime.now(
        timezone.utc
    ).isoformat()

    audit = {

        "system": {
            "name": (
                "AUTOMATED HYBRID FAKE "
                "PROFILE DETECTION"
            ),
            "scraper_version": "V5",
            "timestamp_utc": timestamp,
        },

        "input": {
            "profile_url": url,
            "platform": platform,
            "username": username,
        },

        "scraping": {

            "requests": {
                "status_code":
                    requests_result[
                        "status_code"
                    ],
                "final_url":
                    requests_result[
                        "final_url"
                    ],
                "html_size":
                    len(requests_html),
                "evidence_score":
                    requests_score,
            },

            "playwright": {
                "status_code":
                    playwright_result[
                        "status_code"
                    ],
                "final_url":
                    playwright_result[
                        "final_url"
                    ],
                "screenshot":
                    playwright_result[
                        "screenshot"
                    ],
                "error":
                    playwright_result[
                        "error"
                    ],
            },

            "selected_source":
                selected_source,

            "evidence_score":
                selected_score,

            "evidence_fields":
                selected_fields,

            "status":
                scraping_status,

            "reason":
                scraping_reason,
        },

        "profile_evidence": evidence,

        "tier1": {

            "model":
                args.model,

            "feature_count":
                len(features),

            "feature_columns":
                FEATURE_COLUMNS,

            "features":
                features,

            "fake_probability":
                tier1[
                    "fake_probability"
                ],

            "real_probability":
                tier1[
                    "real_probability"
                ],

            "threshold":
                TIER1_THRESHOLD,

            "prediction":
                tier1[
                    "prediction"
                ],
        },

        "data_quality":
            quality,

        "tier2": {

            "required":
                escalation[
                    "tier2_required"
                ],

            "reason":
                escalation[
                    "reason"
                ],
        },

        "final_decision":
            final_decision,
    }

    json_path = os.path.join(
        OUTPUT_DIR,
        f"{profile_hash}.json",
    )

    complete_path = os.path.join(
        OUTPUT_DIR,
        f"{profile_hash}_complete.json",
    )

    save_json(
        evidence,
        json_path,
    )

    save_json(
        audit,
        complete_path,
    )

    print_subsection(
        "[11] OUTPUT"
    )

    print(
        f"Evidence JSON : {json_path}"
    )

    print(
        f"Complete audit: {complete_path}"
    )

    if playwright_result["screenshot"]:

        print(
            f"Screenshot    : "
            f"{playwright_result['screenshot']}"
        )

    print()
    print(
        "=" * 80
    )

    print(
        "V5 SCRAPING + TIER-1 COMPLETE"
    )

    print(
        "=" * 80
    )


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()