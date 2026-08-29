import math
import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "statuses_count", "followers_count", "friends_count", "favourites_count",
    "listed_count", "default_profile", "default_profile_image", "geo_enabled",
    "profile_background_tile", "protected", "verified", "follower_following_ratio",
    "log_followers", "log_friends", "log_statuses", "log_favourites",
    "statuses_per_friend", "favourites_per_status", "followers_per_status",
    "has_profile_image", "has_banner", "has_background_image",
    "has_https_profile_image", "bio_length", "bio_word_count", "bio_has_url",
    "bio_has_email", "bio_digit_count", "bio_exclamation_count",
    "screen_name_length", "screen_name_digit_count", "screen_name_has_digits",
    "screen_name_special_count", "name_length", "name_word_count",
    "has_location", "location_length", "account_age_days", "statuses_per_day",
    "followers_per_day", "friends_per_day", "profile_completeness",
]


def _v(e, key):
    return e.get(key)


def _safe_div(a, b):
    if a is None or b is None or b == 0:
        return np.nan
    return float(a) / float(b)


def _log1p(v):
    if v is None or v < 0:
        return np.nan
    return float(math.log1p(v))


def build_tier1_features(evidence):
    bio = evidence.get("description") or ""
    screen = evidence.get("screen_name") or ""
    name = evidence.get("name") or ""
    location = evidence.get("location") or ""

    statuses = _v(evidence, "statuses_count")
    followers = _v(evidence, "followers_count")
    friends = _v(evidence, "friends_count")
    favourites = _v(evidence, "favourites_count")

    features = {
        "statuses_count": statuses,
        "followers_count": followers,
        "friends_count": friends,
        "favourites_count": favourites,
        "listed_count": _v(evidence, "listed_count"),
        "default_profile": 0.0,
        "default_profile_image": 0.0,
        "geo_enabled": 0.0,
        "profile_background_tile": 0.0,
        "protected": float(bool(evidence.get("protected"))),
        "verified": float(bool(evidence.get("verified"))),
        "follower_following_ratio": _safe_div(followers, friends),
        "log_followers": _log1p(followers),
        "log_friends": _log1p(friends),
        "log_statuses": _log1p(statuses),
        "log_favourites": _log1p(favourites),
        "statuses_per_friend": _safe_div(statuses, friends),
        "favourites_per_status": _safe_div(favourites, statuses),
        "followers_per_status": _safe_div(followers, statuses),
        "has_profile_image": float(bool(evidence.get("profile_image_url"))),
        "has_banner": 0.0,
        "has_background_image": 0.0,
        "has_https_profile_image": float(
            str(evidence.get("profile_image_url") or "").lower().startswith("https://")
        ),
        "bio_length": float(len(bio)),
        "bio_word_count": float(len(bio.split())),
        "bio_has_url": float(bool(__import__("re").search(r"https?://|www\.", bio, __import__("re").I))),
        "bio_has_email": float(bool(__import__("re").search(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", bio))),
        "bio_digit_count": float(sum(c.isdigit() for c in bio)),
        "bio_exclamation_count": float(bio.count("!")),
        "screen_name_length": float(len(screen)),
        "screen_name_digit_count": float(sum(c.isdigit() for c in screen)),
        "screen_name_has_digits": float(any(c.isdigit() for c in screen)),
        "screen_name_special_count": float(sum(not c.isalnum() and c != "_" for c in screen)),
        "name_length": float(len(name)),
        "name_word_count": float(len(name.split())),
        "has_location": float(bool(location)),
        "location_length": float(len(location)),
        "account_age_days": np.nan,
        "statuses_per_day": np.nan,
        "followers_per_day": np.nan,
        "friends_per_day": np.nan,
    }

    available = 0
    for k in ["name", "description", "followers_count", "friends_count",
              "statuses_count", "profile_image_url", "location"]:
        if evidence.get(k) not in (None, ""):
            available += 1
    features["profile_completeness"] = available / 8.0

    return pd.DataFrame([[features.get(c, np.nan) for c in FEATURE_COLUMNS]],
                        columns=FEATURE_COLUMNS), features
