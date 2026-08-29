from urllib.parse import urlparse
from .utils import clean_text

PLATFORMS = {
    "instagram.com": "instagram",
    "www.instagram.com": "instagram",
    "facebook.com": "facebook",
    "www.facebook.com": "facebook",
    "m.facebook.com": "facebook",
    "linkedin.com": "linkedin",
    "www.linkedin.com": "linkedin",
    "in.linkedin.com": "linkedin",
    "x.com": "x",
    "www.x.com": "x",
    "twitter.com": "x",
    "www.twitter.com": "x",
}


def detect_platform(url):
    host = urlparse(url).netloc.lower().split(":")[0]
    if host in PLATFORMS:
        return PLATFORMS[host]
    for domain, platform in PLATFORMS.items():
        if host.endswith("." + domain):
            return platform
    return "unknown"


def extract_username(url, platform):
    path = urlparse(url).path.strip("/")
    if not path:
        return ""

    parts = [p for p in path.split("/") if p]

    if platform == "instagram":
        return parts[0] if parts else ""

    if platform == "facebook":
        if parts and parts[0] not in {"profile.php", "pages"}:
            return parts[0]
        return ""

    if platform == "linkedin":
        if len(parts) >= 2 and parts[0].lower() in {"in", "pub"}:
            return parts[1]
        return parts[0] if parts else ""

    if platform == "x":
        if parts and parts[0].lower() not in {"i", "home", "explore"}:
            return parts[0]
        return ""

    return parts[0] if parts else ""


def analyze_url(url):
    platform = detect_platform(url)
    return {
        "url": url,
        "platform": platform,
        "username": clean_text(extract_username(url, platform)),
    }
