import html as html_lib
import re
from .metadata import metadata_bundle
from .utils import clean_text, safe_float, normalize_bool


def _number(text):
    if not text:
        return None
    s = str(text).lower().replace(",", "").strip()
    mult = 1
    if s.endswith("k"):
        mult = 1_000
        s = s[:-1]
    elif s.endswith("m"):
        mult = 1_000_000
        s = s[:-1]
    elif s.endswith("b"):
        mult = 1_000_000_000
        s = s[:-1]
    try:
        return float(s) * mult
    except Exception:
        return None


def _first_number(patterns, text):
    for pattern in patterns:
        m = re.search(pattern, text or "", re.I)
        if m:
            x = _number(m.group(1))
            if x is not None:
                return x
    return None


def _image(meta, html):
    img = meta.get("image", "")
    if img:
        return img
    m = re.search(r'<img[^>]+(?:src|data-src)=["\']([^"\']+)["\']', html or "", re.I)
    return html_lib.unescape(m.group(1)) if m else ""


def extract_instagram(username, url, html, text, bundle):
    meta = bundle["meta"]
    title = bundle["title"]
    combined = " ".join(x for x in [text, title, meta.get("og:title", ""), meta.get("og:description", "")] if x)

    name = ""
    mt = re.search(r"^(.+?)\s*\(@?" + re.escape(username) + r"\)", title, re.I)
    if mt:
        name = clean_text(mt.group(1))
    if not name:
        ot = meta.get("og:title", "")
        mt = re.search(r"^(.+?)\s*\(@?" + re.escape(username) + r"\)", ot, re.I)
        if mt:
            name = clean_text(mt.group(1))

    followers = _first_number([
        r"([\d,.]+(?:[KMB])?)\s+Followers",
        r"([\d,.]+(?:[KMB])?)\s+followers",
    ], combined)
    following = _first_number([
        r"([\d,.]+(?:[KMB])?)\s+Following",
        r"([\d,.]+(?:[KMB])?)\s+following",
    ], combined)
    posts = _first_number([
        r"([\d,.]+(?:[KMB])?)\s+Posts",
        r"([\d,.]+(?:[KMB])?)\s+posts",
    ], combined)

    desc = meta.get("og:description", "") or meta.get("description", "") or ""
    if desc.startswith(f"{followers:g}") if followers is not None else False:
        pass

    return {
        "platform": "instagram",
        "profile_url": url,
        "name": name,
        "screen_name": username,
        "description": clean_text(desc or text[:1000]),
        "location": None,
        "followers_count": followers,
        "friends_count": following,
        "statuses_count": posts,
        "favourites_count": None,
        "listed_count": None,
        "created_at": "",
        "profile_image_url": _image(bundle, html),
        "verified": None,
        "protected": None,
    }


def extract_facebook(username, url, html, text, bundle):
    meta = bundle["meta"]
    title = bundle["title"]
    combined = " ".join([text or "", title or "", meta.get("og:title", ""), meta.get("og:description", "")])

    name = meta.get("og:title", "") or title
    name = re.sub(r"\s*[-|•]\s*Facebook.*$", "", name, flags=re.I)
    name = re.sub(r"\s*-\s*Facebook$", "", name, flags=re.I).strip()

    likes = _first_number([
        r"([\d,.]+(?:[KMB])?)\s+likes?",
        r"([\d,.]+(?:[KMB])?)\s+people like this",
    ], combined)
    talking = _first_number([
        r"([\d,.]+(?:[KMB])?)\s+talking about this",
    ], combined)

    desc = meta.get("og:description", "") or meta.get("description", "") or text[:1000]

    return {
        "platform": "facebook",
        "profile_url": url,
        "name": clean_text(name),
        "screen_name": username,
        "description": clean_text(desc),
        "location": None,
        # For a public Page, likes are not automatically the same as followers.
        # Store likes-derived audience separately; don't invent followers.
        "followers_count": None,
        "friends_count": None,
        "statuses_count": None,
        "favourites_count": None,
        "listed_count": None,
        "created_at": "",
        "profile_image_url": _image(bundle, html),
        "verified": None,
        "protected": None,
        "_facebook_likes": likes,
        "_facebook_talking_about": talking,
    }


def extract_linkedin(username, url, html, text, bundle):
    meta = bundle["meta"]
    title = bundle["title"]
    desc = meta.get("og:description", "") or meta.get("description", "")
    name = meta.get("og:title", "") or title

    # Reject LinkedIn auth-wall identity as profile evidence.
    authwall = "/authwall" in (url or "").lower() or "sign up" == clean_text(name).lower()
    if authwall:
        name = ""
        desc = ""

    return {
        "platform": "linkedin",
        "profile_url": url,
        "name": clean_text(name),
        "screen_name": username,
        "description": clean_text(desc),
        "location": None,
        "followers_count": None,
        "friends_count": None,
        "statuses_count": None,
        "favourites_count": None,
        "listed_count": None,
        "created_at": "",
        "profile_image_url": "" if authwall else _image(bundle, html),
        "verified": None,
        "protected": None,
        "_authwall": authwall,
    }


def extract_x(username, url, html, text, bundle):
    meta = bundle["meta"]
    title = bundle["title"]
    desc = meta.get("og:description", "") or meta.get("description", "")
    name = meta.get("og:title", "") or title

    followers = _first_number([r"([\d,.]+(?:[KMB])?)\s+Followers"], text)
    following = _first_number([r"([\d,.]+(?:[KMB])?)\s+Following"], text)
    posts = _first_number([r"([\d,.]+(?:[KMB])?)\s+Posts"], text)

    return {
        "platform": "x",
        "profile_url": url,
        "name": clean_text(name),
        "screen_name": username,
        "description": clean_text(desc),
        "location": None,
        "followers_count": followers,
        "friends_count": following,
        "statuses_count": posts,
        "favourites_count": None,
        "listed_count": None,
        "created_at": "",
        "profile_image_url": _image(bundle, html),
        "verified": None,
        "protected": None,
    }


def extract_platform_evidence(platform, username, url, html, text):
    bundle = metadata_bundle(html)
    if platform == "instagram":
        evidence = extract_instagram(username, url, html, text, bundle)
    elif platform == "facebook":
        evidence = extract_facebook(username, url, html, text, bundle)
    elif platform == "linkedin":
        evidence = extract_linkedin(username, url, html, text, bundle)
    elif platform == "x":
        evidence = extract_x(username, url, html, text, bundle)
    else:
        evidence = {
            "platform": platform,
            "profile_url": url,
            "name": bundle["meta"].get("og:title", ""),
            "screen_name": username,
            "description": bundle["meta"].get("og:description", ""),
            "location": None,
            "followers_count": None,
            "friends_count": None,
            "statuses_count": None,
            "favourites_count": None,
            "listed_count": None,
            "created_at": "",
            "profile_image_url": bundle["image"],
            "verified": None,
            "protected": None,
        }

    evidence["_meta"] = bundle["meta"]
    evidence["_title"] = bundle["title"]
    evidence["_visible_text_length"] = len(clean_text(text))
    return normalize_evidence(evidence)


def normalize_evidence(evidence):
    defaults = {
        "platform": "", "profile_url": "", "name": "", "screen_name": "",
        "description": "", "location": None, "followers_count": None,
        "friends_count": None, "statuses_count": None, "favourites_count": None,
        "listed_count": None, "created_at": "", "profile_image_url": "",
        "verified": None, "protected": None,
    }
    result = dict(evidence)
    for k, v in defaults.items():
        result.setdefault(k, v)

    for k in ["platform", "profile_url", "name", "screen_name", "description",
              "created_at", "profile_image_url", "location"]:
        if isinstance(result.get(k), str):
            result[k] = clean_text(result[k])

    for k in ["followers_count", "friends_count", "statuses_count",
              "favourites_count", "listed_count"]:
        result[k] = safe_float(result.get(k))

    result["verified"] = normalize_bool(result.get("verified"))
    result["protected"] = normalize_bool(result.get("protected"))
    return result


def evidence_score(evidence):
    score = 0
    fields = []

    def add(points, name, condition):
        nonlocal score
        if condition:
            score += points
            fields.append(name)

    add(20, "screen_name", bool(evidence.get("screen_name")))
    add(15, "name", bool(evidence.get("name")))
    add(15, "description", bool(evidence.get("description")))
    add(15, "followers_count", evidence.get("followers_count") is not None)
    add(10, "friends_count", evidence.get("friends_count") is not None)
    add(10, "statuses_count", evidence.get("statuses_count") is not None)
    add(5, "profile_image_url", bool(evidence.get("profile_image_url")))
    add(5, "metadata", bool(evidence.get("_meta")))
    add(5, "visible_text", evidence.get("_visible_text_length", 0) > 100)

    return min(score, 100), fields
