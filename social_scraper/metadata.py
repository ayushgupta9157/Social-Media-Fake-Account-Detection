import html as html_lib
import json
import re
from .utils import clean_text


def extract_meta_tags(html):
    result = {}
    if not html:
        return result

    patterns = [
        r'<meta[^>]+(?:name|property)=["\']([^"\']+)["\'][^>]+content=["\']([^"\']*)["\']',
        r'<meta[^>]+content=["\']([^"\']*)["\'][^>]+(?:name|property)=["\']([^"\']+)["\']',
    ]

    for i, pattern in enumerate(patterns):
        for match in re.finditer(pattern, html, re.I | re.S):
            if i == 0:
                key, value = match.group(1), match.group(2)
            else:
                value, key = match.group(1), match.group(2)
            key = clean_text(html_lib.unescape(key)).lower()
            value = clean_text(html_lib.unescape(value))
            if key and value and key not in result:
                result[key] = value

    return result


def extract_title(html):
    m = re.search(r"<title[^>]*>(.*?)</title>", html or "", re.I | re.S)
    if not m:
        return ""
    return clean_text(re.sub(r"<[^>]+>", " ", html_lib.unescape(m.group(1))))


def extract_json_ld(html):
    out = []
    for raw in re.findall(
        r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
        html or "", re.I | re.S
    ):
        try:
            parsed = json.loads(raw.strip())
            if isinstance(parsed, list):
                out.extend(parsed)
            else:
                out.append(parsed)
        except Exception:
            continue
    return out


def find_image_from_metadata(meta):
    for key in ("og:image", "twitter:image", "twitter:image:src"):
        if meta.get(key):
            return meta[key]
    return ""


def metadata_bundle(html):
    meta = extract_meta_tags(html)
    return {
        "meta": meta,
        "title": extract_title(html),
        "json_ld": extract_json_ld(html),
        "image": find_image_from_metadata(meta),
    }
