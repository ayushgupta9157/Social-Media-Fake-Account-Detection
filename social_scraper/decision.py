from .config import TIER1_THRESHOLD, TIER1_BORDERLINE, MIN_EVIDENCE_SCORE


def data_quality_assessment(evidence, features, evidence_score_value):
    important = [
        "followers_count", "friends_count", "statuses_count",
        "description", "profile_image_url",
    ]

    available = sum(
        1 for k in important
        if evidence.get(k) not in (None, "")
    )

    completeness = features.get("profile_completeness")
    try:
        completeness = float(completeness)
    except (TypeError, ValueError):
        completeness = 0.0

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
        "missing_important_fields": len(important) - available,
        "profile_completeness": completeness,
    }


def determine_escalation(tier1, quality):
    p = float(tier1["fake_probability"])
    score = float(quality["evidence_score"])

    if p >= TIER1_THRESHOLD:
        return {"tier2_required": True, "reason": "TIER-1 FAKE THRESHOLD EXCEEDED"}

    if TIER1_BORDERLINE <= p < TIER1_THRESHOLD:
        return {"tier2_required": True, "reason": "BORDERLINE TIER-1 PROBABILITY"}

    if score < MIN_EVIDENCE_SCORE:
        return {"tier2_required": True, "reason": "INSUFFICIENT PUBLIC EVIDENCE"}

    return {
        "tier2_required": False,
        "reason": "LOW TIER-1 FAKE PROBABILITY WITH SUFFICIENT EVIDENCE",
    }


def final_from_tier1(tier1):
    return "LIKELY_FAKE" if tier1["prediction"] == "FAKE" else "LIKELY_REAL"


def combine_tier2(tier1, tier2):
    """
    Tier-2 is authoritative only when it returned a valid structured assessment.
    An API/quota failure NEVER becomes evidence of fakery.
    """
    if not tier2 or tier2.get("status") != "success":
        return {
            "final_decision": "TIER2_UNAVAILABLE",
            "reason": tier2.get("reason", "Tier-2 unavailable") if tier2 else "Tier-2 unavailable",
        }

    assessment = str(tier2.get("assessment", "")).upper()
    confidence = float(tier2.get("confidence", 0.0) or 0.0)

    if assessment in {"LIKELY_FAKE", "FAKE", "HIGH_RISK_FAKE"} and confidence >= 0.65:
        return {"final_decision": "HIGH_RISK_FAKE", "reason": "Tier-2 corroborates fake signal"}

    if assessment in {"LIKELY_REAL", "REAL"} and confidence >= 0.65:
        return {"final_decision": "LIKELY_REAL", "reason": "Tier-2 corroborates real signal"}

    return {
        "final_decision": "REVIEW_REQUIRED",
        "reason": "Tier-2 returned an uncertain/low-confidence assessment",
    }
