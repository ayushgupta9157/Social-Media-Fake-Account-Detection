import argparse
import math
from pathlib import Path

from .config import (
    OUTPUT_DIR,
    SCREENSHOT_DIR,
    DEFAULT_MODEL,
    TIER1_THRESHOLD,
)

from .url_parser import analyze_url
from .fetchers import requests_fetch, playwright_fetch
from .evidence import extract_platform_evidence, evidence_score
from .features import build_tier1_features
from .tier1 import run_tier1
from .tier2 import run_tier2
from .decision import (
    data_quality_assessment,
    determine_escalation,
    final_from_tier1,
    combine_tier2,
)


from .output import save_outputs
from .utils import (
    normalize_input_url,
    profile_hash,
    print_section,
    print_field,
    now_utc,
)


# ============================================================================
# JSON SAFETY
# ============================================================================

def _json_safe(obj):
    if obj is None:
        return None

    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj

    if isinstance(obj, dict):
        return {
            str(k): _json_safe(v)
            for k, v in obj.items()
        }

    if isinstance(obj, (list, tuple)):
        return [
            _json_safe(v)
            for v in obj
        ]

    # numpy scalar
    try:
        if hasattr(obj, "item"):
            return _json_safe(obj.item())
    except Exception:
        pass

    # numpy array
    try:
        if hasattr(obj, "tolist"):
            return _json_safe(obj.tolist())
    except Exception:
        pass

    return obj


# ============================================================================
# SOURCE SELECTION
# ============================================================================

def _select_source(platform, username, url, req, pw):

    candidates = []

    for source_name, result in (
        ("requests", req),
        ("playwright", pw),
    ):

        if not result.get("success"):
            continue

        evidence = extract_platform_evidence(
            platform,
            username,
            url,
            result.get("html", ""),
            result.get("text", ""),
        )

        score, fields = evidence_score(evidence)

        candidates.append(
            (
                score,
                source_name,
                evidence,
                fields,
            )
        )

    if not candidates:
        return None, None, None, []

    # Prefer Playwright when scores are equal.
    candidates.sort(
        key=lambda x: (
            x[0],
            x[1] == "playwright",
        ),
        reverse=True,
    )

    score, source, evidence, fields = candidates[0]

    return (
        source,
        score,
        evidence,
        fields,
    )


# ============================================================================
# CORE ANALYSIS
# ============================================================================

def analyze_profile(url, model=None, verbose=False):
    """
    REAL V6 analysis pipeline.

    This function is used by BOTH:

        python run_scraper.py

    and:

        backendapi.py

    It returns a JSON-safe dictionary for the frontend.
    """

    model = model or str(DEFAULT_MODEL)

    url = normalize_input_url(url)

    # ------------------------------------------------------------------------
    # URL ANALYSIS
    # ------------------------------------------------------------------------

    info = analyze_url(url)

    platform = info["platform"]
    username = info["username"]

    if platform == "unknown":
        return {
            "system": {
                "name": "AUTOMATED HYBRID FAKE PROFILE DETECTION",
                "version": "V6",
                "timestamp_utc": now_utc(),
            },
            "input": info,
            "scraping": {
                "status": "UNSUPPORTED_PLATFORM",
                "reason": "Unsupported or unknown social-media platform.",
            },
            "profile": {},
            "profile_evidence": {},
            "tier1": {},
            "tier2": {
                "required": False,
            },
            "final_decision": "UNSUPPORTED_PLATFORM",
            "final_reason": "Unsupported or unknown platform.",
        }

    pid = profile_hash(url)

    screenshot_path = (
        SCREENSHOT_DIR / f"{pid}.png"
    )

    # ------------------------------------------------------------------------
    # REQUESTS
    # ------------------------------------------------------------------------

    req = requests_fetch(url)

    req_ev = extract_platform_evidence(
        platform,
        username,
        url,
        req.get("html", ""),
        req.get("text", ""),
    )

    req_score, req_fields = evidence_score(req_ev)

    # ------------------------------------------------------------------------
    # PLAYWRIGHT
    # ------------------------------------------------------------------------

    pw = playwright_fetch(
        url,
        screenshot_path,
    )

    # ------------------------------------------------------------------------
    # SELECT BEST EVIDENCE
    # ------------------------------------------------------------------------

    source, selected_score, evidence, selected_fields = _select_source(
        platform,
        username,
        url,
        req,
        pw,
    )

    # ------------------------------------------------------------------------
    # SCRAPING FAILURE
    # ------------------------------------------------------------------------

    if evidence is None:

        audit = {
            "system": {
                "name": "AUTOMATED HYBRID FAKE PROFILE DETECTION",
                "version": "V6",
                "timestamp_utc": now_utc(),
            },
            "input": info,
            "scraping": {
                "status": "SCRAPING_FAILED",
                "selected_source": None,
                "evidence_score": 0,
                "reason": "No usable public response.",
            },
            "profile_evidence": {},
            "final_decision": "INSUFFICIENT_EVIDENCE",
            "final_reason": "No usable public response.",
        }

        evidence_path, audit_path = save_outputs(
            OUTPUT_DIR,
            pid,
            {},
            audit,
        )

        return _json_safe({
            "system": audit["system"],
            "input": info,

            "profile": {},

            "scraping": {
                "status": "SCRAPING_FAILED",
                "reason": "No usable public response.",
                "evidence_score": 0,
                "source": None,
                "requests_status": req.get("status_code"),
                "playwright_status": pw.get("status_code"),
                "screenshot": pw.get("screenshot"),
            },

            "tier1": {},

            "tier2": {
                "required": False,
                "status": "not_run",
            },

            "final_decision": "INSUFFICIENT_EVIDENCE",

            "final_reason": (
                "No usable public response."
            ),

            "outputs": {
                "evidence_json": str(evidence_path),
                "audit_json": str(audit_path),
            },
        })

    # ------------------------------------------------------------------------
    # SCRAPING VALIDATION
    # ------------------------------------------------------------------------

    scraping_success = selected_score >= 50

    scraping_reason = (
        f"Evidence score acceptable: {selected_score}/100."
        if scraping_success
        else
        f"Evidence score too low: {selected_score}/100."
    )

    # ------------------------------------------------------------------------
    # INSUFFICIENT EVIDENCE
    # ------------------------------------------------------------------------

    if not scraping_success:

        audit = {
            "system": {
                "name": "AUTOMATED HYBRID FAKE PROFILE DETECTION",
                "version": "V6",
                "timestamp_utc": now_utc(),
            },

            "input": info,

            "scraping": {
                "selected_source": source,
                "evidence_score": selected_score,
                "evidence_fields": selected_fields,
                "status": "SCRAPING_INSUFFICIENT",
                "reason": scraping_reason,
            },

            "profile_evidence": _json_safe(evidence),

            "final_decision": "INSUFFICIENT_EVIDENCE",

            "final_reason": scraping_reason,
        }

        evidence_path, audit_path = save_outputs(
            OUTPUT_DIR,
            pid,
            _json_safe(evidence),
            audit,
        )

        return _json_safe({
            "system": audit["system"],
            "input": info,

            "profile": evidence,

            "profile_evidence": evidence,

            "scraping": {
                "status": "SCRAPING_INSUFFICIENT",
                "reason": scraping_reason,
                "evidence_score": selected_score,
                "source": source,
                "requests_status": req.get("status_code"),
                "playwright_status": pw.get("status_code"),
                "screenshot": pw.get("screenshot"),
            },

            "tier1": {},

            "tier2": {
                "required": False,
                "status": "not_run",
            },

            "final_decision": "INSUFFICIENT_EVIDENCE",

            "final_reason": scraping_reason,

            "outputs": {
                "evidence_json": str(evidence_path),
                "audit_json": str(audit_path),
            },
        })

    # =========================================================================
    # TIER 1 FEATURES
    # =========================================================================

    feature_df, feature_dict = build_tier1_features(
        evidence
    )

    quality = data_quality_assessment(
        evidence,
        feature_dict,
        selected_score,
    )

    # =========================================================================
    # TIER 1
    # =========================================================================

    try:

        tier1 = run_tier1(
            feature_df,
            model,
        )

    except Exception as exc:

        audit = {
            "system": {
                "name": "AUTOMATED HYBRID FAKE PROFILE DETECTION",
                "version": "V6",
                "timestamp_utc": now_utc(),
            },

            "input": info,

            "scraping": {
                "selected_source": source,
                "evidence_score": selected_score,
                "evidence_fields": selected_fields,
                "status": "SCRAPING_SUCCESS",
            },

            "profile_evidence": _json_safe(evidence),

            "tier1_error": str(exc),

            "data_quality": quality,

            "final_decision": "MODEL_ERROR",

            "final_reason": str(exc),
        }

        evidence_path, audit_path = save_outputs(
            OUTPUT_DIR,
            pid,
            _json_safe(evidence),
            audit,
        )

        return _json_safe({
            "system": audit["system"],
            "input": info,

            "profile": evidence,

            "scraping": {
                "status": "SCRAPING_SUCCESS",
                "reason": scraping_reason,
                "evidence_score": selected_score,
                "source": source,
                "requests_status": req.get("status_code"),
                "playwright_status": pw.get("status_code"),
                "screenshot": pw.get("screenshot"),
            },

            "tier1": {
                "status": "error",
                "error": str(exc),
            },

            "tier2": {
                "required": False,
                "status": "not_run",
            },

            "final_decision": "MODEL_ERROR",

            "final_reason": str(exc),

            "outputs": {
                "evidence_json": str(evidence_path),
                "audit_json": str(audit_path),
            },
        })

    # =========================================================================
    # TIER 2 DECISION
    # =========================================================================

    escalation = determine_escalation(
        tier1,
        quality,
    )

    tier2 = None

    final_decision = final_from_tier1(
        tier1
    )

    final_reason = (
        "Tier-1 probability is low and evidence is sufficient."
    )

    # =========================================================================
    # TIER 2 GEMINI
    # =========================================================================

    if escalation["tier2_required"]:

        try:

            tier2 = run_tier2(
                _json_safe(evidence),
                tier1,
                quality,
                selected_score,
            )

        except Exception as exc:

            tier2 = {
                "status": "error",
                "assessment": None,
                "confidence": None,
                "reason": str(exc),
            }

        if tier2.get("status") == "success":

            combined = combine_tier2(
                tier1,
                tier2,
            )

            final_decision = combined[
                "final_decision"
            ]

            final_reason = combined[
                "reason"
            ]

        else:

            # Do NOT manufacture a fake verdict.
            final_decision = "TIER2_UNAVAILABLE"

            final_reason = tier2.get(
                "reason",
                "Tier-2 unavailable.",
            )

    # =========================================================================
    # FRONTEND RESPONSE
    # =========================================================================

    response = {

        "system": {
            "name": "AUTOMATED HYBRID FAKE PROFILE DETECTION",
            "version": "V6",
            "timestamp_utc": now_utc(),
        },

        # ---------------------------------------------------------------------
        # URL
        # ---------------------------------------------------------------------

        "input": info,

        "url": url,

        "platform": platform,

        "username": username,

        # ---------------------------------------------------------------------
        # PROFILE
        # ---------------------------------------------------------------------

        "profile": evidence,

        "profile_evidence": evidence,

        # ---------------------------------------------------------------------
        # SCRAPING
        # ---------------------------------------------------------------------

        "scraping": {

            "status": "SCRAPING_SUCCESS",

            "reason": scraping_reason,

            "evidence_score": selected_score,

            "source": source,

            "requests_status": req.get(
                "status_code"
            ),

            "requests_final_url": req.get(
                "final_url"
            ),

            "requests_evidence_score": req_score,

            "playwright_status": pw.get(
                "status_code"
            ),

            "playwright_final_url": pw.get(
                "final_url"
            ),

            "screenshot": pw.get(
                "screenshot"
            ),

            "evidence_fields": selected_fields,
        },

        # ---------------------------------------------------------------------
        # DATA QUALITY
        # ---------------------------------------------------------------------

        "data_quality": quality,

        # ---------------------------------------------------------------------
        # TIER 1
        # ---------------------------------------------------------------------

        "tier1": {

            **tier1,

            "status": "success",

            "features": feature_dict,

            "feature_count": len(
                feature_df.columns
            ),

            "expected_features": 42,

            "prediction": tier1.get(
                "prediction"
            ),

            "fake_probability": tier1.get(
                "fake_probability"
            ),

            "real_probability": tier1.get(
                "real_probability"
            ),

            "threshold": tier1.get(
                "threshold"
            ),

            "model": tier1.get(
                "model"
            ),
        },

        # ---------------------------------------------------------------------
        # TIER 2
        # ---------------------------------------------------------------------

        "tier2": (
            {
                **_json_safe(tier2),
                "required": True,
            }
            if tier2 is not None
            else
            {
                "required": False,
                "status": "not_required",
                "reason": escalation["reason"],
            }
        ),

        "tier2_required": escalation[
            "tier2_required"
        ],

        "tier2_escalation_reason": escalation[
            "reason"
        ],

        # ---------------------------------------------------------------------
        # FINAL
        # ---------------------------------------------------------------------

        "final_decision": final_decision,

        "final_reason": final_reason,

        "decision": final_decision,

        "reason": final_reason,
    }

    # =========================================================================
    # SAVE AUDIT
    # =========================================================================

    audit = {

        "system": response["system"],

        "input": info,

        "scraping": response[
            "scraping"
        ],

        "profile_evidence": _json_safe(
            evidence
        ),

        "tier1": _json_safe({
            **tier1,
            "features": feature_dict,
        }),

        "data_quality": _json_safe(
            quality
        ),

        "tier2": _json_safe(
            response["tier2"]
        ),

        "final_decision": final_decision,

        "final_reason": final_reason,
    }

    evidence_path, audit_path = save_outputs(
        OUTPUT_DIR,
        pid,
        _json_safe(evidence),
        _json_safe(audit),
    )

    response["outputs"] = {
        "evidence_json": str(
            evidence_path
        ),
        "audit_json": str(
            audit_path
        ),
    }

    return _json_safe(response)


# ============================================================================
# CLI
# ============================================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "V6 hybrid public social-profile detector"
        )
    )

    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
    )

    parser.add_argument(
        "--url",
        default=None,
    )

    args = parser.parse_args()

    print("=" * 80)
    print(
        "AUTOMATED HYBRID FAKE PROFILE DETECTION"
    )
    print(
        "PUBLIC SOCIAL-MEDIA PROFILE SCRAPER V6"
    )
    print("=" * 80)

    raw_url = (
        args.url
        or input(
            "\nEnter a public social-media profile URL:\n> "
        ).strip()
    )

    result = analyze_profile(
        raw_url,
        model=args.model,
    )

    # ------------------------------------------------------------------------
    # CLI DISPLAY
    # ------------------------------------------------------------------------

    print_section("[RESULT]")

    print_field(
        "Platform",
        result.get("platform"),
    )

    print_field(
        "Username",
        result.get("username"),
    )

    scraping = result.get(
        "scraping",
        {},
    )

    print_field(
        "Evidence score",
        scraping.get(
            "evidence_score"
        ),
    )

    profile = result.get(
        "profile",
        {},
    )

    print_section("[PROFILE EVIDENCE]")

    for key in [
        "name",
        "screen_name",
        "description",
        "location",
        "followers_count",
        "friends_count",
        "statuses_count",
        "profile_image_url",
        "verified",
        "protected",
    ]:
        print_field(
            key,
            profile.get(key),
        )

    tier1 = result.get(
        "tier1",
        {},
    )

    print_section("[TIER-1]")

    print_field(
        "Prediction",
        tier1.get("prediction"),
    )

    print_field(
        "P(Fake)",
        tier1.get("fake_probability"),
    )

    print_field(
        "P(Real)",
        tier1.get("real_probability"),
    )

    tier2 = result.get(
        "tier2",
        {},
    )

    print_section("[TIER-2]")

    print_field(
        "Required",
        tier2.get("required"),
    )

    print_field(
        "Status",
        tier2.get("status"),
    )

    print_field(
        "Assessment",
        tier2.get("assessment"),
    )

    print_field(
        "Confidence",
        tier2.get("confidence"),
    )

    print_section("[FINAL DECISION]")

    print(
        result.get(
            "final_decision"
        )
    )

    print(
        "Reason:",
        result.get(
            "final_reason"
        ),
    )

    print_section("[OUTPUT]")

    outputs = result.get(
        "outputs",
        {},
    )

    print_field(
        "Evidence JSON",
        outputs.get(
            "evidence_json"
        ),
    )

    print_field(
        "Complete audit",
        outputs.get(
            "audit_json"
        ),
    )

    print_field(
        "Screenshot",
        scraping.get(
            "screenshot"
        ),
    )

    print(
        "\n" + "=" * 80
    )

    print(
        "V6 SCRAPING + TIER-1 + TIER-2 PIPELINE COMPLETE"
    )

    print(
        "=" * 80
    )


if __name__ == "__main__":
    main()