"""
Adapter for the user's existing tier2_gemini.py.

The adapter intentionally does not contain a second Gemini model.
It loads tier2_gemini.py from the project root and tries common public
entry-point names. If none exists, it returns a clear configuration error.

Important: quota/rate-limit errors are returned as unavailable; they are
never converted into FAKE evidence.
"""

import importlib
import inspect
import re


FUNCTION_NAMES = (
    "analyze_profile",
    "run_tier2",
    "tier2_analysis",
    "analyze_with_gemini",
    "gemini_analysis",
)


def _quota_error(exc):
    text = str(exc).lower()
    return any(x in text for x in (
        "429", "resource_exhausted", "quota", "rate limit",
        "too many requests", "exceeded your current quota",
    ))


def _call_compatible(fn, profile, tier1_result, quality, evidence_score):
    payload = {
        "profile": profile,
        "evidence": profile,
        "tier1_result": tier1_result,
        "tier1": tier1_result,
        "quality": quality,
        "evidence_score": evidence_score,
    }

    sig = inspect.signature(fn)
    params = sig.parameters

    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(**payload)

    kwargs = {}
    args = []

    for name, p in params.items():
        if p.kind in (inspect.Parameter.VAR_POSITIONAL,):
            continue
        if name in payload:
            kwargs[name] = payload[name]
        elif p.default is inspect.Parameter.empty:
            # Best-effort positional mapping for simple one/two argument APIs.
            if len(args) == 0:
                args.append(profile)
            elif len(args) == 1:
                args.append(tier1_result)

    return fn(*args, **kwargs)


def _normalize_response(raw):
    if raw is None:
        return {"status": "error", "reason": "Tier-2 returned None"}

    if isinstance(raw, dict):
        assessment = (
            raw.get("assessment")
            or raw.get("prediction")
            or raw.get("decision")
            or raw.get("tier2_assessment")
        )
        confidence = raw.get("confidence", raw.get("tier2_confidence", 0.0))
        risk = raw.get("risk", raw.get("tier2_risk"))

        try:
            confidence = float(confidence or 0.0)
        except Exception:
            confidence = 0.0

        return {
            "status": "success",
            "assessment": str(assessment or "UNCERTAIN"),
            "confidence": confidence,
            "risk": risk,
            "raw": raw,
        }

    text = str(raw)
    upper = text.upper()
    if "LIKELY_FAKE" in upper or "HIGH_RISK_FAKE" in upper:
        assessment = "LIKELY_FAKE"
    elif "LIKELY_REAL" in upper:
        assessment = "LIKELY_REAL"
    else:
        assessment = "UNCERTAIN"

    m = re.search(r"confidence\s*[:=]\s*([0-9.]+)", text, re.I)
    confidence = float(m.group(1)) if m else 0.0

    return {
        "status": "success",
        "assessment": assessment,
        "confidence": confidence,
        "risk": None,
        "raw": text,
    }


def run_tier2(profile, tier1_result, quality, evidence_score):
    try:
        module = importlib.import_module("tier2_gemini")
    except BaseException as exc:
        return {"status": "error", "reason": f"Could not import tier2_gemini.py: {exc}"}

    fn = None
    for name in FUNCTION_NAMES:
        candidate = getattr(module, name, None)
        if callable(candidate):
            fn = candidate
            break

    if fn is None:
        return {
            "status": "error",
            "reason": (
                "tier2_gemini.py loaded, but no supported entry point was found. "
                f"Expected one of: {', '.join(FUNCTION_NAMES)}"
            ),
        }

    try:
        raw = _call_compatible(fn, profile, tier1_result, quality, evidence_score)
        return _normalize_response(raw)
    except Exception as exc:
        if _quota_error(exc):
            return {
                "status": "unavailable",
                "reason": "Gemini API quota/rate limit reached",
                "error": str(exc),
            }
        return {
            "status": "error",
            "reason": f"Tier-2 execution failed: {exc}",
            "error": str(exc),
        }
