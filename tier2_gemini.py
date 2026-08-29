# ================================================================
# AUTOMATED HYBRID FAKE PROFILE DETECTION
# TIER-2 GEMINI 3.6 FLASH
#
# PROJECT:
#   Tier-1  -> XGBoost V2
#   Tier-2  -> Gemini 3.6 Flash
#   Final   -> Hybrid Risk Decision
#
# ================================================================

import os
import json
import time
import warnings
import argparse

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ================================================================
# CONFIGURATION
# ================================================================

PREDICTIONS_FILE = "predictions.csv"

# IMPORTANT:
# This must be the SAME profile CSV used to create predictions.csv.
DEFAULT_PROFILE_FILE = "real_users.csv"

OUTPUT_CSV = "tier2_results.csv"
OUTPUT_JSON = "tier2_results.json"

# Tier-1 escalation threshold
TIER1_THRESHOLD = 0.65

# ================================================================
# GEMINI 3.6 FLASH
# ================================================================

GEMINI_MODEL = "gemini-3.6-flash"

# ---------------------------------------------------------------
# TEST MODE
# ---------------------------------------------------------------
#
# IMPORTANT:
# Start with 10 profiles.
#
# After successful testing:
#
# TEST_MODE = False
#
# Then the complete Tier-2 dataset will be processed.
# ---------------------------------------------------------------

TEST_MODE = False

TEST_LIMIT = None
# Delay between Gemini calls
REQUEST_DELAY = 1.0

# Retry count
MAX_RETRIES = 3


# ================================================================
# GEMINI SDK
# ================================================================

try:

    from google import genai

except ImportError:

    print("=" * 80)
    print("ERROR: google-genai package is not installed")
    print("=" * 80)

    print()
    print("Run:")
    print()
    print("pip install -U google-genai")
    print()

    raise SystemExit(1)


# ================================================================
# GEMINI CLIENT
# ================================================================

def create_gemini_client():

    api_key = os.getenv(
        "GEMINI_API_KEY"
    )

    if not api_key:

        print("=" * 80)
        print("ERROR: GEMINI_API_KEY NOT FOUND")
        print("=" * 80)

        print()
        print("PowerShell:")
        print()
        print('$env:GEMINI_API_KEY="YOUR_API_KEY"')
        print()

        print("Then run:")
        print()
        print("python tier2_gemini.py")
        print()

        raise SystemExit(1)

    client = genai.Client(
        api_key=api_key
    )

    return client


# ================================================================
# SAFE VALUE
# ================================================================

def safe_value(value):

    if value is None:
        return None

    try:

        if pd.isna(value):
            return None

    except Exception:
        pass

    if isinstance(
        value,
        np.integer
    ):

        return int(value)

    if isinstance(
        value,
        np.floating
    ):

        return float(value)

    if isinstance(
        value,
        np.bool_
    ):

        return bool(value)

    return value


# ================================================================
# SAFE TEXT
# ================================================================

def safe_text(value):

    if value is None:
        return ""

    try:

        if pd.isna(value):
            return ""

    except Exception:
        pass

    return str(value).strip()


# ================================================================
# LOAD PREDICTIONS
# ================================================================

def load_predictions():

    print("\n[1] LOADING TIER-1 PREDICTIONS")
    print("-" * 80)

    if not os.path.exists(
        PREDICTIONS_FILE
    ):

        raise FileNotFoundError(
            f"Missing file: {PREDICTIONS_FILE}"
        )

    predictions = pd.read_csv(
        PREDICTIONS_FILE
    )

    required = [
        "fake_probability",
        "real_probability",
        "prediction"
    ]

    missing = [
        col
        for col in required
        if col not in predictions.columns
    ]

    if missing:

        raise RuntimeError(
            "Missing columns in predictions.csv: "
            + ", ".join(missing)
        )

    predictions[
        "fake_probability"
    ] = pd.to_numeric(
        predictions[
            "fake_probability"
        ],
        errors="coerce"
    )

    print(
        f"Prediction rows: {len(predictions)}"
    )

    return predictions


# ================================================================
# LOAD PROFILE DATA
# ================================================================

def load_profiles(
    filename
):

    print("\n[2] LOADING PROFILE DATA")
    print("-" * 80)

    if not os.path.exists(
        filename
    ):

        raise FileNotFoundError(
            f"Missing profile file: {filename}"
        )

    profiles = pd.read_csv(
        filename
    )

    print(
        f"Profile rows: {len(profiles)}"
    )

    return profiles


# ================================================================
# BUILD PROFILE EVIDENCE
# ================================================================

def build_profile_evidence(
    row
):

    evidence = {}

    # ------------------------------------------------------------
    # BASIC PROFILE INFORMATION
    # ------------------------------------------------------------

    basic_columns = [

        "name",
        "screen_name",
        "description",
        "location",
        "created_at"
    ]

    for column in basic_columns:

        if column in row.index:

            evidence[column] = safe_value(
                row[column]
            )

    # ------------------------------------------------------------
    # ACCOUNT METRICS
    # ------------------------------------------------------------

    metric_columns = [

        "statuses_count",
        "followers_count",
        "friends_count",
        "favourites_count",
        "listed_count"
    ]

    for column in metric_columns:

        if column in row.index:

            evidence[column] = safe_value(
                row[column]
            )

    # ------------------------------------------------------------
    # ACCOUNT SETTINGS
    # ------------------------------------------------------------

    setting_columns = [

        "default_profile",
        "default_profile_image",
        "geo_enabled",
        "profile_background_tile",
        "protected",
        "verified"
    ]

    for column in setting_columns:

        if column in row.index:

            evidence[column] = safe_value(
                row[column]
            )

    # ------------------------------------------------------------
    # IMAGE AVAILABILITY
    # ------------------------------------------------------------

    image_columns = [

        "profile_image_url",
        "profile_banner_url",
        "profile_image_url_https",
        "profile_background_image_url",
        "profile_background_image_url_https"
    ]

    for column in image_columns:

        if column in row.index:

            value = row[column]

            if value is None:

                evidence[
                    column + "_present"
                ] = False

            else:

                try:

                    if pd.isna(value):

                        evidence[
                            column + "_present"
                        ] = False

                    else:

                        evidence[
                            column + "_present"
                        ] = (
                            len(
                                str(value).strip()
                            ) > 0
                        )

                except Exception:

                    evidence[
                        column + "_present"
                    ] = False

    return evidence


# ================================================================
# CALCULATE BEHAVIORAL FEATURES
# ================================================================

def calculate_behavioral_features(
    row
):

    def get_number(
        column
    ):

        if column not in row.index:

            return 0.0

        value = pd.to_numeric(
            row[column],
            errors="coerce"
        )

        if pd.isna(value):

            return 0.0

        return max(
            float(value),
            0.0
        )

    statuses = get_number(
        "statuses_count"
    )

    followers = get_number(
        "followers_count"
    )

    friends = get_number(
        "friends_count"
    )

    favourites = get_number(
        "favourites_count"
    )

    listed = get_number(
        "listed_count"
    )

    # ------------------------------------------------------------
    # ACCOUNT AGE
    # ------------------------------------------------------------

    account_age_days = 0.0

    if "created_at" in row.index:

        try:

            created = pd.to_datetime(
                row["created_at"],
                errors="coerce",
                utc=True
            )

            reference = pd.Timestamp(
                "2015-12-31",
                tz="UTC"
            )

            if not pd.isna(created):

                account_age_days = max(
                    0.0,
                    float(
                        (
                            reference
                            -
                            created
                        ).days
                    )
                )

        except Exception:

            account_age_days = 0.0

    # ------------------------------------------------------------
    # BEHAVIORAL FEATURES
    # ------------------------------------------------------------

    features = {

        "followers_count":
            followers,

        "friends_count":
            friends,

        "statuses_count":
            statuses,

        "favourites_count":
            favourites,

        "listed_count":
            listed,

        "follower_following_ratio":
            followers /
            (friends + 1),

        "statuses_per_friend":
            statuses /
            (friends + 1),

        "favourites_per_status":
            favourites /
            (statuses + 1),

        "followers_per_status":
            followers /
            (statuses + 1),

        "account_age_days":
            account_age_days,

        "statuses_per_day":
            statuses /
            (account_age_days + 1),

        "followers_per_day":
            followers /
            (account_age_days + 1),

        "friends_per_day":
            friends /
            (account_age_days + 1),

        "log_followers":
            float(
                np.log1p(
                    followers
                )
            ),

        "log_friends":
            float(
                np.log1p(
                    friends
                )
            ),

        "log_statuses":
            float(
                np.log1p(
                    statuses
                )
            ),

        "log_favourites":
            float(
                np.log1p(
                    favourites
                )
            )
    }

    return features


# ================================================================
# CREATE GEMINI PROMPT
# ================================================================

def create_gemini_prompt(
    profile
):

    profile_json = json.dumps(
        profile,
        indent=2,
        ensure_ascii=False
    )

    prompt = f"""
You are the Tier-2 semantic and behavioral analysis
component of a hybrid fake social-media profile detection
system.

The system has two stages.

TIER-1:
XGBoost machine-learning model.

TIER-2:
Gemini 3.6 Flash semantic and behavioral reasoning.

The profile below has already been flagged by Tier-1 with
a fake probability of at least 0.65.

Your task is NOT to blindly agree with Tier-1.

Instead, independently examine the available profile evidence.

Analyze:

1. Profile completeness
2. Account age
3. Follower/following relationship
4. Posting activity
5. Favourite activity
6. Username structure
7. Biography characteristics
8. Profile image availability
9. Banner/background availability
10. Verified/protected/default-profile indicators
11. Internal consistency between profile attributes
12. Suspicious combinations of behavioral signals

IMPORTANT:

A missing value by itself is NOT proof of a fake profile.

A name by itself is NOT evidence of a fake profile.

A location by itself is NOT evidence of a fake profile.

Do not infer sensitive personal attributes.

Do not identify or accuse a real person.

Do not claim certainty when the evidence is ambiguous.

The Tier-1 model deliberately removed these leakage-prone
features:

- has_url
- lang
- time_zone
- utc_offset

Do not use those removed fields as evidence.

PROFILE:

{profile_json}

Return ONLY valid JSON.

Use exactly this structure:

{{
    "assessment": "LIKELY_FAKE",
    "confidence": 0.90,
    "risk_score": 90,
    "behavioral_signals": [
        "signal 1",
        "signal 2"
    ],
    "positive_signals": [
        "signal supporting authenticity"
    ],
    "suspicious_signals": [
        "signal supporting possible fake behavior"
    ],
    "explanation": "Evidence-based explanation.",
    "recommended_action": "ESCALATE"
}}

Allowed assessment values:

LIKELY_FAKE
LIKELY_REAL
UNCERTAIN

Allowed recommended_action values:

ESCALATE
REVIEW
ACCEPT

confidence:
0.0 to 1.0

risk_score:
0 to 100
"""

    return prompt


# ================================================================
# PARSE GEMINI RESPONSE
# ================================================================

def parse_gemini_response(
    text
):

    text = str(
        text
    ).strip()

    # ------------------------------------------------------------
    # Remove markdown fences
    # ------------------------------------------------------------

    if text.startswith(
        "```"
    ):

        lines = text.splitlines()

        if len(lines) >= 3:

            lines = lines[1:-1]

            text = "\n".join(
                lines
            )

    # ------------------------------------------------------------
    # Extract JSON
    # ------------------------------------------------------------

    start = text.find(
        "{"
    )

    end = text.rfind(
        "}"
    )

    if start == -1 or end == -1:

        raise ValueError(
            "Gemini response did not contain JSON."
        )

    json_text = text[
        start:end + 1
    ]

    result = json.loads(
        json_text
    )

    # ------------------------------------------------------------
    # Assessment
    # ------------------------------------------------------------

    assessment = str(
        result.get(
            "assessment",
            "UNCERTAIN"
        )
    ).upper()

    allowed_assessments = [

        "LIKELY_FAKE",
        "LIKELY_REAL",
        "UNCERTAIN"
    ]

    if assessment not in allowed_assessments:

        assessment = "UNCERTAIN"

    # ------------------------------------------------------------
    # Action
    # ------------------------------------------------------------

    action = str(
        result.get(
            "recommended_action",
            "REVIEW"
        )
    ).upper()

    allowed_actions = [

        "ESCALATE",
        "REVIEW",
        "ACCEPT"
    ]

    if action not in allowed_actions:

        action = "REVIEW"

    # ------------------------------------------------------------
    # Confidence
    # ------------------------------------------------------------

    try:

        confidence = float(
            result.get(
                "confidence",
                0.0
            )
        )

    except Exception:

        confidence = 0.0

    confidence = min(
        max(
            confidence,
            0.0
        ),
        1.0
    )

    # ------------------------------------------------------------
    # Risk
    # ------------------------------------------------------------

    try:

        risk_score = float(
            result.get(
                "risk_score",
                50
            )
        )

    except Exception:

        risk_score = 50.0

    risk_score = min(
        max(
            risk_score,
            0.0
        ),
        100.0
    )

    # ------------------------------------------------------------
    # Lists
    # ------------------------------------------------------------

    behavioral_signals = result.get(
        "behavioral_signals",
        []
    )

    positive_signals = result.get(
        "positive_signals",
        []
    )

    suspicious_signals = result.get(
        "suspicious_signals",
        []
    )

    if not isinstance(
        behavioral_signals,
        list
    ):

        behavioral_signals = []

    if not isinstance(
        positive_signals,
        list
    ):

        positive_signals = []

    if not isinstance(
        suspicious_signals,
        list
    ):

        suspicious_signals = []

    # ------------------------------------------------------------
    # Explanation
    # ------------------------------------------------------------

    explanation = str(
        result.get(
            "explanation",
            ""
        )
    )

    return {

        "assessment":
            assessment,

        "confidence":
            confidence,

        "risk_score":
            risk_score,

        "behavioral_signals":
            behavioral_signals,

        "positive_signals":
            positive_signals,

        "suspicious_signals":
            suspicious_signals,

        "explanation":
            explanation,

        "recommended_action":
            action
    }


# ================================================================
# CALL GEMINI 3.6 FLASH
# ================================================================

def call_gemini(
    client,
    profile
):

    prompt = create_gemini_prompt(
        profile
    )

    for attempt in range(
        1,
        MAX_RETRIES + 1
    ):

        try:

            response = (
                client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=prompt
                )
            )

            if not response.text:

                raise ValueError(
                    "Gemini returned an empty response."
                )

            return parse_gemini_response(
                response.text
            )

        except Exception as error:

            print(
                f"    Gemini attempt "
                f"{attempt}/{MAX_RETRIES} failed:"
            )

            print(
                f"    {error}"
            )

            if attempt < MAX_RETRIES:

                time.sleep(
                    attempt * 2
                )

    # ------------------------------------------------------------
    # Fallback
    # ------------------------------------------------------------

    return {

        "assessment":
            "UNCERTAIN",

        "confidence":
            0.0,

        "risk_score":
            50.0,

        "behavioral_signals":
            [],

        "positive_signals":
            [],

        "suspicious_signals":
            [],

        "explanation":
            "Gemini analysis failed after retries.",

        "recommended_action":
            "REVIEW"
    }


# ================================================================
# HYBRID DECISION
# ================================================================

def hybrid_decision(
    tier1_probability,
    tier2
):

    tier2_risk = float(
        tier2[
            "risk_score"
        ]
    )

    tier2_assessment = (
        tier2[
            "assessment"
        ]
    )

    tier2_confidence = float(
        tier2[
            "confidence"
        ]
    )

    # ------------------------------------------------------------
    # Semantic risk
    # ------------------------------------------------------------

    if tier2_assessment == "LIKELY_FAKE":

        semantic_risk = (
            50
            +
            50 * tier2_confidence
        )

    elif tier2_assessment == "LIKELY_REAL":

        semantic_risk = (
            50
            -
            50 * tier2_confidence
        )

    else:

        semantic_risk = 50.0

    # ------------------------------------------------------------
    # Hybrid score
    #
    # Tier-1 remains dominant.
    # ------------------------------------------------------------

    hybrid_score = (

        0.65
        *
        (
            tier1_probability
            *
            100
        )

        +

        0.35
        *
        tier2_risk
    )

    # ------------------------------------------------------------
    # Final decision
    # ------------------------------------------------------------

    if hybrid_score >= 75:

        final_decision = (
            "HIGH_RISK_FAKE"
        )

    elif hybrid_score >= 55:

        final_decision = (
            "REVIEW"
        )

    else:

        final_decision = (
            "LOW_RISK"
        )

    return {

        "semantic_risk":
            round(
                semantic_risk,
                2
            ),

        "hybrid_score":
            round(
                hybrid_score,
                2
            ),

        "final_decision":
            final_decision
    }


# ================================================================
# MAIN
# ================================================================

def main():

    print("=" * 80)
    print("AUTOMATED HYBRID FAKE PROFILE DETECTION")
    print("TIER-2 GEMINI 3.6 FLASH")
    print("=" * 80)

    # ------------------------------------------------------------
    # GEMINI
    # ------------------------------------------------------------

    print("\n[1] INITIALIZING GEMINI")
    print("-" * 80)

    client = create_gemini_client()

    print(
        "Gemini client initialized successfully."
    )

    print(
        f"Model: {GEMINI_MODEL}"
    )

    # ------------------------------------------------------------
    # PREDICTIONS
    # ------------------------------------------------------------

    predictions = (
        load_predictions()
    )

    # ------------------------------------------------------------
    # PROFILE FILE ARGUMENT
    # ------------------------------------------------------------

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--profiles",
        default=DEFAULT_PROFILE_FILE,
        help="Original profile CSV"
    )

    args = parser.parse_args()

    profiles = load_profiles(
        args.profiles
    )

    # ------------------------------------------------------------
    # CHECK ROW COUNT
    # ------------------------------------------------------------

    if len(profiles) != len(
        predictions
    ):

        raise RuntimeError(
            "\n\nERROR:\n"
            "predictions.csv and profile CSV "
            "must contain the same number of rows.\n\n"
            f"predictions.csv: {len(predictions)}\n"
            f"profile CSV:     {len(profiles)}\n"
        )

    profiles = profiles.reset_index(
        drop=True
    )

    predictions = predictions.reset_index(
        drop=True
    )

    # ------------------------------------------------------------
    # TIER-2 FILTER
    # ------------------------------------------------------------

    tier2_mask = (

        predictions[
            "fake_probability"
        ]

        >=

        TIER1_THRESHOLD
    )

    tier2_indexes = (
        predictions.index[
            tier2_mask
        ]
        .tolist()
    )

    print("\n[3] TIER-1 ESCALATION")
    print("-" * 80)

    print(
        f"Tier-1 threshold: "
        f"{TIER1_THRESHOLD}"
    )

    print(
        f"Total profiles: "
        f"{len(predictions)}"
    )

    print(
        f"Tier-2 candidates: "
        f"{len(tier2_indexes)}"
    )

    print(
        f"Not escalated: "
        f"{len(predictions) - len(tier2_indexes)}"
    )

    # ------------------------------------------------------------
    # TEST MODE
    # ------------------------------------------------------------

    if TEST_MODE:

        tier2_indexes = (
            tier2_indexes[
                :TEST_PROFILE_COUNT
            ]
        )

        print()
        print(
            "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
        )

        print(
            f"TEST MODE ENABLED"
        )

        print(
            f"Only first "
            f"{len(tier2_indexes)} "
            f"Tier-2 profiles will be analyzed."
        )

        print(
            "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
        )

    else:

        print()
        print(
            "FULL MODE ENABLED"
        )

        print(
            f"Gemini will analyze "
            f"{len(tier2_indexes)} profiles."
        )

    # ------------------------------------------------------------
    # NO PROFILES
    # ------------------------------------------------------------

    if len(tier2_indexes) == 0:

        print(
            "\nNo profiles require Tier-2."
        )

        return

    # ------------------------------------------------------------
    # PROCESS
    # ------------------------------------------------------------

    print("\n[4] STARTING GEMINI 3.6 FLASH ANALYSIS")
    print("-" * 80)

    results = []

    total = len(
        tier2_indexes
    )

    for position, index in enumerate(
        tier2_indexes,
        start=1
    ):

        profile_row = (
            profiles.loc[index]
        )

        prediction_row = (
            predictions.loc[index]
        )

        name = safe_text(
            profile_row.get(
                "name",
                ""
            )
        )

        screen_name = safe_text(
            profile_row.get(
                "screen_name",
                ""
            )
        )

        tier1_probability = float(
            prediction_row[
                "fake_probability"
            ]
        )

        print()
        print(
            "=" * 70
        )

        print(
            f"PROFILE {position}/{total}"
        )

        print(
            f"Name        : {name}"
        )

        print(
            f"Screen name : {screen_name}"
        )

        print(
            f"Tier-1 P(Fake): "
            f"{tier1_probability:.6f}"
        )

        # --------------------------------------------------------
        # BUILD EVIDENCE
        # --------------------------------------------------------

        evidence = (
            build_profile_evidence(
                profile_row
            )
        )

        behavioral = (
            calculate_behavioral_features(
                profile_row
            )
        )

        evidence[
            "behavioral_features"
        ] = behavioral

        # --------------------------------------------------------
        # GEMINI
        # --------------------------------------------------------

        tier2 = call_gemini(
            client,
            evidence
        )

        # --------------------------------------------------------
        # HYBRID
        # --------------------------------------------------------

        hybrid = hybrid_decision(
            tier1_probability,
            tier2
        )

        print(
            f"Tier-2 assessment: "
            f"{tier2['assessment']}"
        )

        print(
            f"Tier-2 confidence: "
            f"{tier2['confidence']:.4f}"
        )

        print(
            f"Tier-2 risk: "
            f"{tier2['risk_score']:.2f}"
        )

        print(
            f"Hybrid score: "
            f"{hybrid['hybrid_score']:.2f}"
        )

        print(
            f"FINAL DECISION: "
            f"{hybrid['final_decision']}"
        )

        # --------------------------------------------------------
        # RESULT
        # --------------------------------------------------------

        result = {

            "row_index":
                int(index),

            "name":
                name,

            "screen_name":
                screen_name,

            "tier1_fake_probability":
                tier1_probability,

            "tier1_threshold":
                TIER1_THRESHOLD,

            "tier1_prediction":
                "FAKE",

            "tier2_model":
                GEMINI_MODEL,

            "tier2_assessment":
                tier2[
                    "assessment"
                ],

            "tier2_confidence":
                tier2[
                    "confidence"
                ],

            "tier2_risk_score":
                tier2[
                    "risk_score"
                ],

            "behavioral_signals":
                json.dumps(
                    tier2[
                        "behavioral_signals"
                    ],
                    ensure_ascii=False
                ),

            "positive_signals":
                json.dumps(
                    tier2[
                        "positive_signals"
                    ],
                    ensure_ascii=False
                ),

            "suspicious_signals":
                json.dumps(
                    tier2[
                        "suspicious_signals"
                    ],
                    ensure_ascii=False
                ),

            "tier2_explanation":
                tier2[
                    "explanation"
                ],

            "tier2_recommended_action":
                tier2[
                    "recommended_action"
                ],

            "semantic_risk":
                hybrid[
                    "semantic_risk"
                ],

            "hybrid_score":
                hybrid[
                    "hybrid_score"
                ],

            "final_decision":
                hybrid[
                    "final_decision"
                ]
        }

        results.append(
            result
        )

        # --------------------------------------------------------
        # DELAY
        # --------------------------------------------------------

        if position < total:

            time.sleep(
                REQUEST_DELAY
            )

    # ------------------------------------------------------------
    # DATAFRAME
    # ------------------------------------------------------------

    results_df = pd.DataFrame(
        results
    )

    # ------------------------------------------------------------
    # SAVE CSV
    # ------------------------------------------------------------

    results_df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8"
    )

    # ------------------------------------------------------------
    # SAVE JSON
    # ------------------------------------------------------------

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    # ============================================================
    # FINAL SUMMARY
    # ============================================================

    print("\n")
    print("=" * 80)
    print("TIER-2 GEMINI 3.6 FLASH COMPLETE")
    print("=" * 80)

    print()
    print(
        f"Profiles analyzed: {total}"
    )

    print()
    print(
        "Tier-2 assessments:"
    )

    print(
        results_df[
            "tier2_assessment"
        ]
        .value_counts()
        .to_string()
    )

    print()
    print(
        "Final hybrid decisions:"
    )

    print(
        results_df[
            "final_decision"
        ]
        .value_counts()
        .to_string()
    )

    print()
    print(
        "Average Tier-1 fake probability:"
    )

    print(
        f"    "
        f"{results_df['tier1_fake_probability'].mean():.4f}"
    )

    print()
    print(
        "Average Tier-2 risk:"
    )

    print(
        f"    "
        f"{results_df['tier2_risk_score'].mean():.2f}"
    )

    print()
    print(
        "Average hybrid score:"
    )

    print(
        f"    "
        f"{results_df['hybrid_score'].mean():.2f}"
    )

    print()
    print(
        "Generated:"
    )

    print(
        f"    {OUTPUT_CSV}"
    )

    print(
        f"    {OUTPUT_JSON}"
    )

    print()
    print("=" * 80)


# ================================================================
# RUN
# ================================================================

if __name__ == "__main__":

    main()