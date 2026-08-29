import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ================================================================
# CONFIGURATION
# ================================================================

MODEL_FILE = "fake_profile_tier1_model_v2.joblib"
FEATURE_FILE = "feature_columns_v2.json"

PREDICTION_FILE = "predictions.csv"

THRESHOLD = 0.65


# ================================================================
# HEADER
# ================================================================

print("=" * 80)
print("FAKE PROFILE PREDICTION AUDIT - V2")
print("=" * 80)


# ================================================================
# 1. CHECK FILES
# ================================================================

print("\n[1] CHECKING FILES")
print("-" * 80)

for filename in [
    MODEL_FILE,
    FEATURE_FILE,
    PREDICTION_FILE
]:

    if os.path.exists(filename):

        print(f"FOUND : {filename}")

    else:

        print(f"MISSING : {filename}")

        if filename == MODEL_FILE:
            raise FileNotFoundError(
                f"Model not found: {MODEL_FILE}"
            )


# ================================================================
# 2. LOAD MODEL
# ================================================================

print("\n[2] LOADING MODEL")
print("-" * 80)

model = joblib.load(
    MODEL_FILE
)

print("Model loaded successfully.")
print("Model type:", type(model))


# ================================================================
# 3. LOAD FEATURE INFORMATION
# ================================================================

print("\n[3] LOADING FEATURE INFORMATION")
print("-" * 80)

if os.path.exists(FEATURE_FILE):

    with open(
        FEATURE_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        feature_info = json.load(file)

    print(
        "Model version:",
        feature_info.get(
            "model_version",
            "UNKNOWN"
        )
    )

    print(
        "Saved threshold:",
        feature_info.get(
            "threshold",
            "UNKNOWN"
        )
    )

    print(
        "Removed leakage features:"
    )

    for feature in feature_info.get(
        "removed_leakage_features",
        []
    ):

        print("  -", feature)

else:

    feature_info = {}

    print(
        "WARNING: feature_columns_v2.json "
        "not found."
    )


# ================================================================
# 4. LOAD PREDICTIONS
# ================================================================

print("\n[4] LOADING PREDICTION CSV")
print("-" * 80)

pred_df = pd.read_csv(
    PREDICTION_FILE
)

print(
    "Rows:",
    len(pred_df)
)

print(
    "Columns:"
)

for col in pred_df.columns:

    print("  -", col)


# ================================================================
# 5. SHOW FIRST RECORDS
# ================================================================

print("\n[5] FIRST 5 RECORDS")
print("-" * 80)

print(
    pred_df.head().to_string(
        index=False
    )
)


# ================================================================
# 6. FIND PREDICTION COLUMN
# ================================================================

print("\n[6] CHECKING PREDICTION COLUMN")
print("-" * 80)

possible_prediction_columns = [
    "prediction",
    "Prediction",
    "predicted",
    "Predicted",
    "label",
    "prediction_label"
]

prediction_column = None

for col in possible_prediction_columns:

    if col in pred_df.columns:

        prediction_column = col
        break


if prediction_column is None:

    print(
        "WARNING: No standard prediction column found."
    )

    print(
        "Available columns:",
        list(pred_df.columns)
    )

else:

    print(
        "Prediction column:",
        prediction_column
    )

    print(
        "\nPrediction counts:"
    )

    print(
        pred_df[
            prediction_column
        ].value_counts()
    )


# ================================================================
# 7. FIND PROBABILITY COLUMN
# ================================================================

print("\n[7] CHECKING FAKE PROBABILITY")
print("-" * 80)

possible_probability_columns = [

    "fake_probability",

    "fake_prob",

    "probability_fake",

    "prob_fake",

    "P_fake",

    "p_fake",

    "fake_score",

    "score"
]

probability_column = None

for col in possible_probability_columns:

    if col in pred_df.columns:

        probability_column = col
        break


if probability_column:

    print(
        "Probability column:",
        probability_column
    )

    probabilities = pd.to_numeric(
        pred_df[
            probability_column
        ],
        errors="coerce"
    )

    print(
        "\nProbability statistics:"
    )

    print(
        probabilities.describe()
    )

else:

    print(
        "NO fake probability column found."
    )

    print(
        "This is important because "
        "we cannot independently verify "
        "the 0.65 threshold."
    )


# ================================================================
# 8. RECREATE PREDICTIONS FROM PROBABILITY
# ================================================================

if probability_column:

    print(
        "\n[8] VERIFYING THRESHOLD"
    )

    print("-" * 80)

    probabilities = pd.to_numeric(
        pred_df[
            probability_column
        ],
        errors="coerce"
    )

    reconstructed = np.where(
        probabilities >= THRESHOLD,
        "FAKE",
        "REAL"
    )

    pred_df[
        "audit_prediction"
    ] = reconstructed

    print(
        "Audit threshold:",
        THRESHOLD
    )

    print(
        "\nAudit prediction counts:"
    )

    print(
        pred_df[
            "audit_prediction"
        ].value_counts()
    )

    if prediction_column:

        original = (
            pred_df[
                prediction_column
            ]
            .astype(str)
            .str.upper()
        )

        matches = (
            original ==
            pred_df[
                "audit_prediction"
            ]
        )

        print(
            "\nOriginal vs audit:"
        )

        print(
            "Matching:",
            int(matches.sum())
        )

        print(
            "Different:",
            int((~matches).sum())
        )


# ================================================================
# 9. MODEL FEATURE INFORMATION
# ================================================================

print(
    "\n[9] MODEL FEATURE INFORMATION"
)

print("-" * 80)

try:

    preprocessor = model.named_steps[
        "preprocessor"
    ]

    classifier = model.named_steps[
        "classifier"
    ]

    model_features = (
        preprocessor
        .get_feature_names_out()
    )

    print(
        "Number of model features:",
        len(model_features)
    )

    print(
        "\nFirst features:"
    )

    for feature in model_features[:20]:

        print(
            "  -",
            feature
        )

except Exception as error:

    print(
        "Could not inspect model features."
    )

    print(
        "Error:",
        error
    )


# ================================================================
# 10. CHECK FOR LEAKAGE FEATURES
# ================================================================

print(
    "\n[10] LEAKAGE FEATURE CHECK"
)

print("-" * 80)

leakage_features = [
    "has_url",
    "lang",
    "time_zone",
    "utc_offset"
]

found_leakage = []

for feature in leakage_features:

    matching = [
        model_feature
        for model_feature in model_features
        if feature in model_feature
    ]

    if matching:

        found_leakage.extend(
            matching
        )

        print(
            "WARNING:",
            feature,
            "FOUND"
        )

    else:

        print(
            "PASS:",
            feature,
            "not found"
        )


# ================================================================
# 11. CHECK THRESHOLD DISTRIBUTION
# ================================================================

if probability_column:

    print(
        "\n[11] PROBABILITY DISTRIBUTION"
    )

    print("-" * 80)

    bins = [
        0.0,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.65,
        0.7,
        0.8,
        0.9,
        1.0
    ]

    probability_bins = pd.cut(
        probabilities,
        bins=bins,
        include_lowest=True
    )

    print(
        probability_bins
        .value_counts()
        .sort_index()
    )


# ================================================================
# 12. HIGH CONFIDENCE FAKE PROFILES
# ================================================================

if probability_column:

    print(
        "\n[12] HIGHEST FAKE PROBABILITIES"
    )

    print("-" * 80)

    columns_to_show = []

    for col in [
        "id",
        "name",
        "screen_name",
        "followers_count",
        "friends_count",
        "statuses_count",
        "favourites_count",
        "account_age_days",
        "fake_probability",
        "prediction"
    ]:

        if col in pred_df.columns:

            columns_to_show.append(
                col
            )

    if probability_column not in columns_to_show:

        columns_to_show.append(
            probability_column
        )

    print(
        pred_df
        .sort_values(
            probability_column,
            ascending=False
        )
        [columns_to_show]
        .head(20)
        .to_string(
            index=False
        )
    )


# ================================================================
# 13. LOW CONFIDENCE / BORDERLINE PROFILES
# ================================================================

if probability_column:

    print(
        "\n[13] BORDERLINE PROFILES"
    )

    print("-" * 80)

    borderline = (
        pred_df.assign(
            distance_from_threshold=
            (
                probabilities -
                THRESHOLD
            ).abs()
        )
        .sort_values(
            "distance_from_threshold"
        )
        .head(20)
    )

    print(
        borderline[
            columns_to_show +
            ["distance_from_threshold"]
        ]
        .to_string(
            index=False
        )
    )


# ================================================================
# 14. SAVE AUDIT FILE
# ================================================================

audit_file = (
    "predictions_audited.csv"
)

pred_df.to_csv(
    audit_file,
    index=False
)

print(
    "\n[14] AUDIT FILE SAVED"
)

print(
    audit_file
)


# ================================================================
# 15. FINAL DIAGNOSIS
# ================================================================

print(
    "\n" + "=" * 80
)

print(
    "FINAL AUDIT SUMMARY"
)

print(
    "=" * 80
)

print(
    f"""
Model:
    {MODEL_FILE}

Prediction file:
    {PREDICTION_FILE}

Profiles:
    {len(pred_df)}
"""
)

if prediction_column:

    counts = (
        pred_df[
            prediction_column
        ]
        .astype(str)
        .str.upper()
        .value_counts()
    )

    fake_count = int(
        counts.get(
            "FAKE",
            0
        )
    )

    real_count = int(
        counts.get(
            "REAL",
            0
        )
    )

    print(
        f"""
Original predictions:
    FAKE = {fake_count}
    REAL = {real_count}
"""
    )


if probability_column:

    audit_counts = (
        pred_df[
            "audit_prediction"
        ]
        .value_counts()
    )

    print(
        f"""
Reconstructed at threshold {THRESHOLD}:
    FAKE = {int(audit_counts.get("FAKE", 0))}
    REAL = {int(audit_counts.get("REAL", 0))}
"""
    )


print(
    "\nAudit completed."
)

print(
    "Open predictions_audited.csv "
    "for the detailed results."
)

print(
    "=" * 80
)