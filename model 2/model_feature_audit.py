import joblib
import json

MODEL_FILE = "fake_profile_tier1_model_v2.joblib"
FEATURE_FILE = "feature_columns_v2.json"

print("=" * 80)
print("MODEL FEATURE AUDIT - V2")
print("=" * 80)

# ------------------------------------------------
# LOAD MODEL
# ------------------------------------------------

model = joblib.load(MODEL_FILE)

print("\nModel loaded:")
print(type(model))

# ------------------------------------------------
# GET PREPROCESSOR
# ------------------------------------------------

preprocessor = model.named_steps["preprocessor"]

classifier = model.named_steps["classifier"]

# ------------------------------------------------
# GET ACTUAL TRAINED FEATURES
# ------------------------------------------------

features = preprocessor.get_feature_names_out()

print("\nTotal trained features:")
print(len(features))

print("\nALL TRAINED FEATURES")
print("-" * 80)

for i, feature in enumerate(features, start=1):

    print(f"{i:03d}. {feature}")

# ------------------------------------------------
# EXACT LEAKAGE CHECK
# ------------------------------------------------

print("\n" + "=" * 80)
print("LEAKAGE CHECK")
print("=" * 80)

leakage_terms = [
    "has_url",
    "lang",
    "time_zone",
    "utc_offset"
]

for term in leakage_terms:

    matches = [
        feature
        for feature in features
        if term.lower() in feature.lower()
    ]

    print(f"\n{term}:")

    if matches:

        print("FOUND:")

        for feature in matches:
            print("   ", feature)

    else:

        print("NOT FOUND")

# ------------------------------------------------
# EXACT FEATURE NAME CHECK
# ------------------------------------------------

print("\n" + "=" * 80)
print("EXACT FEATURE CHECK")
print("=" * 80)

for feature in features:

    if feature.endswith("__has_url"):

        print(
            "WARNING: EXACT has_url FEATURE FOUND:",
            feature
        )

    if feature.endswith("__lang"):

        print(
            "WARNING: EXACT lang FEATURE FOUND:",
            feature
        )

    if feature.endswith("__time_zone"):

        print(
            "WARNING: EXACT time_zone FEATURE FOUND:",
            feature
        )

    if feature.endswith("__utc_offset"):

        print(
            "WARNING: EXACT utc_offset FEATURE FOUND:",
            feature
        )

# ------------------------------------------------
# CLASSIFIER INFORMATION
# ------------------------------------------------

print("\n" + "=" * 80)
print("XGBOOST INFORMATION")
print("=" * 80)

print(
    "Number of classifier features:",
    len(classifier.feature_importances_)
)

print(
    "Number of preprocessor features:",
    len(features)
)

if len(classifier.feature_importances_) == len(features):

    print(
        "PASS: Feature counts match."
    )

else:

    print(
        "WARNING: Feature count mismatch!"
    )

# ------------------------------------------------
# FEATURE IMPORTANCE
# ------------------------------------------------

print("\n" + "=" * 80)
print("TOP 20 TRAINED FEATURES")
print("=" * 80)

importance = classifier.feature_importances_

feature_importance = sorted(
    zip(features, importance),
    key=lambda x: x[1],
    reverse=True
)

for feature, score in feature_importance[:20]:

    print(
        f"{feature:45s} {score:.6f}"
    )

print("\n" + "=" * 80)
print("AUDIT COMPLETE")
print("=" * 80)