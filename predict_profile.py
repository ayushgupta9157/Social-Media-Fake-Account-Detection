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

FAKE_THRESHOLD = 0.65

# Output file for batch predictions
OUTPUT_FILE = "predictions.csv"


# ================================================================
# HEADER
# ================================================================

print("=" * 75)
print("AUTOMATED HYBRID FAKE PROFILE DETECTION")
print("TIER-1 PREDICTION SYSTEM - V2")
print("=" * 75)


# ================================================================
# 1. CHECK MODEL
# ================================================================

if not os.path.exists(MODEL_FILE):
    raise FileNotFoundError(
        f"\nModel not found: {MODEL_FILE}\n"
        "Make sure this file is in the same folder as predict_profile.py."
    )

if not os.path.exists(FEATURE_FILE):
    raise FileNotFoundError(
        f"\nFeature file not found: {FEATURE_FILE}\n"
        "Make sure this file is in the same folder as predict_profile.py."
    )


# ================================================================
# 2. LOAD MODEL
# ================================================================

print("\nLoading V2 model...")

model = joblib.load(MODEL_FILE)

print("Model loaded successfully!")
print("Model type:", type(model))


# ================================================================
# 3. LOAD FEATURE INFORMATION
# ================================================================

with open(
    FEATURE_FILE,
    "r",
    encoding="utf-8"
) as file:

    feature_information = json.load(file)


print("\nModel version:",
      feature_information.get("model_version", "V2"))

print(
    "Tier-1 threshold:",
    feature_information.get(
        "threshold",
        FAKE_THRESHOLD
    )
)


# ================================================================
# 4. SAFE NUMERIC
# ================================================================

def safe_numeric(series):

    return pd.to_numeric(
        series,
        errors="coerce"
    )


# ================================================================
# 5. FEATURE ENGINEERING
# ================================================================

def create_features(data):

    """
    EXACT V2-style feature engineering.

    Important:
    The following leakage-prone fields are NOT used:

        has_url
        lang
        time_zone
        utc_offset

    URL is also excluded from profile completeness.
    """

    data = data.copy()

    # ------------------------------------------------------------
    # Make sure expected columns exist
    # ------------------------------------------------------------

    expected_columns = [

        "statuses_count",
        "followers_count",
        "friends_count",
        "favourites_count",
        "listed_count",

        "default_profile",
        "default_profile_image",
        "geo_enabled",

        "profile_use_background_image",
        "profile_background_tile",

        "protected",
        "verified",

        "profile_image_url",
        "profile_banner_url",
        "profile_background_image_url",
        "profile_image_url_https",

        "description",

        "screen_name",
        "name",
        "location",

        "created_at",

        "id"
    ]

    for col in expected_columns:

        if col not in data.columns:
            data[col] = np.nan


    # ------------------------------------------------------------
    # NUMERIC FEATURES
    # ------------------------------------------------------------

    numeric_columns = [

        "statuses_count",
        "followers_count",
        "friends_count",
        "favourites_count",
        "listed_count",

        "default_profile",
        "default_profile_image",
        "geo_enabled",

        "profile_use_background_image",
        "profile_background_tile",

        "protected",
        "verified"
    ]

    for col in numeric_columns:

        data[col] = safe_numeric(
            data[col]
        )


    # ------------------------------------------------------------
    # BASIC ACCOUNT FEATURES
    # ------------------------------------------------------------

    for col in [

        "followers_count",
        "friends_count",
        "statuses_count",
        "favourites_count",
        "listed_count"

    ]:

        data[col] = (
            data[col]
            .fillna(0)
            .clip(lower=0)
        )


    # ------------------------------------------------------------
    # FOLLOWER / FOLLOWING RATIO
    # ------------------------------------------------------------

    data["follower_following_ratio"] = (

        data["followers_count"] /
        (data["friends_count"] + 1)

    )


    # ------------------------------------------------------------
    # LOG TRANSFORMATIONS
    # ------------------------------------------------------------

    data["log_followers"] = np.log1p(
        data["followers_count"]
    )

    data["log_friends"] = np.log1p(
        data["friends_count"]
    )

    data["log_statuses"] = np.log1p(
        data["statuses_count"]
    )

    data["log_favourites"] = np.log1p(
        data["favourites_count"]
    )


    # ------------------------------------------------------------
    # ACTIVITY FEATURES
    # ------------------------------------------------------------

    data["statuses_per_friend"] = (

        data["statuses_count"] /
        (data["friends_count"] + 1)

    )

    data["favourites_per_status"] = (

        data["favourites_count"] /
        (data["statuses_count"] + 1)

    )

    data["followers_per_status"] = (

        data["followers_count"] /
        (data["statuses_count"] + 1)

    )


    # ------------------------------------------------------------
    # PROFILE IMAGE FEATURES
    # ------------------------------------------------------------

    data["has_profile_image"] = (

        data["profile_image_url"]
        .notna()
        .astype(int)

    )

    data["has_banner"] = (

        data["profile_banner_url"]
        .notna()
        .astype(int)

    )

    data["has_background_image"] = (

        data["profile_background_image_url"]
        .notna()
        .astype(int)

    )

    data["has_https_profile_image"] = (

        data["profile_image_url_https"]
        .notna()
        .astype(int)

    )


    # ------------------------------------------------------------
    # DESCRIPTION / BIO
    # ------------------------------------------------------------

    data["description"] = (

        data["description"]
        .fillna("")
        .astype(str)

    )

    data["bio_length"] = (

        data["description"]
        .str.len()

    )

    data["bio_word_count"] = (

        data["description"]
        .str.split()
        .str.len()

    )

    data["bio_has_url"] = (

        data["description"]
        .str.contains(
            r"http|www\.|\.com|\.net|\.org",
            case=False,
            regex=True,
            na=False
        )
        .astype(int)

    )

    data["bio_has_email"] = (

        data["description"]
        .str.contains(
            r"@[\w\.-]+\.\w+",
            regex=True,
            na=False
        )
        .astype(int)

    )

    data["bio_digit_count"] = (

        data["description"]
        .str.count(r"\d")

    )

    data["bio_exclamation_count"] = (

        data["description"]
        .str.count("!")

    )


    # ------------------------------------------------------------
    # SCREEN NAME
    # ------------------------------------------------------------

    data["screen_name"] = (

        data["screen_name"]
        .fillna("")
        .astype(str)

    )

    data["screen_name_length"] = (

        data["screen_name"]
        .str.len()

    )

    data["screen_name_digit_count"] = (

        data["screen_name"]
        .str.count(r"\d")

    )

    data["screen_name_has_digits"] = (

        data["screen_name"]
        .str.contains(
            r"\d",
            regex=True,
            na=False
        )
        .astype(int)

    )

    data["screen_name_special_count"] = (

        data["screen_name"]
        .str.count(
            r"[^A-Za-z0-9_]"
        )

    )


    # ------------------------------------------------------------
    # NAME
    # ------------------------------------------------------------

    data["name"] = (

        data["name"]
        .fillna("")
        .astype(str)

    )

    data["name_length"] = (

        data["name"]
        .str.len()

    )

    data["name_word_count"] = (

        data["name"]
        .str.split()
        .str.len()

    )


    # ------------------------------------------------------------
    # LOCATION
    # ------------------------------------------------------------

    data["location"] = (

        data["location"]
        .fillna("")
        .astype(str)

    )

    data["has_location"] = (

        data["location"].str.len() > 0
    ).astype(int)

    data["location_length"] = (

        data["location"]
        .str.len()

    )


    # ------------------------------------------------------------
    # ACCOUNT AGE
    # ------------------------------------------------------------

    data["created_at_date"] = pd.to_datetime(

        data["created_at"],

        errors="coerce",

        utc=True

    )

    reference_date = pd.Timestamp(
        "2015-12-31",
        tz="UTC"
    )

    data["account_age_days"] = (

        reference_date -
        data["created_at_date"]

    ).dt.days

    data["account_age_days"] = (

        data["account_age_days"]
        .clip(lower=0)

    )


    # ------------------------------------------------------------
    # ACCOUNT ACTIVITY DENSITY
    # ------------------------------------------------------------

    data["statuses_per_day"] = (

        data["statuses_count"] /
        (data["account_age_days"] + 1)

    )

    data["followers_per_day"] = (

        data["followers_count"] /
        (data["account_age_days"] + 1)

    )

    data["friends_per_day"] = (

        data["friends_count"] /
        (data["account_age_days"] + 1)

    )


    # ------------------------------------------------------------
    # PROFILE COMPLETENESS
    #
    # URL IS INTENTIONALLY NOT INCLUDED
    # ------------------------------------------------------------

    completeness_columns = [

        "description",
        "location",
        "profile_image_url",
        "profile_banner_url",
        "profile_background_image_url"

    ]

    available = [

        col
        for col in completeness_columns
        if col in data.columns

    ]

    if len(available) > 0:

        data["profile_completeness"] = (

            data[available]
            .notna()
            .sum(axis=1)
            /
            len(available)

        )

    else:

        data["profile_completeness"] = 0.0


    # ------------------------------------------------------------
    # DROP RAW COLUMNS
    # ------------------------------------------------------------

    columns_to_drop = [

        "id",

        "name",
        "screen_name",

        "created_at",
        "created_at_date",

        "description",
        "location",

        "url",

        "profile_image_url",
        "profile_banner_url",

        "profile_image_url_https",

        "profile_background_image_url",
        "profile_background_image_url_https",

        "profile_use_background_image",

        "profile_text_color",
        "profile_sidebar_border_color",
        "profile_sidebar_fill_color",
        "profile_background_color",
        "profile_link_color",

        "updated",
        "dataset",

        "lang",
        "time_zone",
        "utc_offset"

    ]

    columns_to_drop = [

        col
        for col in columns_to_drop
        if col in data.columns

    ]

    data = data.drop(
        columns=columns_to_drop
    )


    # ------------------------------------------------------------
    # CLEAN INFINITE VALUES
    # ------------------------------------------------------------

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )


    return data


# ================================================================
# 6. PREDICT ONE PROFILE
# ================================================================

def predict_profile(profile):

    """
    Predict one profile.

    profile must be a dictionary containing
    Twitter-style profile fields.
    """

    profile_df = pd.DataFrame(
        [profile]
    )

    # Create exactly the V2 features
    X = create_features(
        profile_df
    )

    # ------------------------------------------------------------
    # Align with model's expected features
    # ------------------------------------------------------------

    expected_features = []

    for transformer_name, transformer, columns in (
        model.named_steps[
            "preprocessor"
        ].transformers_
    ):

        if transformer_name == "remainder":
            continue

        if isinstance(columns, list):
            expected_features.extend(columns)

        else:
            try:
                expected_features.extend(
                    list(columns)
                )
            except:
                pass


    # Make sure all expected columns exist
    for col in expected_features:

        if col not in X.columns:

            X[col] = np.nan


    # Keep expected columns when possible
    if expected_features:

        X = X[
            expected_features
        ]


    # ------------------------------------------------------------
    # PREDICTION
    # ------------------------------------------------------------

    probability = model.predict_proba(
        X
    )[0][1]

    prediction = int(
        probability >= FAKE_THRESHOLD
    )


    # ------------------------------------------------------------
    # RESULT
    # ------------------------------------------------------------

    if prediction == 1:

        classification = "FAKE"

        action = (
            "TIER-2 ANALYSIS RECOMMENDED"
        )

    else:

        classification = "REAL"

        action = (
            "NO TIER-2 ESCALATION"
        )


    return {

        "fake_probability":
            float(probability),

        "real_probability":
            float(1 - probability),

        "prediction":
            classification,

        "prediction_label":
            prediction,

        "threshold":
            FAKE_THRESHOLD,

        "action":
            action

    }


# ================================================================
# 7. DISPLAY RESULT
# ================================================================
def display_result(profile, result):

    print("\n")
    print("=" * 75)
    print("FAKE PROFILE DETECTION RESULT")
    print("=" * 75)

    username = profile.get(
        "screen_name",
        "Unknown"
    )

    name = profile.get(
        "name",
        "Unknown"
    )

    print(
        f"\nProfile Name   : {name}"
    )

    print(
        f"Screen Name    : @{username}"
    )

    print(
        f"\nFake Probability : "
        f"{result['fake_probability']:.4f}"
    )

    print(
        f"Real Probability : "
        f"{result['real_probability']:.4f}"
    )

    print(
        f"Threshold        : "
        f"{result['threshold']:.2f}"
    )

    print(
        f"\nPrediction       : "
        f"{result['prediction']}"
    )

    # Calculate confidence separately
    confidence = max(
        result["fake_probability"],
        result["real_probability"]
    ) * 100

    print(
        f"Confidence       : {confidence:.2f}%"
    )

    print(
        f"\nAction           : "
        f"{result['action']}"
    )

    print("=" * 75)
# ================================================================
# 8. INTERACTIVE MODE
# ================================================================

def interactive_mode():

    print("\n")
    print("=" * 75)
    print("INTERACTIVE PROFILE PREDICTION")
    print("=" * 75)

    print(
        "\nEnter profile information."
    )

    print(
        "Press ENTER for unknown/empty values."
    )


    # ------------------------------------------------------------
    # BASIC PROFILE
    # ------------------------------------------------------------

    screen_name = input(
        "\nScreen name: "
    )

    name = input(
        "Name: "
    )

    description = input(
        "Bio/description: "
    )

    location = input(
        "Location: "
    )

    created_at = input(
        "Created at "
        "(example: Wed Oct 10 20:19:24 +0000 2012): "
    )


    # ------------------------------------------------------------
    # ACCOUNT COUNTS
    # ------------------------------------------------------------

    def get_number(
        prompt,
        default=0
    ):

        value = input(
            prompt
        ).strip()

        if value == "":
            return default

        try:
            return float(value)

        except ValueError:

            print(
                "Invalid number. Using 0."
            )

            return default


    statuses_count = get_number(
        "Statuses count: "
    )

    followers_count = get_number(
        "Followers count: "
    )

    friends_count = get_number(
        "Friends/following count: "
    )

    favourites_count = get_number(
        "Favourites count: "
    )

    listed_count = get_number(
        "Listed count: "
    )


    # ------------------------------------------------------------
    # BOOLEAN / PROFILE FLAGS
    # ------------------------------------------------------------

    def get_bool(
        prompt
    ):

        value = input(
            prompt +
            " (0/1): "
        ).strip()

        if value == "1":
            return 1

        return 0


    default_profile = get_bool(
        "Default profile"
    )

    default_profile_image = get_bool(
        "Default profile image"
    )

    geo_enabled = get_bool(
        "Geo enabled"
    )

    profile_use_background_image = get_bool(
        "Profile uses background image"
    )

    profile_background_tile = get_bool(
        "Profile background tile"
    )

    protected = get_bool(
        "Protected account"
    )

    verified = get_bool(
        "Verified account"
    )


    # ------------------------------------------------------------
    # IMAGE INFORMATION
    # ------------------------------------------------------------

    has_profile_image = get_bool(
        "Has profile image"
    )

    has_banner = get_bool(
        "Has profile banner"
    )

    has_background_image = get_bool(
        "Has background image"
    )

    has_https_profile_image = get_bool(
        "Has HTTPS profile image"
    )


    # ------------------------------------------------------------
    # BUILD PROFILE
    # ------------------------------------------------------------

    profile = {

        "screen_name":
            screen_name,

        "name":
            name,

        "description":
            description,

        "location":
            location,

        "created_at":
            created_at,

        "statuses_count":
            statuses_count,

        "followers_count":
            followers_count,

        "friends_count":
            friends_count,

        "favourites_count":
            favourites_count,

        "listed_count":
            listed_count,

        "default_profile":
            default_profile,

        "default_profile_image":
            default_profile_image,

        "geo_enabled":
            geo_enabled,

        "profile_use_background_image":
            profile_use_background_image,

        "profile_background_tile":
            profile_background_tile,

        "protected":
            protected,

        "verified":
            verified

    }


    # ------------------------------------------------------------
    # IMPORTANT:
    #
    # We use placeholder URLs only to represent
    # whether the profile has these assets.
    #
    # These URLs are dropped before prediction.
    # ------------------------------------------------------------

    profile["profile_image_url"] = (
        "present"
        if has_profile_image
        else np.nan
    )

    profile["profile_banner_url"] = (
        "present"
        if has_banner
        else np.nan
    )

    profile["profile_background_image_url"] = (
        "present"
        if has_background_image
        else np.nan
    )

    profile["profile_image_url_https"] = (
        "present"
        if has_https_profile_image
        else np.nan
    )


    # ------------------------------------------------------------
    # PREDICT
    # ------------------------------------------------------------

    result = predict_profile(
        profile
    )

    display_result(
        profile,
        result
    )


# ================================================================
# 9. CSV BATCH MODE
# ================================================================

def batch_mode():

    print("\n")
    print("=" * 75)
    print("BATCH CSV PREDICTION")
    print("=" * 75)

    csv_file = input(
        "\nEnter CSV filename: "
    ).strip()

    if not os.path.exists(csv_file):

        print(
            f"\nFile not found: {csv_file}"
        )

        return


    data = pd.read_csv(
        csv_file
    )

    print(
        f"\nLoaded {len(data)} profiles."
    )


    results = []

    for index, row in data.iterrows():

        profile = row.to_dict()

        try:

            result = predict_profile(
                profile
            )

            results.append({

                "screen_name":
                    profile.get(
                        "screen_name",
                        ""
                    ),

                "name":
                    profile.get(
                        "name",
                        ""
                    ),

                "fake_probability":
                    result[
                        "fake_probability"
                    ],

                "real_probability":
                    result[
                        "real_probability"
                    ],

                "prediction":
                    result[
                        "prediction"
                    ],

                "threshold":
                    result[
                        "threshold"
                    ],

                "action":
                    result[
                        "action"
                    ]

            })

        except Exception as error:

            print(
                f"Error processing row "
                f"{index}: {error}"
            )

            results.append({

                "screen_name":
                    profile.get(
                        "screen_name",
                        ""
                    ),

                "name":
                    profile.get(
                        "name",
                        ""
                    ),

                "fake_probability":
                    np.nan,

                "real_probability":
                    np.nan,

                "prediction":
                    "ERROR",

                "threshold":
                    FAKE_THRESHOLD,

                "action":
                    str(error)

            })


    results_df = pd.DataFrame(
        results
    )


    results_df.to_csv(
        OUTPUT_FILE,
        index=False
    )


    print("\n")
    print("=" * 75)
    print("BATCH PREDICTION FINISHED")
    print("=" * 75)

    print(
        "\nResults saved to:"
    )

    print(
        OUTPUT_FILE
    )

    print("\nPrediction counts:")

    print(
        results_df[
            "prediction"
        ].value_counts()
    )

    print("=" * 75)


# ================================================================
# 10. MAIN MENU
# ================================================================

def main():

    print("\n")
    print("=" * 75)
    print("SELECT MODE")
    print("=" * 75)

    print(
        "\n1. Predict one profile manually"
    )

    print(
        "2. Predict profiles from CSV"
    )

    print(
        "3. Exit"
    )


    choice = input(
        "\nEnter choice (1/2/3): "
    ).strip()


    if choice == "1":

        interactive_mode()

    elif choice == "2":

        batch_mode()

    elif choice == "3":

        print(
            "\nExiting..."
        )

    else:

        print(
            "\nInvalid choice."
        )


# ================================================================
# START PROGRAM
# ================================================================

if __name__ == "__main__":

    main()