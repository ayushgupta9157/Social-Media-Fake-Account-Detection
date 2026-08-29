import pandas as pd
import numpy as np

REAL_FILE = "real_users.csv"
FAKE_FILE = "fake_users.csv"


# ============================================================
# LOAD DATA
# ============================================================

real = pd.read_csv(REAL_FILE)
fake = pd.read_csv(FAKE_FILE)

real["is_fake"] = 0
fake["is_fake"] = 1

df = pd.concat(
    [real, fake],
    ignore_index=True
)


# ============================================================
# FEATURES TO INVESTIGATE
# ============================================================

features_to_check = [
    "lang",
    "time_zone",
    "utc_offset",
    "verified",
    "default_profile",
    "default_profile_image",
    "geo_enabled",
    "profile_background_tile"
]


print("=" * 75)
print("FAKE PROFILE MODEL - FEATURE LEAKAGE CHECK")
print("=" * 75)


# ============================================================
# CHECK CATEGORICAL / BINARY FEATURES
# ============================================================

for feature in features_to_check:

    if feature not in df.columns:
        continue

    print("\n" + "-" * 75)
    print(f"FEATURE: {feature}")
    print("-" * 75)

    table = pd.crosstab(
        df[feature].fillna("UNKNOWN"),
        df["is_fake"],
        normalize="columns"
    ) * 100

    table.columns = [
        "REAL_%"
        if column == 0
        else "FAKE_%"
        for column in table.columns
    ]

    print(
        table.round(2)
    )


# ============================================================
# URL CHECK
# ============================================================

print("\n" + "=" * 75)
print("URL FEATURE CHECK")
print("=" * 75)

df["has_url"] = (
    df["url"]
    .notna()
    .astype(int)
)

url_table = pd.crosstab(
    df["has_url"],
    df["is_fake"],
    normalize="columns"
) * 100

url_table.columns = [
    "REAL_%",
    "FAKE_%"
]

print(
    url_table.round(2)
)


# ============================================================
# DESCRIPTION CHECK
# ============================================================

print("\n" + "=" * 75)
print("DESCRIPTION CHECK")
print("=" * 75)

df["description_length"] = (
    df["description"]
    .fillna("")
    .astype(str)
    .str.len()
)

print(
    df.groupby("is_fake")[
        "description_length"
    ]
    .agg(
        [
            "mean",
            "median",
            "min",
            "max"
        ]
    )
    .round(2)
)


# ============================================================
# ACCOUNT AGE CHECK
# ============================================================

print("\n" + "=" * 75)
print("ACCOUNT AGE CHECK")
print("=" * 75)

df["created_at"] = pd.to_datetime(
    df["created_at"],
    errors="coerce"
)

reference_date = pd.Timestamp(
    "2015-12-31"
)

df["account_age_days"] = (
    reference_date -
    df["created_at"].dt.tz_localize(None)
).dt.days

print(
    df.groupby("is_fake")[
        "account_age_days"
    ]
    .agg(
        [
            "mean",
            "median",
            "min",
            "max"
        ]
    )
    .round(2)
)


# ============================================================
# FOLLOWER / FRIEND CHECK
# ============================================================

print("\n" + "=" * 75)
print("FOLLOWER / FRIEND CHECK")
print("=" * 75)

for feature in [
    "followers_count",
    "friends_count",
    "statuses_count",
    "favourites_count",
    "listed_count"
]:

    if feature not in df.columns:
        continue

    print(
        f"\n{feature}"
    )

    print(
        df.groupby("is_fake")[feature]
        .agg(
            [
                "mean",
                "median",
                "min",
                "max"
            ]
        )
        .round(2)
    )


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n" + "=" * 75)
print("CHECK COMPLETED")
print("=" * 75)

print("""
Look carefully at the output.

If a feature has dramatically different values
between REAL and FAKE profiles, investigate it.

Especially check:

    has_url
    lang
    time_zone
    utc_offset
    verified

Do NOT automatically remove these features.

We will decide based on the results.
""")