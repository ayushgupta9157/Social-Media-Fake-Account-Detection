import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve
)

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")


# ================================================================
# CONFIGURATION
# ================================================================

REAL_DATASET = "real_users.csv"
FAKE_DATASET = "fake_users.csv"

# IMPORTANT:
# This is V2. Your previous model should be kept separately
# as fake_profile_tier1_model_v1.joblib
MODEL_FILE = "fake_profile_tier1_model_v2.joblib"

FEATURE_FILE = "feature_columns_v2.json"
METRICS_FILE = "model_metrics_v2.json"

RANDOM_STATE = 42

# Project Tier-1 -> Tier-2 escalation threshold
FAKE_THRESHOLD = 0.65


# ================================================================
# FEATURES INTENTIONALLY REMOVED
# ================================================================
#
# Leakage investigation showed:
#
# has_url:
#   REAL = 20.56% have URL
#   FAKE = 100% have URL
#
# lang:
#   REAL = heavily Italian
#   FAKE = heavily English
#
# time_zone:
#   REAL contains many known time zones
#   FAKE = almost entirely UNKNOWN
#
# utc_offset:
#   REAL and FAKE distributions are extremely different
#
# These features are therefore NOT used in V2.
#
# ================================================================

REMOVED_LEAKAGE_FEATURES = [
    "has_url",
    "lang",
    "time_zone",
    "utc_offset"
]


# ================================================================
# 1. CHECK DATASETS
# ================================================================

print("=" * 80)
print("AUTOMATED HYBRID FAKE PROFILE DETECTION")
print("TIER-1 MODEL TRAINING - VERSION 2")
print("=" * 80)

if not os.path.exists(REAL_DATASET):
    raise FileNotFoundError(
        f"Missing dataset: {REAL_DATASET}"
    )

if not os.path.exists(FAKE_DATASET):
    raise FileNotFoundError(
        f"Missing dataset: {FAKE_DATASET}"
    )


# ================================================================
# 2. LOAD DATA
# ================================================================

real_df = pd.read_csv(REAL_DATASET)
fake_df = pd.read_csv(FAKE_DATASET)

print("\nREAL DATASET")
print("Shape:", real_df.shape)

print("\nFAKE DATASET")
print("Shape:", fake_df.shape)


# ================================================================
# 3. ASSIGN LABELS
# ================================================================

# 0 = REAL
# 1 = FAKE

real_df["is_fake"] = 0
fake_df["is_fake"] = 1


# ================================================================
# 4. COMBINE DATASETS
# ================================================================

df = pd.concat(
    [
        real_df,
        fake_df
    ],
    ignore_index=True
)

print("\nCombined dataset shape:")
print(df.shape)

print("\nClass distribution:")
print(df["is_fake"].value_counts())

print("\nClass percentage:")
print(
    df["is_fake"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)


# ================================================================
# 5. FEATURE ENGINEERING
# ================================================================

def safe_numeric(series):
    """
    Convert values to numeric safely.
    Invalid values become NaN.
    """
    return pd.to_numeric(
        series,
        errors="coerce"
    )


def create_features(data):
    """
    Convert raw Twitter-style profile data
    into leakage-controlled ML features.

    V2 deliberately excludes:
        - lang
        - time_zone
        - utc_offset
        - direct has_url

    URL is also excluded from profile_completeness.
    """

    data = data.copy()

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

        if col in data.columns:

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
    # DESCRIPTION / BIO FEATURES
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
    # SCREEN NAME FEATURES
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
        .str.count(r"[^A-Za-z0-9_]")
    )

    # ------------------------------------------------------------
    # NAME FEATURES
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
    # LOCATION FEATURES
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
        data["location"].str.len()
    )

    # ------------------------------------------------------------
    # IMPORTANT:
    # NO has_url FEATURE IN V2
    # ------------------------------------------------------------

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
    # ------------------------------------------------------------
    #
    # IMPORTANT:
    # URL is deliberately NOT included here.
    #
    # Otherwise URL information would leak indirectly
    # even after removing has_url.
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
    # DROP RAW / IDENTIFIER COLUMNS
    # ------------------------------------------------------------

    columns_to_drop = [

        # Identifiers
        "id",

        # Raw text
        "name",
        "screen_name",
        "created_at",
        "created_at_date",
        "description",
        "location",

        # URL / direct URL fields
        "url",

        # Raw image URLs
        "profile_image_url",
        "profile_banner_url",
        "profile_image_url_https",
        "profile_background_image_url",
        "profile_background_image_url_https",

        # Other raw profile fields
        "profile_use_background_image",
        "profile_text_color",
        "profile_sidebar_border_color",
        "profile_sidebar_fill_color",
        "profile_background_color",
        "profile_link_color",

        # Dataset metadata
        "updated",
        "dataset",

        # Leakage-prone categorical features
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

    return data


# ================================================================
# 6. CREATE ML DATASET
# ================================================================

print("\n" + "=" * 80)
print("FEATURE ENGINEERING - LEAKAGE CONTROLLED V2")
print("=" * 80)

features_df = create_features(df)

print("\nGenerated feature shape:")
print(features_df.shape)

print("\nGenerated features:")

for col in features_df.columns:
    print(" -", col)


# ================================================================
# 7. VERIFY REMOVED FEATURES
# ================================================================

print("\n" + "=" * 80)
print("LEAKAGE FEATURE VERIFICATION")
print("=" * 80)

remaining_leakage_features = [
    feature
    for feature in REMOVED_LEAKAGE_FEATURES
    if feature in features_df.columns
]

if remaining_leakage_features:

    print(
        "WARNING - leakage features still present:"
    )

    for feature in remaining_leakage_features:
        print(" -", feature)

    raise RuntimeError(
        "Leakage-control verification failed."
    )

else:

    print(
        "PASS: has_url, lang, time_zone and utc_offset "
        "are not used as model features."
    )


# ================================================================
# 8. SEPARATE X AND Y
# ================================================================

X = features_df.drop(
    columns=["is_fake"]
)

y = features_df["is_fake"]


# ================================================================
# 9. CLEAN INFINITE / INVALID VALUES
# ================================================================

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)


# ================================================================
# 10. IDENTIFY FEATURE TYPES
# ================================================================

categorical_features = (
    X.select_dtypes(
        include=["object", "category"]
    )
    .columns
    .tolist()
)

numeric_features = (
    X.select_dtypes(
        include=[np.number]
    )
    .columns
    .tolist()
)

print("\nNumeric features:")
print(numeric_features)

print("\nCategorical features:")
print(categorical_features)


# ================================================================
# 11. TRAIN / VALIDATION / TEST SPLIT
# ================================================================

X_train_full, X_test, y_train_full, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE
    )
)

X_train, X_val, y_train, y_val = (
    train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.20,
        stratify=y_train_full,
        random_state=RANDOM_STATE
    )
)

print("\nDataset split:")
print("Training   :", X_train.shape)
print("Validation :", X_val.shape)
print("Testing    :", X_test.shape)


# ================================================================
# 12. HANDLE MISSING VALUES
# ================================================================

# Numeric missing values

for col in numeric_features:

    median_value = X_train[col].median()

    X_train.loc[:, col] = (
        X_train[col]
        .fillna(median_value)
    )

    X_val.loc[:, col] = (
        X_val[col]
        .fillna(median_value)
    )

    X_test.loc[:, col] = (
        X_test[col]
        .fillna(median_value)
    )


# Categorical missing values

for col in categorical_features:

    X_train.loc[:, col] = (
        X_train[col]
        .fillna("unknown")
        .astype(str)
    )

    X_val.loc[:, col] = (
        X_val[col]
        .fillna("unknown")
        .astype(str)
    )

    X_test.loc[:, col] = (
        X_test[col]
        .fillna("unknown")
        .astype(str)
    )


# ================================================================
# 13. CLASS BALANCE
# ================================================================

print("\nTraining class distribution:")
print(y_train.value_counts())

real_count = (
    y_train == 0
).sum()

fake_count = (
    y_train == 1
).sum()

print("\nReal profiles:", real_count)
print("Fake profiles:", fake_count)

scale_pos_weight = (
    real_count /
    max(fake_count, 1)
)


# ================================================================
# 14. PREPROCESSOR
# ================================================================

transformers = []

if categorical_features:

    transformers.append(
        (
            "categorical",

            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),

            categorical_features
        )
    )

if numeric_features:

    transformers.append(
        (
            "numeric",
            "passthrough",
            numeric_features
        )
    )

preprocessor = ColumnTransformer(
    transformers=transformers
)


# ================================================================
# 15. XGBOOST CLASSIFIER
# ================================================================

classifier = XGBClassifier(

    objective="binary:logistic",

    eval_metric="logloss",

    n_estimators=400,

    learning_rate=0.05,

    max_depth=5,

    min_child_weight=2,

    subsample=0.85,

    colsample_bytree=0.85,

    gamma=0,

    reg_alpha=0.1,

    reg_lambda=1.0,

    scale_pos_weight=scale_pos_weight,

    random_state=RANDOM_STATE,

    n_jobs=-1,

    tree_method="hist"
)


# ================================================================
# 16. COMPLETE PIPELINE
# ================================================================

model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),

        (
            "classifier",
            classifier
        )
    ]
)


# ================================================================
# 17. TRAIN MODEL
# ================================================================

print("\n" + "=" * 80)
print("TRAINING XGBOOST - V2")
print("=" * 80)

model.fit(
    X_train,
    y_train
)

print("\nTraining completed successfully.")


# ================================================================
# 18. VALIDATION
# ================================================================

val_probability = model.predict_proba(
    X_val
)[:, 1]

val_prediction = (
    val_probability >= FAKE_THRESHOLD
).astype(int)


print("\n" + "=" * 80)
print("VALIDATION RESULTS - V2")
print("=" * 80)

print(
    classification_report(
        y_val,
        val_prediction,
        target_names=[
            "Real",
            "Fake"
        ],
        zero_division=0
    )
)


# ================================================================
# 19. FINAL TEST
# ================================================================

test_probability = model.predict_proba(
    X_test
)[:, 1]

test_prediction = (
    test_probability >= FAKE_THRESHOLD
).astype(int)


accuracy = accuracy_score(
    y_test,
    test_prediction
)

precision = precision_score(
    y_test,
    test_prediction,
    zero_division=0
)

recall = recall_score(
    y_test,
    test_prediction,
    zero_division=0
)

f1 = f1_score(
    y_test,
    test_prediction,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    test_probability
)

pr_auc = average_precision_score(
    y_test,
    test_probability
)


print("\n" + "=" * 80)
print("FINAL TEST RESULTS - V2")
print("=" * 80)

print(
    f"Accuracy  : {accuracy:.4f}"
)

print(
    f"Precision : {precision:.4f}"
)

print(
    f"Recall    : {recall:.4f}"
)

print(
    f"F1 Score  : {f1:.4f}"
)

print(
    f"ROC-AUC   : {roc_auc:.4f}"
)

print(
    f"PR-AUC    : {pr_auc:.4f}"
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        test_prediction,
        target_names=[
            "Real",
            "Fake"
        ],
        zero_division=0
    )
)


# ================================================================
# 20. CONFUSION MATRIX
# ================================================================

cm = confusion_matrix(
    y_test,
    test_prediction
)

print("\nConfusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Real",
        "Fake"
    ]
)

disp.plot()

plt.title(
    "Fake Profile Detection - V2 Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    "confusion_matrix_v2.png",
    dpi=300
)

plt.close()


# ================================================================
# 21. ROC CURVE
# ================================================================

fpr, tpr, _ = roc_curve(
    y_test,
    test_probability
)

plt.figure(
    figsize=(8, 6)
)

plt.plot(
    fpr,
    tpr,
    label=f"XGBoost V2 ROC-AUC = {roc_auc:.4f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)

plt.title(
    "ROC Curve - Leakage-Controlled V2"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "roc_curve_v2.png",
    dpi=300
)

plt.close()


# ================================================================
# 22. PRECISION-RECALL CURVE
# ================================================================

precision_curve, recall_curve, _ = (
    precision_recall_curve(
        y_test,
        test_probability
    )
)

plt.figure(
    figsize=(8, 6)
)

plt.plot(
    recall_curve,
    precision_curve,
    label=f"PR-AUC = {pr_auc:.4f}"
)

plt.xlabel(
    "Recall"
)

plt.ylabel(
    "Precision"
)

plt.title(
    "Precision-Recall Curve - V2"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "precision_recall_curve_v2.png",
    dpi=300
)

plt.close()


# ================================================================
# 23. THRESHOLD ANALYSIS
# ================================================================

print("\n" + "=" * 80)
print("THRESHOLD ANALYSIS - V2")
print("=" * 80)

threshold_results = []

for threshold in np.arange(
    0.10,
    0.96,
    0.05
):

    predictions = (
        test_probability >= threshold
    ).astype(int)

    p = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    r = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    threshold_results.append(
        {
            "threshold": round(
                float(threshold),
                2
            ),

            "precision": round(
                float(p),
                4
            ),

            "recall": round(
                float(r),
                4
            ),

            "f1": round(
                float(f),
                4
            )
        }
    )

threshold_df = pd.DataFrame(
    threshold_results
)

print(
    threshold_df.to_string(
        index=False
    )
)

threshold_df.to_csv(
    "threshold_analysis_v2.csv",
    index=False
)


# ================================================================
# 24. SPECIFIC TIER-1 THRESHOLD RESULT
# ================================================================

tier1_predictions = (
    test_probability >= FAKE_THRESHOLD
).astype(int)

tier1_precision = precision_score(
    y_test,
    tier1_predictions,
    zero_division=0
)

tier1_recall = recall_score(
    y_test,
    tier1_predictions,
    zero_division=0
)

tier1_f1 = f1_score(
    y_test,
    tier1_predictions,
    zero_division=0
)

print("\n" + "=" * 80)
print("PROJECT TIER-1 THRESHOLD")
print("=" * 80)

print(
    f"P(Fake) >= {FAKE_THRESHOLD}"
)

print(
    f"Precision : {tier1_precision:.4f}"
)

print(
    f"Recall    : {tier1_recall:.4f}"
)

print(
    f"F1        : {tier1_f1:.4f}"
)


# ================================================================
# 25. FEATURE IMPORTANCE
# ================================================================

print("\n" + "=" * 80)
print("FEATURE IMPORTANCE - V2")
print("=" * 80)

trained_preprocessor = (
    model.named_steps[
        "preprocessor"
    ]
)

trained_classifier = (
    model.named_steps[
        "classifier"
    ]
)

feature_names = (
    trained_preprocessor
    .get_feature_names_out()
)

importance = (
    trained_classifier
    .feature_importances_
)

importance_df = pd.DataFrame(
    {
        "feature": feature_names,
        "importance": importance
    }
)

importance_df = (
    importance_df
    .sort_values(
        "importance",
        ascending=False
    )
)

print(
    importance_df
    .head(20)
    .to_string(
        index=False
    )
)

importance_df.to_csv(
    "feature_importance_v2.csv",
    index=False
)


# ================================================================
# 26. FEATURE IMPORTANCE PLOT
# ================================================================

top = (
    importance_df
    .head(15)
    .sort_values(
        "importance"
    )
)

plt.figure(
    figsize=(10, 7)
)

plt.barh(
    top["feature"],
    top["importance"]
)

plt.xlabel(
    "Importance"
)

plt.ylabel(
    "Feature"
)

plt.title(
    "Top 15 Features - XGBoost V2"
)

plt.tight_layout()

plt.savefig(
    "feature_importance_v2.png",
    dpi=300
)

plt.close()


# ================================================================
# 27. 5-FOLD CROSS-VALIDATION
# ================================================================

print("\n" + "=" * 80)
print("5-FOLD CROSS-VALIDATION")
print("=" * 80)

# Use the complete feature dataset for CV.
# The pipeline handles preprocessing inside each fold.

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

cv_accuracy = cross_val_score(
    model,
    X,
    y,
    cv=cv,
    scoring="accuracy",
    n_jobs=1
)

cv_precision = cross_val_score(
    model,
    X,
    y,
    cv=cv,
    scoring="precision",
    n_jobs=1
)

cv_recall = cross_val_score(
    model,
    X,
    y,
    cv=cv,
    scoring="recall",
    n_jobs=1
)

cv_f1 = cross_val_score(
    model,
    X,
    y,
    cv=cv,
    scoring="f1",
    n_jobs=1
)

cv_roc_auc = cross_val_score(
    model,
    X,
    y,
    cv=cv,
    scoring="roc_auc",
    n_jobs=1
)

print("\nAccuracy folds:")
print(
    np.round(
        cv_accuracy,
        4
    )
)

print(
    f"Mean Accuracy : {cv_accuracy.mean():.4f}"
)

print(
    f"Std Accuracy  : {cv_accuracy.std():.4f}"
)

print("\nPrecision folds:")
print(
    np.round(
        cv_precision,
        4
    )
)

print(
    f"Mean Precision : {cv_precision.mean():.4f}"
)

print("\nRecall folds:")
print(
    np.round(
        cv_recall,
        4
    )
)

print(
    f"Mean Recall : {cv_recall.mean():.4f}"
)

print("\nF1 folds:")
print(
    np.round(
        cv_f1,
        4
    )
)

print(
    f"Mean F1 : {cv_f1.mean():.4f}"
)

print("\nROC-AUC folds:")
print(
    np.round(
        cv_roc_auc,
        4
    )
)

print(
    f"Mean ROC-AUC : {cv_roc_auc.mean():.4f}"
)


# ================================================================
# 28. SAVE MODEL
# ================================================================

joblib.dump(
    model,
    MODEL_FILE
)

print("\n" + "=" * 80)
print("MODEL SAVED")
print("=" * 80)

print(
    MODEL_FILE
)


# ================================================================
# 29. SAVE FEATURE INFORMATION
# ================================================================

feature_information = {

    "model_version":
        "V2",

    "numeric_features":
        numeric_features,

    "categorical_features":
        categorical_features,

    "removed_leakage_features":
        REMOVED_LEAKAGE_FEATURES,

    "threshold":
        FAKE_THRESHOLD,

    "target":
        "is_fake",

    "label_mapping": {
        "0": "Real",
        "1": "Fake"
    }
}

with open(
    FEATURE_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        feature_information,
        file,
        indent=4
    )


# ================================================================
# 30. SAVE METRICS
# ================================================================

metrics = {

    "model_version":
        "V2",

    "accuracy":
        float(accuracy),

    "precision":
        float(precision),

    "recall":
        float(recall),

    "f1_score":
        float(f1),

    "roc_auc":
        float(roc_auc),

    "pr_auc":
        float(pr_auc),

    "tier1_threshold":
        FAKE_THRESHOLD,

    "tier1_precision":
        float(tier1_precision),

    "tier1_recall":
        float(tier1_recall),

    "tier1_f1":
        float(tier1_f1),

    "training_rows":
        int(len(X_train)),

    "validation_rows":
        int(len(X_val)),

    "test_rows":
        int(len(X_test)),

    "cross_validation": {

        "folds": 5,

        "accuracy_mean":
            float(cv_accuracy.mean()),

        "accuracy_std":
            float(cv_accuracy.std()),

        "precision_mean":
            float(cv_precision.mean()),

        "recall_mean":
            float(cv_recall.mean()),

        "f1_mean":
            float(cv_f1.mean()),

        "roc_auc_mean":
            float(cv_roc_auc.mean())
    },

    "leakage_control": {

        "has_url_removed": True,

        "lang_removed": True,

        "time_zone_removed": True,

        "utc_offset_removed": True,

        "url_removed_from_profile_completeness": True
    }
}

with open(
    METRICS_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )


# ================================================================
# 31. FINAL SUMMARY
# ================================================================

print("\n" + "=" * 80)
print("MODEL TRAINING FINISHED - V2")
print("=" * 80)

print(
    f"""
Dataset:
    Real profiles : {len(real_df)}
    Fake profiles : {len(fake_df)}
    Total         : {len(df)}

Model:
    XGBoost

Version:
    Leakage-Controlled V2

Removed:
    has_url
    lang
    time_zone
    utc_offset

Profile completeness:
    URL excluded

Tier-1 threshold:
    P(Fake) >= {FAKE_THRESHOLD}

FINAL TEST PERFORMANCE:
    Accuracy  = {accuracy:.4f}
    Precision = {precision:.4f}
    Recall    = {recall:.4f}
    F1        = {f1:.4f}
    ROC-AUC   = {roc_auc:.4f}
    PR-AUC    = {pr_auc:.4f}

5-FOLD CROSS-VALIDATION:
    Accuracy  = {cv_accuracy.mean():.4f}
    Precision = {cv_precision.mean():.4f}
    Recall    = {cv_recall.mean():.4f}
    F1        = {cv_f1.mean():.4f}
    ROC-AUC   = {cv_roc_auc.mean():.4f}

Generated files:
    {MODEL_FILE}
    {FEATURE_FILE}
    {METRICS_FILE}

    confusion_matrix_v2.png
    roc_curve_v2.png
    precision_recall_curve_v2.png
    threshold_analysis_v2.csv
    feature_importance_v2.csv
    feature_importance_v2.png
"""
)

print("=" * 80)