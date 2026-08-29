from pathlib import Path
import joblib
import numpy as np
from .config import DEFAULT_MODEL, TIER1_THRESHOLD
from .features import FEATURE_COLUMNS


def run_tier1(feature_df, model_path=None):
    path = Path(model_path or DEFAULT_MODEL)
    if not path.exists():
        raise FileNotFoundError(f"Tier-1 model not found: {path}")

    model = joblib.load(path)

    missing = set(FEATURE_COLUMNS) - set(feature_df.columns)
    extra = set(feature_df.columns) - set(FEATURE_COLUMNS)
    if missing:
        raise ValueError(f"Tier-1 feature handoff missing columns: {sorted(missing)}")
    if extra:
        feature_df = feature_df.drop(columns=sorted(extra))

    feature_df = feature_df[FEATURE_COLUMNS]

    probabilities = model.predict_proba(feature_df)[0]
    classes = list(getattr(model, "classes_", []))

    if classes:
        fake_candidates = [i for i, c in enumerate(classes) if str(c).lower() in {"1", "fake", "true"}]
        fake_index = fake_candidates[0] if fake_candidates else (1 if len(probabilities) == 2 else int(np.argmax(probabilities)))
    else:
        fake_index = 1 if len(probabilities) == 2 else int(np.argmax(probabilities))

    fake_probability = float(probabilities[fake_index])
    real_probability = float(1.0 - fake_probability)

    return {
        "model": str(path),
        "feature_count": len(feature_df.columns),
        "feature_columns": FEATURE_COLUMNS,
        "fake_probability": fake_probability,
        "real_probability": real_probability,
        "threshold": TIER1_THRESHOLD,
        "prediction": "FAKE" if fake_probability >= TIER1_THRESHOLD else "REAL",
    }
