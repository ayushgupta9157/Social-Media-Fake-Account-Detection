import joblib

MODEL_FILE = "fake_profile_tier1_model_v2.joblib"

print("=" * 60)
print("TESTING SAVED FAKE PROFILE MODEL")
print("=" * 60)

model = joblib.load(MODEL_FILE)

print("Model loaded successfully!")
print("Model type:", type(model))

print("=" * 60)
print("MODEL IS READY FOR PREDICTION")
print("=" * 60)