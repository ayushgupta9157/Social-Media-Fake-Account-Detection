from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "scraper_output"
SCREENSHOT_DIR = OUTPUT_DIR / "screenshots"
DEFAULT_MODEL = BASE_DIR / "models" / "fake_profile_tier1_model_v2.joblib"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/151.0.0.0 Safari/537.36"
)

REQUEST_TIMEOUT = 25
PLAYWRIGHT_TIMEOUT = 45000

TIER1_THRESHOLD = 0.65
TIER1_BORDERLINE = 0.50
MIN_EVIDENCE_SCORE = 50

for p in (OUTPUT_DIR, SCREENSHOT_DIR):
    p.mkdir(parents=True, exist_ok=True)
