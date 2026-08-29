from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, HttpUrl

from social_scraper.main import analyze_profile


# ============================================================================
# APP
# ============================================================================

app = FastAPI(
    title="SIH Hybrid Fake Profile Detection API",
    version="6.0",
)


# ============================================================================
# CORS
# ============================================================================

app.add_middleware(
    CORSMiddleware,

    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
        "http://localhost:5175",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
        "http://127.0.0.1:5175",
    ],

    allow_credentials=True,

    allow_methods=["*"],

    allow_headers=["*"],
)


# ============================================================================
# STATIC SCRAPER OUTPUT
# ============================================================================

BASE_DIR = Path(__file__).resolve().parent

FRONTEND_DIR = BASE_DIR / "frontend"

SCRAPER_OUTPUT = (
    BASE_DIR / "scraper_output"
)

SCRAPER_OUTPUT.mkdir(
    parents=True,
    exist_ok=True,
)


app.mount(
    "/static",
    StaticFiles(directory=str(FRONTEND_DIR)),
    name="frontend_static",
)


# This makes:
#
# scraper_output/screenshots/example.png
#
# accessible to React as:
#
# http://127.0.0.1:8000/scraper_output/screenshots/example.png

app.mount(
    "/scraper_output",
    StaticFiles(
        directory=str(SCRAPER_OUTPUT)
    ),
    name="scraper_output",
)


# ============================================================================
# REQUEST
# ============================================================================

class AnalyzeRequest(BaseModel):
    url: HttpUrl


# ============================================================================
# HEALTH
# ============================================================================

@app.get("/", include_in_schema=False)
def root():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/api", include_in_schema=False)
def api_root():
    return {
        "service": "SIH Hybrid Fake Profile Detection",
        "version": "V6",
        "status": "running",
    }


@app.get("/health")
def health():

    return {
        "status": "ok",
        "scraper": "available",
    }


# ============================================================================
# ANALYZE
# ============================================================================

@app.post("/api/analyze")
def analyze(request: AnalyzeRequest):

    url = str(request.url)

    print()
    print("=" * 80)
    print("API REQUEST")
    print("=" * 80)
    print("URL:", url)
    print("=" * 80)

    try:

        result = analyze_profile(
            url
        )

        if not result:
            raise HTTPException(
                status_code=500,
                detail=(
                    "Scraper returned an empty result."
                ),
            )

        # ---------------------------------------------------------------
        # Convert local screenshot path to frontend-accessible URL
        # ---------------------------------------------------------------

        scraping = result.get(
            "scraping",
            {},
        )

        screenshot = scraping.get(
            "screenshot"
        )

        if screenshot:

            screenshot_path = Path(str(screenshot))

            # The scraper normally returns an absolute local path. Convert it
            # into a URL that the React app can request from this API.
            if not screenshot_path.is_absolute():
                screenshot_path = (BASE_DIR / screenshot_path).resolve()

            if screenshot_path.exists():
                try:
                    relative = screenshot_path.relative_to(
                        SCRAPER_OUTPUT.resolve()
                    )
                    scraping["screenshot"] = (
                        "/scraper_output/" + relative.as_posix()
                    )
                except ValueError:
                    # Do not expose arbitrary filesystem paths to the client.
                    scraping["screenshot"] = None
            else:
                scraping["screenshot"] = None

        result[
            "scraping"
        ] = scraping

        # ---------------------------------------------------------------
        # Add API metadata
        # ---------------------------------------------------------------

        result[
            "api"
        ] = {
            "status": "success",
            "version": "V6",
        }

        return result

    except HTTPException:
        raise

    except Exception as exc:

        print(
            "API ERROR:",
            repr(exc),
        )

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )


# ============================================================================
# RUN
# ============================================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "backendapi:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )