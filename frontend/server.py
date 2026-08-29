"""Run the complete SIH app from the frontend folder without Node/Vite."""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import uvicorn

if __name__ == "__main__":
    uvicorn.run("backendapi:app", host="127.0.0.1", port=8000, reload=False)
