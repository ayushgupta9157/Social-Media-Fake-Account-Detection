# SIH Frontend — Plain HTML/CSS + Python

The dashboard no longer needs Vite, React, Node.js, npm, or `node_modules` to run.

## Run

From this folder:

```powershell
cd frontend
python server.py
```

Then open:

```text
http://127.0.0.1:8000
```

The same Python/FastAPI process serves:

- `index.html` — dashboard UI
- `styles.css` — dashboard styling
- `/health` — backend health
- `/api/analyze` — real profile analysis
- `/scraper_output/...` — scraper artifacts

The existing React/Vite source files are retained as backup and are not used by the Python UI. Model/training files are not modified.
