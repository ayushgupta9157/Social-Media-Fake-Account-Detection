# SocialShield Frontend V6

A frontend-only simulation of the hybrid fake-profile detection workflow.

## Flow
URL Analysis -> Requests -> Playwright -> Evidence -> Evidence Score -> Tier-1 XGBoost -> conditional Tier-2 Gemini -> Final Decision.

## Run
Open `index.html` in a browser, or serve the folder:

```bash
python -m http.server 8000
```

Then open http://localhost:8000

This frontend intentionally simulates the pipeline. To connect it to the V6 Python backend, expose the backend through a local API and replace `analyze()` in `app.js` with a fetch call.
