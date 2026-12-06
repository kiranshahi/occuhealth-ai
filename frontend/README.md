# OccuHealth AI — Angular research workspace

Angular 21 standalone application, using signals, HttpClient, TypeScript and responsive CSS. No external UI library is needed.

## Run the live application

Extract the archive into the existing OccuHealth AI project root. You should now have `frontend/`, `api/`, `agent/` and `rag/`.

Prerequisites: Node 22.12+ (22.x) or Node 24.x, Python dependencies, existing fitted model/SHAP artifacts, and Ollama running with `qwen3:4b` installed.

Terminal 1 (project root):
```bash
python -m uvicorn api.main:app --reload
```

Ensure your existing RAG and agent routers are mounted in api/main.py. Visit http://127.0.0.1:8000/docs and verify POST /agent/ask and POST /explain exist.

Terminal 2:
```bash
cd frontend
npm ci
npm start
```

Open http://127.0.0.1:4200.

The CLI development proxy forwards the relative API paths /agent/ask and /explain to the existing FastAPI server at 127.0.0.1:8000. If you use another port, edit proxy.conf.json. No CORS changes are required for this local development setup. The UI is served only on the local loopback interface by default. /rag/** and /predict are also proxied for future use.

## Features

- AI assistant: independent questions via /agent/ask, optional fixed fictional demonstration profile, loading/error/abstention states, session history in memory, actual tool result trace and source links. History is visual only; it is not sent as conversation context.
- Model lab: two non-editable fictional profiles matching the server's demo profiles. Calls /explain directly for classifier probability and signed SHAP contributions; shows the explanation units, baseline, model output and sum for other features.
- About: architecture, research boundaries and human review.
- No persistent chat or worker data storage; do not enter identifiable information.

## Build and test

```bash
npm test
npm run build
```

Output: dist/occuhealth/browser. A production deployment also needs a same-origin reverse proxy for API paths (the Angular development proxy is not included in production builds). Deploy only after security, access-control, privacy and domain review. Do not expose the existing raw feature API publicly.

Verification in the development environment:
- Angular production build passed with strict template checking.
- 5 frontend utility tests passed.
- Browser smoke test passed against explicitly mocked API responses, including citation links, tool trace, combined tool response, abstention, HTTP 503 handling, direct explanation display, positive and negative SHAP bars, mobile layout and no JavaScript page errors.
- The live Ollama model and user's fitted classifier/SHAP artifacts were not available here; validate live results with the real backend.

### Optional browser smoke test (mock API only)

The fixture is NOT active in the live application. Stop the real API and run the fixture instead from the project root:

```bash
python -m uvicorn --app-dir frontend/tests mock_backend:app --port 8000
```

In the frontend directory, keep `npm start` running. In a separate terminal within frontend:

```bash
npm install --no-save playwright
npx playwright install chromium
node tests/browser-smoke.mjs
```

The test numbers and text are fabricated for UI verification. Restart the real API when finished. If you use an existing Chromium or Playwright installation, the test supports environment variables CHROMIUM_PATH, PLAYWRIGHT_MODULE, FRONTEND_URL and SCREENSHOT_DIR.

## Research limitation

The retrospective US NHIS model is not validated to predict future absence or make UK clinical or employment decisions. SHAP describes associations with the model output, not causes. General guidance citations require independent verification. This is a research prototype, not a medical device or production service.
