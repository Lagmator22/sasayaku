# Sasayaku Public Web Demo (Not Published Yet)

This folder prepares a small, rate-limited web version of Sasayaku that anyone
can open in a browser while keeping `SARVAM_API_KEY` strictly on the server.

## Safeguards built into `sarvam_voice/demo.py`

- **Hard daily rupee cap:** `DEMO_DAILY_CAP_INR` (default Rs 25/day, always
  clamped at or below `SARVAM_BUDGET_INR`). New requests receive HTTP `429`
  before any paid call once the daily cap is reached.
- **Per-visitor limit:** `DEMO_VISITOR_TURNS` (default 5 turns/visitor/day) and
  `DEMO_VISITOR_RPM` (default 3 requests/minute/visitor).
- **Visitor isolation:** Each visitor gets their own ephemeral SQLite task
  store and conversation session.
- **Reduced attack surface:** Only serves `/`, `/api/status`, `/api/tasks`,
  `/api/turn`, `/api/reset`, and `/api/done/<id>`. Does not expose the OpenAI
  chat proxy (`/v3/*`), raw STT/TTS endpoints, offline toggle, or local file
  access. Sets `Content-Security-Policy`, `X-Frame-Options: DENY`, and
  same-origin checks. Never returns `SARVAM_API_KEY` or stack traces.

## Run locally to review before publishing

```sh
DEMO_DAILY_CAP_INR=25 DEMO_VISITOR_TURNS=5 \
  .venv/bin/python -m sarvam_voice.demo
# Open http://127.0.0.1:8792
```

## Deploy later (when you decide to publish)

Build `demo/Dockerfile` on Cloud Run, Fly.io, or Render with `SARVAM_API_KEY`
stored in that platform's secret manager (never baked into the image) and
`DEMO_TRUST_PROXY=1` behind HTTPS.
