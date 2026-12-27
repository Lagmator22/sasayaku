FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
    WEB_TUI_HOST=0.0.0.0 \
    WEB_TUI_PORT=7860 \
    PORT=7860 \
    WEB_TUI_VOICE_PORT=8793 \
    SASAYAKU_DATA_DIR=/tmp/sasayaku-data \
    CHROME_HEADLESS=1 \
    CHROME_NO_SANDBOX=1 \
    CHROME_CDP_URL= \
    HF_SPACE=1 \
    DEMO_TRUST_PROXY=1 \
    DEMO_DAILY_CAP_INR=30 \
    DEMO_VISITOR_TURNS=25

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl fonts-noto fonts-noto-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-cloud.txt .
RUN pip install --no-cache-dir -r requirements-cloud.txt \
    && playwright install --with-deps chromium \
    && chmod -R 755 /ms-playwright

COPY sarvam_voice ./sarvam_voice
COPY workflow-pro.yml ./workflow-pro.yml

# Create writable clean runtime directory for non-root HF Spaces user (uid 1000)
RUN useradd -m -u 1000 user \
    && mkdir -p /tmp/sasayaku-data \
    && chown -R user:user /app /tmp/sasayaku-data
USER user

EXPOSE 7860
CMD ["python", "-m", "sarvam_voice.web_tui"]
