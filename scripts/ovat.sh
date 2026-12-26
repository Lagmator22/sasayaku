#!/bin/sh
# OVAT's terminal app here, with the models and the Sarvam key on the AI PC.
# Ctrl+R talks. Leaving OVAT stops the server too.
# Pass --offline or SARVAM_OFFLINE=1 to force offline mode (Whisper + Sarvam-30B + Mac say).
cd "$(dirname "$0")/.."
PORT="${VOICE_PORT:-8791}"
OFFLINE_FLAG=""
for arg in "$@"; do
  if [ "$arg" = "--offline" ]; then OFFLINE_FLAG="--offline"; fi
done
if [ "${SARVAM_OFFLINE:-0}" = "1" ]; then OFFLINE_FLAG="--offline"; fi
pipe=$(mktemp -u) && mkfifo -m 600 "$pipe"
ssh -T -o LogLevel=ERROR -o ExitOnForwardFailure=yes -L "${PORT}:127.0.0.1:${PORT}" "${AIPC:-intel-aipc}" \
  "cd sarvam-ovat-voice && set VOICE_PORT=${PORT} && .venv\\Scripts\\python.exe -m sarvam_voice.server --until-eof ${OFFLINE_FLAG}" \
  < "$pipe" > /dev/null 2>&1 &
exec 9> "$pipe"; rm "$pipe"
echo "Starting the voice server on the AI PC (port ${PORT}${OFFLINE_FLAG:+, offline})..."
for _ in $(seq 60); do
  curl -sf -o /dev/null "http://localhost:${PORT}/api/status" && break; sleep 1
done
SARVAM_VOICE_SERVER="http://localhost:${PORT}" .venv/bin/python -m sarvam_voice.tui "$@"
exec 9>&-
