#!/bin/sh
# OVAT's terminal app here, with the models and the Sarvam key on the AI PC.
# Ctrl+R talks. Leaving OVAT stops the server too.
cd "$(dirname "$0")/.."
pipe=$(mktemp -u) && mkfifo -m 600 "$pipe"
ssh -T -o LogLevel=ERROR -o ExitOnForwardFailure=yes -L 8791:127.0.0.1:8791 "${AIPC:-intel-aipc}" \
  "cd sarvam-ovat-voice && .venv\\Scripts\\python.exe -m sarvam_voice.server --until-eof" \
  < "$pipe" > /dev/null 2>&1 &
exec 9> "$pipe"; rm "$pipe"
echo "Starting the voice server on the AI PC..."
for _ in $(seq 60); do
  curl -sf -o /dev/null http://localhost:8791/api/status && break; sleep 1
done
.venv/bin/python -m sarvam_voice.tui "$@"
exec 9>&-
