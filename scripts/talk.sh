#!/bin/sh
# Start the agent on the AI PC and open its page here. Ctrl+C stops it.
(until curl -s -o /dev/null http://localhost:8791/; do sleep 1; done; open http://localhost:8791) &
exec ssh -tt -o LogLevel=ERROR -L 8791:127.0.0.1:8791 "${AIPC:-intel-aipc}" \
  "cd sarvam-ovat-voice && .venv\\Scripts\\python.exe -m sarvam_voice.server"
