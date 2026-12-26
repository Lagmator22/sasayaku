#!/bin/sh
# Start the agent on the AI PC and open its page here. Ctrl+C stops it.
(sleep 12; open "http://localhost:8765") &
exec ssh -tt -o LogLevel=ERROR -L 8765:127.0.0.1:8765 "${AIPC:-intel-aipc}" \
  "cd sarvam-ovat-voice && .venv\\Scripts\\python.exe -m sarvam_voice.server"
