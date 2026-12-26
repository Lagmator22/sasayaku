#!/bin/sh
# Copy the committed code to the AI PC. AIPC is a host in ~/.ssh/config.
set -e
cd "$(dirname "$0")/.."
git archive HEAD | ssh -T -o LogLevel=ERROR "${AIPC:-intel-aipc}" "tar -xf - -C sarvam-ovat-voice"
echo "Deployed $(git rev-parse --short HEAD)"
