#!/bin/sh
# Launch Google Chrome on macOS with remote debugging enabled on port 9222
# so Sasayaku's Chrome MCP agent can control your real tabs live.
exec "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  --remote-debugging-port="${CHROME_DEBUG_PORT:-9222}" \
  --user-data-dir="${HOME}/.sasayaku-chrome" \
  "$@"
