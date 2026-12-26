"""The voice page, served on this machine only.

The AI PC may have no microphone (ours is reached over SSH), so the browser
records and plays. The Sarvam key never leaves this process.
"""
from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dotenv import load_dotenv

from sarvam_voice.ledger import ROOT, BudgetExceeded, Ledger
from sarvam_voice.speech import SarvamSpeech, SpeechError

PORT = 8791
MAX_BODY = 2_000_000        # 30 s of 16 kHz mono WAV is under 1 MB
PAGE = Path(__file__).parent / "static" / "index.html"
LOCAL_HOSTS = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}


def make_handler(voice):
    one_turn = threading.Lock()     # one conversation, one turn at a time

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _reply(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data: dict) -> None:
            self._reply(status, json.dumps(data).encode(), "application/json")

        def _allowed(self) -> bool:
            """Another website open in the browser must not spend credits:
            it cannot send this header without a CORS preflight, which this
            server never approves. The Host check stops DNS rebinding."""
            return (self.headers.get("Host") in LOCAL_HOSTS
                    and self.headers.get("X-Voice-Agent") == "1")

        def do_GET(self):
            if self.path == "/":
                self._reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/status":
                self._json(200, {"model": voice.config.model.name,
                                 "spent": round(voice.ledger.spent(), 2),
                                 "cap": voice.ledger.cap})
            elif self.path == "/api/tasks" and self._allowed():
                self._json(200, voice.store.snapshot())
            else:
                self._json(404, {"message": "Not found"})

        def _item(self) -> int | None:
            """The number in /api/<kind>/<number>."""
            number = self.path.rsplit("/", 1)[-1]
            return int(number) if number.isdecimal() else None

        def do_POST(self):
            if not self._allowed():
                return self._json(403, {"message": "Not allowed"})
            try:
                size = int(self.headers.get("Content-Length", 0))
            except ValueError:
                size = 0
            if self.path == "/api/reset":
                with one_turn:
                    voice.reset()
                return self._json(200, {"ok": True})
            if self.path.startswith("/api/done/") and self._item():
                return self._json(200, {"ok": voice.store.set_done(self._item())})
            if self.path.startswith("/api/remind/") and self._item():
                given = voice.remind(self._item())
                return self._json(200 if given else 404, given or {})
            if self.path != "/api/turn":
                return self._json(404, {"message": "Not found"})
            if not 0 < size <= MAX_BODY:
                return self._json(413, {"message": "That recording is too long."})
            audio = self.rfile.read(size)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            with one_turn:
                try:
                    for event in voice.turn(audio):
                        self._line(event)
                except (SpeechError, BudgetExceeded) as exc:
                    self._line({"type": "error", "message": str(exc)})
                except ConnectionError:
                    pass                    # the page was closed
                except Exception as exc:
                    print(f"turn failed: {type(exc).__name__}: {exc}",
                          file=sys.stderr)
                    self._line({"type": "error", "message":
                                f"The agent failed: {type(exc).__name__}"})

        def _line(self, event: dict) -> None:
            self.wfile.write(json.dumps(event, ensure_ascii=False).encode()
                             + b"\n")
            self.wfile.flush()

    return Handler


def main() -> None:
    load_dotenv(ROOT / ".env")
    key = os.environ.get("SARVAM_API_KEY", "").strip()
    if not key:
        sys.exit("No SARVAM_API_KEY. Run: python scripts/set_key.py")
    from sarvam_voice.agent import VoiceAgent
    ledger = Ledger()
    voice = VoiceAgent(SarvamSpeech(key, ledger), ledger)
    server = ThreadingHTTPServer(("127.0.0.1", PORT), make_handler(voice))
    print(f"Voice agent ready: http://localhost:{PORT}  "
          f"(Rs {ledger.spent():.2f} of {ledger.cap:.0f} used)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        voice.close()


if __name__ == "__main__":
    main()
