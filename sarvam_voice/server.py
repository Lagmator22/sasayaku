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
from sarvam_voice.speech import SarvamSpeech, SpeechError, early_voice

PORT = int(os.environ.get("VOICE_PORT", 8791))
MAX_BODY = 2_000_000        # 30 s of 16 kHz mono WAV is under 1 MB
PAGE = Path(__file__).parent / "static" / "index.html"
LOCAL_HOSTS = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}


def make_handler(voice, gateway):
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
            elif self.path == "/v3/models":
                self._json(200, {"object": "list", "data": [
                    {"id": m, "object": "model"} for m in gateway.models()]})
            elif self.path == "/api/tasks" and self._allowed():
                self._json(200, voice.store.snapshot())
            else:
                self._json(404, {"message": "Not found"})

        def _item(self) -> int | None:
            """The number in /api/<kind>/<number>."""
            number = self.path.rsplit("/", 1)[-1]
            return int(number) if number.isdecimal() else None

        def _chat(self) -> None:
            """OpenAI's chat API, for OVAT in a terminal on another machine."""
            # A JSON content type also needs a CORS preflight (see _allowed).
            # The exact type: "text/plain;x=json" would not need one.
            kind = (self.headers.get("Content-Type") or "").split(";")[0]
            origin = self.headers.get("Origin")
            if (self.headers.get("Host") not in LOCAL_HOSTS
                    or kind.strip().lower() != "application/json"
                    or (origin and origin.removeprefix("http://")
                        not in LOCAL_HOSTS)):
                return self._json(403, {"error": {"message": "Not allowed"}})
            started = False
            try:
                body = json.loads(self.rfile.read(
                    int(self.headers.get("Content-Length", 0))))
                for piece in gateway.chat(body):
                    if not started:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        started = True
                    self.wfile.write(piece)
                    self.wfile.flush()
            except ConnectionError:
                pass
            except Exception as exc:
                print(f"chat failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                if not started:
                    self._json(400, {"error": {"message": str(exc)}})

        def _speech(self, size: int) -> None:
            """One recording to text, or one reply to sound."""
            data = self.rfile.read(size)
            started = False
            try:
                if self.path == "/api/listen":
                    return self._json(200, voice.speech.transcribe(data))
                asked = json.loads(data)
                for piece in voice.speech.stream(asked["text"], asked.get("heard")):
                    if not started:
                        self.send_response(200)
                        self.send_header("Content-Type", "audio/pcm")
                        self.end_headers()
                        started = True
                    self.wfile.write(piece)
                    self.wfile.flush()
            except ConnectionError:
                pass                        # interrupted: stop paying attention
            except (SpeechError, BudgetExceeded) as exc:
                if not started:
                    self._json(400, {"message": str(exc)})

        def do_POST(self):
            if self.path == "/v3/chat/completions":
                return self._chat()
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
            if self.path not in ("/api/turn", "/api/listen", "/api/speak"):
                return self._json(404, {"message": "Not found"})
            if not 0 < size <= MAX_BODY:
                return self._json(413, {"message": "That recording is too long."})
            if self.path in ("/api/listen", "/api/speak"):
                return self._speech(size)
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
    from sarvam_voice.gateway import Gateway
    ledger = Ledger()
    voice = VoiceAgent(SarvamSpeech(key, ledger), ledger)
    server = ThreadingHTTPServer(("127.0.0.1", PORT), make_handler(
        voice, Gateway(key, ledger, script=voice.speech.script
                       if early_voice() else None)))
    if "--until-eof" in sys.argv:       # stop when the SSH session goes away
        threading.Thread(target=lambda: (sys.stdin.read(), server.shutdown()),
                         daemon=True).start()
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
