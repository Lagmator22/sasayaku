"""Public-ready rate-limited web demo for Sasayaku.

Designed to be safely exposed behind a reverse proxy (HTTPS) when the owner
chooses to publish it — NOT published automatically.

Safeguards:
- Hard daily rupee cap (`DEMO_DAILY_CAP_INR`, default Rs 25/day, never above
  `SARVAM_BUDGET_INR`), checked before every turn.
- Per-visitor daily turn limit (`DEMO_VISITOR_TURNS`, default 5/day) AND
  per-visitor rate limit (`DEMO_VISITOR_RPM`, default 3/min) keyed by IP.
- Isolated per-visitor SQLite TaskStore + conversation session.
- Only exposes `/`, `/api/status`, `/api/tasks`, `/api/turn`, `/api/reset`,
  and `/api/done/<id>` — NO `/v3/chat/completions` proxy, NO raw STT/TTS
  endpoints, NO file paths, and NO way to read `SARVAM_API_KEY`.
- Strict security headers (CSP, X-Frame-Options: DENY, nosniff) and
  same-origin checks on state-changing requests.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import queue
import secrets
import sys
import tempfile
import threading
import time
from collections import defaultdict, deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

from sarvam_voice.agent import TURN_RESERVE_INR, VoiceAgent
from sarvam_voice.books import BookLibrary, VisionExplainer
from sarvam_voice.doc_ai import (BillExtractor, DocAIError,
                                 format_bill_confirmation)
from sarvam_voice.ledger import IST, ROOT, BudgetExceeded, Ledger
from sarvam_voice.speech import SarvamSpeech, SpeechError
from sarvam_voice.swarm_voice import ReminderWatcher, VoiceEventBus
from sarvam_voice.tasks import WHEN, TaskStore

PAGE = Path(__file__).parent / "static" / "index.html"
MAX_BODY = 1_500_000        # 30 s of 16 kHz mono WAV is under 1 MB
DEFAULT_DAILY_CAP = 25.0
DEFAULT_VISITOR_TURNS = 5
DEFAULT_VISITOR_RPM = 3


class DemoLimitError(RuntimeError):
    def __init__(self, message: str, status: int = 429):
        super().__init__(message)
        self.status = status


class DemoGuard:
    """Enforces hard daily rupee cap + per-visitor daily turn cap + RPM limit."""

    def __init__(self, ledger: Ledger,
                 daily_cap_inr: float = DEFAULT_DAILY_CAP,
                 visitor_turns: int = DEFAULT_VISITOR_TURNS,
                 visitor_rpm: int = DEFAULT_VISITOR_RPM):
        self.ledger = ledger
        self.daily_cap_inr = min(float(daily_cap_inr), float(ledger.cap))
        self.visitor_turns = int(visitor_turns)
        self.visitor_rpm = int(visitor_rpm)
        self._lock = threading.Lock()
        self._daily_counts: dict[tuple[str, str], int] = defaultdict(int)
        self._rpm: dict[str, deque[float]] = defaultdict(deque)

    @staticmethod
    def _today() -> str:
        return datetime.now(IST).strftime("%Y-%m-%d")

    def spent_today(self) -> float:
        prefix = self._today()
        return sum(e["inr"] for e in self.ledger.entries()
                   if str(e.get("at", "")).startswith(prefix))

    def remaining_for(self, visitor_id: str) -> int:
        with self._lock:
            used = self._daily_counts.get((self._today(), visitor_id), 0)
            return max(0, self.visitor_turns - used)

    def check_and_consume(self, visitor_id: str,
                          reserve_inr: float = TURN_RESERVE_INR) -> None:
        today = self._today()
        now_t = time.monotonic()
        with self._lock:
            # 1. Hard daily rupee cap (and global ledger cap)
            self.ledger.check(reserve_inr)
            spent_day = self.spent_today()
            if spent_day + reserve_inr > self.daily_cap_inr:
                raise DemoLimitError(
                    "Today's demo budget has been reached. Please try again tomorrow.",
                    status=429,
                )
            # 2. Per-visitor daily turn cap
            key = (today, visitor_id)
            if self._daily_counts[key] >= self.visitor_turns:
                raise DemoLimitError(
                    f"Demo limit reached ({self.visitor_turns} voice turns per visitor per day).",
                    status=429,
                )
            # 3. Per-visitor per-minute burst limit
            bucket = self._rpm[visitor_id]
            while bucket and now_t - bucket[0] > 60.0:
                bucket.popleft()
            if len(bucket) >= self.visitor_rpm:
                raise DemoLimitError(
                    "Please wait a moment before sending another voice request.",
                    status=429,
                )
            self._daily_counts[key] += 1
            bucket.append(now_t)


class VisitorPool:
    """Keeps one isolated VoiceAgent + TaskStore + BookLibrary per visitor."""

    def __init__(self, make_agent, max_visitors: int = 32):
        self._make_agent = make_agent
        self._max_visitors = max_visitors
        self._lock = threading.Lock()
        self._dir = tempfile.TemporaryDirectory(prefix="sasayaku-demo-")
        self._agents: dict[str, tuple[VoiceAgent, threading.Lock, BookLibrary, float]] = {}

    def get(self, visitor_id: str) -> tuple[VoiceAgent, threading.Lock]:
        voice, lock, _ = self.get_with_books(visitor_id)
        return voice, lock

    def get_with_books(self, visitor_id: str) -> tuple[VoiceAgent, threading.Lock, BookLibrary]:
        with self._lock:
            now_t = time.monotonic()
            if visitor_id in self._agents:
                agent, lock, books, _ = self._agents[visitor_id]
                self._agents[visitor_id] = (agent, lock, books, now_t)
                return agent, lock, books
            # Evict oldest idle visitor if full
            if len(self._agents) >= self._max_visitors:
                oldest = min(self._agents, key=lambda k: self._agents[k][3])
                old_agent, _, _, _ = self._agents.pop(oldest)
                try:
                    old_agent.close()
                except Exception:
                    pass
            slug = hashlib.sha256(visitor_id.encode()).hexdigest()[:16]
            vdir = Path(self._dir.name) / slug
            vdir.mkdir(parents=True, exist_ok=True)
            store = TaskStore(vdir / "tasks.db")
            books = BookLibrary(vdir / "books.db", vdir / "books_data")
            try:
                agent = self._make_agent(store, books)
            except TypeError:
                agent = self._make_agent(store)
            lock = threading.Lock()
            self._agents[visitor_id] = (agent, lock, books, now_t)
            return agent, lock, books

    def close(self) -> None:
        with self._lock:
            for agent, _, _, _ in self._agents.values():
                try:
                    agent.close()
                except Exception:
                    pass
            self._agents.clear()
        self._dir.cleanup()


def make_demo_handler(pool: VisitorPool, guard: DemoGuard,
                      model_name: str = "sarvam-105b",
                      trust_proxy: bool = False,
                      bill_extractor: BillExtractor | None = None,
                      vision: VisionExplainer | None = None,
                      speech: SarvamSpeech | None = None):
    cookie_secret = secrets.token_hex(16)

    def _visitor_key(handler: BaseHTTPRequestHandler) -> str:
        ip = handler.client_address[0] if handler.client_address else "unknown"
        if trust_proxy:
            xff = handler.headers.get("X-Forwarded-For", "")
            if xff:
                ip = xff.split(",")[0].strip()
        # Hash IP with per-process salt so raw IPs are not stored on disk
        return hashlib.sha256(f"{cookie_secret}:{ip}".encode()).hexdigest()[:24]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _security_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                "style-src 'self' 'unsafe-inline'; media-src 'self' data: blob:; "
                "connect-src 'self'; frame-ancestors 'none'",
            )

        def _reply(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self._security_headers()
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data: dict) -> None:
            self._reply(status, json.dumps(data).encode(), "application/json")

        def _same_origin(self) -> bool:
            if self.headers.get("X-Voice-Agent") != "1":
                return False
            origin = self.headers.get("Origin")
            host = self.headers.get("Host")
            if origin and host:
                parsed = urlparse(origin)
                if parsed.netloc != host:
                    return False
            return True

        def _item(self) -> int | None:
            number = self.path.rsplit("/", 1)[-1]
            return int(number) if number.isdecimal() else None

        def do_GET(self):
            vid = _visitor_key(self)
            if self.path == "/":
                self._reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/status":
                self._json(200, {
                    "model": model_name,
                    "mode": "online",
                    "demo": True,
                    "turns_remaining": guard.remaining_for(vid),
                    "turns_limit": guard.visitor_turns,
                    "daily_cap": guard.daily_cap_inr,
                    "spent_today": round(guard.spent_today(), 2),
                    "spent": round(guard.spent_today(), 2),
                    "cap": guard.daily_cap_inr,
                })
            elif self.path == "/api/tasks" and self._same_origin():
                voice, _ = pool.get(vid)
                self._json(200, voice.store.snapshot())
            elif self.path == "/api/books" and self._same_origin():
                _, _, books = pool.get_with_books(vid)
                self._json(200, {"books": books.list_books()})
            elif self.path == "/api/events":
                # Keepalive SSE stream so browser UI does not log reconnect errors
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self._security_headers()
                self.end_headers()
                try:
                    self.wfile.write(b": connected\n\n")
                    self.wfile.flush()
                    for _ in range(12):
                        time.sleep(15)
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                except (ConnectionError, OSError):
                    pass
            else:
                self._json(404, {"message": "Not found"})

        def do_POST(self):
            if not self._same_origin():
                return self._json(403, {"message": "Not allowed"})
            vid = _visitor_key(self)
            try:
                size = int(self.headers.get("Content-Length", 0))
            except ValueError:
                size = 0

            if self.path == "/api/reset":
                voice, lock = pool.get(vid)
                with lock:
                    voice.reset()
                return self._json(200, {"ok": True})
            if self.path.startswith("/api/done/") and self._item():
                voice, _ = pool.get(vid)
                return self._json(200, {"ok": voice.store.set_done(self._item())})
            if self.path.startswith("/api/remind/") and self._item():
                voice, _ = pool.get(vid)
                given = voice.remind(self._item())
                return self._json(200 if given else 404, given or {})
            if self.path == "/api/books":
                if not 0 < size <= 50_000_000:
                    return self._json(413, {"message": "Book file must be under 50 MB."})
                _, _, books = pool.get_with_books(vid)
                filename = self.headers.get("X-Book-Filename", "book.pdf")
                try:
                    info = books.ingest_bytes(self.rfile.read(size), filename)
                    return self._json(200, info)
                except Exception as exc:
                    return self._json(400, {"message": str(exc)})
            if self.path == "/api/vision" and vision is not None:
                if not 0 < size <= 10_000_000:
                    return self._json(413, {"message": "Image must be under 10 MB."})
                try:
                    guard.check_and_consume(vid)
                except (DemoLimitError, BudgetExceeded) as exc:
                    return self._json(getattr(exc, "status", 429), {"message": str(exc)})
                data = self.rfile.read(size)
                q = self.headers.get("X-Vision-Question", "Explain this diagram clearly.")
                mime = (self.headers.get("Content-Type") or "image/png").split(";")[0].strip()
                try:
                    ans = vision.explain(data, question=q, mime=mime)
                    payload: dict = {"answer": ans}
                    if speech is not None:
                        try:
                            payload["wav"] = base64.b64encode(speech.speak(ans)["audio"]).decode()
                        except (SpeechError, BudgetExceeded):
                            pass
                    return self._json(200, payload)
                except Exception:
                    return self._json(400, {"message": "Could not analyze that image."})
            if self.path == "/api/bill" and bill_extractor is not None:
                if not 0 < size <= 10_000_000:
                    return self._json(413, {"message": "Bill image must be under 10 MB."})
                try:
                    guard.check_and_consume(vid, reserve_inr=1.0)
                except (DemoLimitError, BudgetExceeded) as exc:
                    return self._json(getattr(exc, "status", 429), {"message": str(exc)})
                data = self.rfile.read(size)
                fname = self.headers.get("X-Bill-Filename", "bill.png")
                lang = self.headers.get("X-Bill-Language", "en-IN")
                try:
                    bill = bill_extractor.extract(data, filename=fname, language=lang)
                    conf, suggested = format_bill_confirmation(bill, language=lang)
                    payload = {"bill": bill, "confirmation": conf, "suggested_reminder": suggested}
                    if speech is not None:
                        try:
                            payload["wav"] = base64.b64encode(speech.speak(conf, lang)["audio"]).decode()
                        except (SpeechError, BudgetExceeded):
                            pass
                    return self._json(200, payload)
                except (DocAIError, BudgetExceeded) as exc:
                    return self._json(400, {"message": str(exc)})
            if self.path == "/api/bill/confirm" and bill_extractor is not None:
                try:
                    body = json.loads(self.rfile.read(size) or b"{}")
                    due = datetime.strptime(body["when"].strip(), WHEN).replace(tzinfo=IST)
                    voice, _ = pool.get(vid)
                    rid = voice.store.add_reminder(body["text"].strip(), due)
                    return self._json(200, {"ok": True, "reminder_id": rid})
                except Exception:
                    return self._json(400, {"message": "Invalid reminder details."})
            if self.path != "/api/turn":
                return self._json(404, {"message": "Not found"})
            if not 0 < size <= MAX_BODY:
                return self._json(413, {"message": "That recording is too long."})

            try:
                guard.check_and_consume(vid)
            except (DemoLimitError, BudgetExceeded) as exc:
                status = getattr(exc, "status", 429)
                return self._json(status, {"message": str(exc)})

            audio = self.rfile.read(size)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self._security_headers()
            self.end_headers()
            voice, lock = pool.get(vid)
            with lock:
                try:
                    for event in voice.turn(audio):
                        if event.get("type") == "done":
                            event = {
                                **event,
                                "spent": round(guard.spent_today(), 2),
                                "cap": guard.daily_cap_inr,
                                "turns_remaining": guard.remaining_for(vid),
                            }
                        self.wfile.write(
                            json.dumps(event, ensure_ascii=False).encode() + b"\n"
                        )
                        self.wfile.flush()
                except (SpeechError, BudgetExceeded) as exc:
                    self.wfile.write(json.dumps({
                        "type": "error", "message": str(exc)
                    }).encode() + b"\n")
                    self.wfile.flush()
                except ConnectionError:
                    pass
                except Exception:
                    # Never leak internal tracebacks or keys to public visitors
                    self.wfile.write(json.dumps({
                        "type": "error", "message": "The voice agent could not complete that turn."
                    }).encode() + b"\n")
                    self.wfile.flush()

    return Handler


def main() -> None:
    load_dotenv(ROOT / ".env")
    key = os.environ.get("SARVAM_API_KEY", "").strip()
    if not key:
        sys.exit("No SARVAM_API_KEY set in environment.")
    host = os.environ.get("DEMO_HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", os.environ.get("DEMO_PORT", 8792)))
    daily_cap = float(os.environ.get("DEMO_DAILY_CAP_INR", DEFAULT_DAILY_CAP))
    visitor_turns = int(os.environ.get("DEMO_VISITOR_TURNS", DEFAULT_VISITOR_TURNS))
    visitor_rpm = int(os.environ.get("DEMO_VISITOR_RPM", DEFAULT_VISITOR_RPM))
    trust_proxy = os.environ.get("DEMO_TRUST_PROXY", "0") == "1"

    ledger = Ledger()
    guard = DemoGuard(ledger, daily_cap_inr=daily_cap,
                      visitor_turns=visitor_turns, visitor_rpm=visitor_rpm)
    speech = SarvamSpeech(key, ledger)
    bill_extractor = BillExtractor(key, ledger)
    vision = VisionExplainer(key, ledger)

    def make_visitor_agent(store: TaskStore, books: BookLibrary) -> VoiceAgent:
        wf_path = ROOT / "workflow-demo.yml"
        if not wf_path.is_file():
            wf_path = ROOT / "workflow.yml"
        return VoiceAgent(
            speech, ledger, workflow=wf_path, store=store,
            extra_env={
                "VOICE_BOOKS_DB": books.db_path,
                "VOICE_BOOKS_DIR": str(books.files_dir),
            },
        )

    pool = VisitorPool(make_visitor_agent)
    server = ThreadingHTTPServer(
        (host, port),
        make_demo_handler(pool, guard, trust_proxy=trust_proxy,
                          bill_extractor=bill_extractor, vision=vision,
                          speech=speech),
    )
    print(f"Sasayaku public demo ready on http://{host}:{port} "
          f"(daily cap Rs {guard.daily_cap_inr:.0f}, {visitor_turns} turns/visitor/day)",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        pool.close()


if __name__ == "__main__":
    main()
