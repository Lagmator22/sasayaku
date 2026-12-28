"""The voice page, served on this machine only.

The AI PC may have no microphone (ours is reached over SSH), so the browser
records and plays. The Sarvam key never leaves this process.
"""
from __future__ import annotations

import base64
import json
import os
import queue
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from dotenv import load_dotenv

from sarvam_voice.books import BookLibrary, VisionExplainer
from sarvam_voice import desktop_mcp
from sarvam_voice.doc_ai import (BillExtractor, DocAIError,
                                 format_bill_confirmation)
from sarvam_voice.ledger import ROOT, BudgetExceeded, Ledger
from sarvam_voice.local_speech import (ModeState, OfflineAwareSpeech,
                                       OfflineTTSRequired, is_offline_forced)
from sarvam_voice.prism import PrismClient, PrismError
from sarvam_voice.speech import SarvamSpeech, SpeechError, early_voice
from sarvam_voice.swarm_voice import (ReminderWatcher, SubagentSwarm,
                                      VoiceEventBus)
from sarvam_voice.tasks import IST, WHEN
from sarvam_voice.translate import TranslateError, Translator

PORT = int(os.environ.get("VOICE_PORT", 8791))
MAX_BODY = 2_000_000        # 30 s of 16 kHz mono WAV is under 1 MB
PAGE = Path(__file__).parent / "static" / "index.html"
LOCAL_HOSTS = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}


def make_handler(voice, gateway, mode: ModeState | None = None,
                 bill_extractor: BillExtractor | None = None,
                 translator: Translator | None = None,
                 books: BookLibrary | None = None,
                 vision: VisionExplainer | None = None,
                 bus: VoiceEventBus | None = None,
                 swarm: SubagentSwarm | None = None,
                 prism: PrismClient | None = None):
    one_turn = threading.Lock()     # one conversation, one turn at a time
    state = mode or getattr(gateway, "mode", None) or ModeState()
    book_lib = books or BookLibrary()
    event_bus = bus or VoiceEventBus(getattr(voice, "speech", None))
    pending_images: list[dict] = []  # [{"bytes": ..., "mime": ..., "name": ..., "path": ...}]

    def _decode_custom(headers) -> str:
        raw = headers.get("X-Custom-Instructions-B64", "").strip()
        if not raw:
            return ""
        try:
            return base64.b64decode(raw).decode("utf-8", errors="ignore").strip()[:500]
        except Exception:
            return ""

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
            elif self.path == "/static/duplex.js":
                self._reply(200, (PAGE.parent / "duplex.js").read_bytes(), "application/javascript; charset=utf-8")
            elif self.path == "/api/status":
                cloud_model = getattr(getattr(voice, "config", None), "model", None)
                model_name = cloud_model.name if cloud_model else "sarvam-105b"
                self._json(200, {
                    "model": "sarvam-30b" if state.offline else model_name,
                    "spent": round(voice.ledger.spent(), 2),
                    "cap": voice.ledger.cap,
                    "local_available": True,
                    **state.status(cloud_model=model_name),
                })
            elif self.path == "/v3/models":
                self._json(200, {"object": "list", "data": [
                    {"id": m, "object": "model"} for m in gateway.models()]})
            elif self.path == "/api/tasks" and self._allowed():
                self._json(200, voice.store.snapshot())
            elif self.path == "/api/books" and self._allowed():
                self._json(200, {"books": book_lib.list_books()})
            elif self.path == "/api/uploads" and self._allowed():
                self._json(200, {"uploads": book_lib.recent_uploads(limit=20)})
            elif self.path == "/api/swarm/jobs" and self._allowed():
                jobs = swarm.jobs() if swarm is not None else []
                self._json(200, {"jobs": jobs, "recent_events": event_bus.recent(15)})
            elif self.path == "/api/prefs" and self._allowed():
                sp = getattr(voice.speech, "online", voice.speech)
                self._json(200, {
                    "emotion_level": getattr(sp, "emotion_level", "expressive"),
                    "pace": getattr(sp, "pace", 1.0),
                    "language": getattr(sp, "language_override", "auto"),
                    "expressive_available": bool(early_voice()),
                })
            elif self.path == "/api/desktop/status" and self._allowed():
                snap = desktop_mcp.get_system_snapshot()
                snap["open_apps"] = desktop_mcp.list_running_apps()[:12]
                snap["prism_available"] = prism is not None
                self._json(200, snap)
            elif self.path == "/api/desktop/screen" and self._allowed():
                try:
                    jpg = desktop_mcp.capture_screen_jpeg(max_side=960, quality=72)
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(jpg)
                except Exception as exc:
                    self._json(503, {"message": str(exc)})
            elif self.path == "/api/events":
                if self.headers.get("Host") not in LOCAL_HOSTS:
                    return self._json(403, {"message": "Not allowed"})
                self._events()
            else:
                self._json(404, {"message": "Not found"})

        def _events(self) -> None:
            """Server-Sent Events stream for live multi-agent chatter and proactive reminders."""
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            q, unsub = event_bus.subscribe()
            try:
                self.wfile.write(b": connected\n\n")
                self.wfile.flush()
                while True:
                    try:
                        ev = q.get(timeout=15)
                        payload = json.dumps(ev, ensure_ascii=False).encode()
                        self.wfile.write(b"data: " + payload + b"\n\n")
                        self.wfile.flush()
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
            except (ConnectionError, OSError):
                pass
            finally:
                unsub()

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
            except OfflineTTSRequired as local_tts:
                if not started:
                    self.send_response(204)
                    self.send_header("X-Voice-Mode", "offline")
                    self.send_header("X-Voice-Language", local_tts.language)
                    self.end_headers()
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
            if self.path == "/api/mode":
                body = json.loads(self.rfile.read(size) or b"{}")
                state.set_forced(bool(body.get("offline")))
                return self._json(200, state.status())
            if self.path == "/api/prefs":
                body = json.loads(self.rfile.read(size) or b"{}")
                sp = getattr(voice.speech, "online", voice.speech)
                if sp is not None:
                    emo = str(body.get("emotion_level", getattr(sp, "emotion_level", "expressive"))).strip().lower()
                    if emo in ("off", "warm", "expressive"):
                        sp.emotion_level = emo
                    if "pace" in body:
                        try:
                            sp.pace = max(0.75, min(1.35, float(body["pace"])))
                        except (TypeError, ValueError):
                            pass
                    if "language" in body:
                        sp.language_override = str(body["language"]).strip() or "auto"
                return self._json(200, {
                    "emotion_level": getattr(sp, "emotion_level", "expressive"),
                    "pace": getattr(sp, "pace", 1.0),
                    "language": getattr(sp, "language_override", "auto"),
                    "expressive_available": bool(early_voice()),
                })
            if self.path == "/api/prism/check":
                body = json.loads(self.rfile.read(size) or b"{}")
                action_text = (body.get("text") or "").strip()[:1000]
                if not action_text:
                    return self._json(400, {"message": "Provide text to assess."})
                if state.offline or prism is None:
                    risky = desktop_mcp._is_risky(action_text)
                    return self._json(200, {
                        "model": "local-heuristic",
                        "needs_approval": risky,
                        "risk_probability": 0.9 if risky else 0.05,
                        "domain": "desktop",
                        "domain_confidence": 1.0,
                        "urgency_level": "1",
                    })
                try:
                    return self._json(200, prism.assess_action(action_text))
                except (PrismError, BudgetExceeded) as exc:
                    return self._json(400, {"message": str(exc)})
            if self.path == "/api/desktop/action":
                body = json.loads(self.rfile.read(size) or b"{}")
                kind = (body.get("kind") or "system").strip().lower()
                action = (body.get("action") or "").strip()
                value = str(body.get("value") or "")
                confirmed = bool(body.get("confirmed", False))
                if not action:
                    return self._json(400, {"message": "Action is required."})
                prism_res = None
                if not confirmed and not state.offline and prism is not None and kind in ("click", "type"):
                    try:
                        prism_res = prism.assess_action(f"{kind}: {action} {value}")
                        if prism_res.get("needs_approval"):
                            return self._json(200, {
                                "ok": False,
                                "approval_required": True,
                                "message": "Sarvam Prism flagged this action as sensitive. Confirm to proceed.",
                                "prism": prism_res,
                            })
                    except Exception:
                        pass
                if kind == "open_app":
                    out = desktop_mcp.desktop_open_app(action)
                elif kind == "read_ui":
                    out = desktop_mcp.desktop_read_ui()
                elif kind == "see_screen":
                    out = desktop_mcp.desktop_see_screen(value or action)
                elif kind == "click":
                    out = desktop_mcp.desktop_click_element(action, value, confirmed=confirmed)
                elif kind == "note":
                    out = desktop_mcp.desktop_files_notes("create_note", title=action, body=value)
                elif kind == "find_files":
                    out = desktop_mcp.desktop_files_notes("find_files", query=value or action)
                else:
                    out = desktop_mcp.run_system_action(action, value)
                return self._json(200, {"ok": True, "result": out, "prism": prism_res})
            if self.path == "/api/bill":
                return self._bill(size)
            if self.path == "/api/bill/confirm":
                return self._bill_confirm(size)
            if self.path == "/api/translate":
                return self._translate(size)
            if self.path == "/api/books":
                return self._upload_book(size)
            if self.path == "/api/upload":
                return self._unified_upload(size)
            if self.path == "/api/upload/clear":
                pending_images.clear()
                return self._json(200, {"ok": True})
            if self.path == "/api/vision":
                return self._vision(size)
            if self.path == "/api/vision/multi":
                return self._vision_multi(size)
            if self.path == "/api/swarm/run":
                return self._swarm_run(size)
            if self.path == "/api/todos":
                body = json.loads(self.rfile.read(size) or b"{}")
                text = (body.get("text") or "").strip()
                if not text:
                    return self._json(400, {"message": "To-do text is empty."})
                tid = voice.store.add_todo(text)
                return self._json(200, {"ok": True, "id": tid})
            if self.path.startswith("/api/todos/") and self.path.endswith("/edit"):
                parts = self.path.split("/")
                tid = int(parts[3]) if len(parts) == 5 and parts[3].isdecimal() else None
                body = json.loads(self.rfile.read(size) or b"{}")
                if not tid or not voice.store.edit_todo(tid, body.get("text", "")):
                    return self._json(400, {"message": "Could not update to-do."})
                return self._json(200, {"ok": True})
            if self.path.startswith("/api/todos/") and self.path.endswith("/move"):
                parts = self.path.split("/")
                tid = int(parts[3]) if len(parts) == 5 and parts[3].isdecimal() else None
                body = json.loads(self.rfile.read(size) or b"{}")
                direction = str(body.get("direction", "up")).lower()
                if not tid or direction not in ("up", "down") or not voice.store.move_todo(tid, direction):
                    return self._json(400, {"message": "Could not reorder to-do."})
                return self._json(200, {"ok": True})
            if self.path.startswith("/api/todos/") and self.path.endswith("/delete"):
                parts = self.path.split("/")
                tid = int(parts[3]) if len(parts) == 5 and parts[3].isdecimal() else None
                if not tid or not voice.store.delete_todo(tid):
                    return self._json(404, {"message": "To-do not found."})
                return self._json(200, {"ok": True})
            if self.path.startswith("/api/reminders/") and self.path.endswith("/delete"):
                parts = self.path.split("/")
                rid = int(parts[3]) if len(parts) == 5 and parts[3].isdecimal() else None
                if not rid or not voice.store.delete_reminder(rid):
                    return self._json(404, {"message": "Reminder not found."})
                return self._json(200, {"ok": True})
            if self.path.startswith("/api/drafts/") and self.path.endswith("/delete"):
                parts = self.path.split("/")
                did = int(parts[3]) if len(parts) == 5 and parts[3].isdecimal() else None
                if not did or not voice.store.delete_draft(did):
                    return self._json(404, {"message": "Draft not found."})
                return self._json(200, {"ok": True})
            if self.path.startswith("/api/books/") and self.path.endswith("/delete"):
                parts = self.path.split("/")
                bid = int(parts[3]) if len(parts) == 5 and parts[3].isdecimal() else None
                if not bid or not book_lib.delete_book(bid):
                    return self._json(404, {"message": "Book not found."})
                return self._json(200, {"ok": True})
            if self.path.startswith("/api/uploads/") and self.path.endswith("/delete"):
                parts = self.path.split("/")
                uid = int(parts[3]) if len(parts) == 5 and parts[3].isdecimal() else None
                if not uid or not book_lib.delete_upload(uid):
                    return self._json(404, {"message": "File not found."})
                return self._json(200, {"ok": True})
            if self.path == "/api/reset":
                with one_turn:
                    pending_images.clear()
                    voice.reset()
                return self._json(200, {"ok": True})
            if self.path.startswith("/api/done/") and self._item():
                done = True
                if size > 0:
                    try:
                        body = json.loads(self.rfile.read(size) or b"{}")
                        if "done" in body:
                            done = bool(body["done"])
                    except Exception:
                        pass
                return self._json(200, {"ok": voice.store.set_done(self._item(), done=done)})
            if self.path.startswith("/api/remind/") and self._item():
                given = voice.remind(self._item())
                return self._json(200 if given else 404, given or {})
            if self.path not in ("/api/turn", "/api/listen", "/api/speak"):
                return self._json(404, {"message": "Not found"})
            if not 0 < size <= MAX_BODY:
                return self._json(413, {"message": "That recording is too long."})
            if self.path in ("/api/listen", "/api/speak"):
                return self._speech(size)
            raw_body = self.rfile.read(size)
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            custom = _decode_custom(self.headers)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            with one_turn:
                imgs = list(pending_images)
                pending_images.clear()
                img = imgs[0]["bytes"] if len(imgs) == 1 else None
                mime = imgs[0]["mime"] if len(imgs) == 1 else "image/png"
                try:
                    turn_kwargs: dict = {
                        "custom_instructions": custom,
                        "stream_steps": True,
                        "image_bytes": img,
                        "image_mime": mime,
                        "images": [(x["bytes"], x["mime"], x["name"]) for x in imgs] if imgs else None,
                        "vision": vision,
                    }
                    if ctype == "application/json":
                        payload = json.loads(raw_body or b"{}")
                        turn_kwargs["text"] = str(payload.get("text") or "")
                        turn_kwargs["speak_reply"] = bool(payload.get("speak", True))
                        if payload.get("language") and payload.get("language") != "auto":
                            turn_kwargs["language_hint"] = str(payload["language"])
                        gen = voice.turn(**turn_kwargs)
                    else:
                        gen = voice.turn(raw_body, **turn_kwargs)
                    for event in gen:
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

        def _bill(self, size: int) -> None:
            """Smart Scan: read a bill (Document AI) OR describe any image/diagram/document
            (automatic Gemma 4 Vision fallback). Never saves a reminder until confirmed."""
            if state.offline or (bill_extractor is None and vision is None):
                return self._json(503, {"message": "Scan requires online mode."})
            if not 0 < size <= 15_000_000:
                return self._json(413, {"message": "File must be under 15 MB."})
            data = self.rfile.read(size)
            filename = self.headers.get("X-Bill-Filename", "scan.png")
            language = self.headers.get("X-Bill-Language", "en-IN")
            mime = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            suffix = Path(filename).suffix.lower()
            is_pdf = suffix == ".pdf" or mime == "application/pdf"

            # Record upload in BookLibrary so the user can ask follow-up questions in OVAT.
            saved_img_bytes = data
            saved_mime = mime or "image/png"
            try:
                if is_pdf:
                    info = book_lib.ingest_bytes(data, filename)
                    try:
                        saved_img_bytes = book_lib.render_page_png(info["title"], 1)
                        saved_mime = "image/png"
                    except Exception:
                        saved_img_bytes = b""
                else:
                    saved = book_lib.save_image_upload(data, filename, mime)
                    saved_img_bytes = Path(saved["path"]).read_bytes()
                    saved_mime = saved["mime"]
            except Exception:
                pass

            # 1. Try Sarvam Document AI bill extraction first
            bill = None
            doc_err = None
            if bill_extractor is not None:
                try:
                    cand = bill_extractor.extract(
                        saved_img_bytes if (not is_pdf and saved_img_bytes) else data,
                        filename=filename if is_pdf else (Path(filename).stem + ".jpg"),
                        language=language,
                    )
                    if cand.get("amount_inr") is not None or cand.get("due_date"):
                        bill = cand
                except BudgetExceeded as exc:
                    return self._json(400, {"message": str(exc)})
                except DocAIError as exc:
                    doc_err = str(exc)

            if bill is not None:
                confirmation, suggested = format_bill_confirmation(bill, language=language)
                payload: dict = {
                    "kind": "bill",
                    "bill": bill,
                    "confirmation": confirmation,
                    "suggested_reminder": suggested,
                }
                if hasattr(voice, "speech") and voice.speech is not None:
                    try:
                        spoken = voice.speech.speak(confirmation, language)
                        payload["wav"] = base64.b64encode(spoken["audio"]).decode()
                    except (OfflineTTSRequired, SpeechError, BudgetExceeded):
                        pass
                return self._json(200, payload)

            # 2. Not a bill (e.g. diagram, photo, notes, prescription) -> describe with Vision!
            if vision is not None and saved_img_bytes:
                try:
                    desc = vision.explain(
                        saved_img_bytes,
                        question=(
                            "Describe what this image or document shows clearly and concisely. "
                            "If it is a bill, prescription, lab report, or diagram, read the key details."
                        ),
                        mime=saved_mime,
                        citation=filename,
                    )
                    payload = {
                        "kind": "description",
                        "description": desc,
                        "confirmation": desc,
                        "suggested_reminder": None,
                    }
                    if hasattr(voice, "speech") and voice.speech is not None:
                        try:
                            spoken = voice.speech.speak(desc, language)
                            payload["wav"] = base64.b64encode(spoken["audio"]).decode()
                        except (OfflineTTSRequired, SpeechError, BudgetExceeded):
                            pass
                    return self._json(200, payload)
                except (BudgetExceeded, RuntimeError, ValueError) as exc:
                    return self._json(400, {"message": str(exc)})

            return self._json(400, {"message": doc_err or "Could not scan or describe that file."})

        def _bill_confirm(self, size: int) -> None:
            """Save a bill reminder ONLY after explicit user confirmation."""
            try:
                body = json.loads(self.rfile.read(size) or b"{}")
                text = (body.get("text") or "").strip()
                when = (body.get("when") or "").strip()
                if not text or not when:
                    return self._json(400, {"message": "Reminder text and time are required."})
                due = datetime.strptime(when, WHEN).replace(tzinfo=IST)
                rid = voice.store.add_reminder(text, due)
                return self._json(200, {"ok": True, "reminder_id": rid, "text": text, "when": when})
            except ValueError:
                return self._json(400, {"message": "Time must be YYYY-MM-DD HH:MM."})

        def _translate(self, size: int) -> None:
            """Translate short text using Sarvam Translate API."""
            if state.offline or translator is None:
                return self._json(503, {"message": "Translate requires online mode."})
            try:
                body = json.loads(self.rfile.read(size) or b"{}")
                out = translator.translate(
                    body.get("text", ""),
                    body.get("target_language", ""),
                    body.get("source_language", "auto"),
                )
                return self._json(200, out)
            except (TranslateError, BudgetExceeded, ValueError) as exc:
                return self._json(400, {"message": str(exc)})

        def _unified_upload(self, size: int) -> None:
            """Single upload endpoint for huge PDF/text books (up to 250 MB) AND any image/photo/bill."""
            if not 0 < size <= 250_000_000:
                return self._json(413, {"message": "File must be under 250 MB."})
            data = self.rfile.read(size)
            filename = unquote(self.headers.get("X-Upload-Filename", "upload"))
            mime = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            suffix = Path(filename).suffix.lower()
            is_pdf_bytes = data[:5] == b"%PDF-" or data[:16].lstrip().startswith(b"%PDF-")
            if (is_pdf_bytes
                    or suffix in (".pdf", ".txt", ".md", ".markdown", ".rst", ".csv", ".json")
                    or mime in ("application/pdf", "application/x-pdf", "text/plain", "text/markdown", "text/csv")):
                try:
                    info = book_lib.ingest_bytes(data, filename)
                    event_bus.publish(
                        "agent_done", from_agent="scholar", to_agent="user",
                        text=f"Indexed {info['title']} with {info['pages_total']} pages. Ask any question by voice.",
                        speak=True,
                    )
                    return self._json(200, {"kind": "book", "filename": filename, **info})
                except Exception as exc:
                    return self._json(400, {"message": str(exc)})
            if (mime.startswith("image/")
                    or suffix in (".png", ".jpg", ".jpeg", ".webp", ".gif", ".heic", ".heif", ".bmp", ".tif", ".tiff")):
                if size > 25_000_000:
                    return self._json(413, {"message": "Image must be under 25 MB."})
                try:
                    saved = book_lib.save_image_upload(data, filename, mime)
                    saved_path = Path(saved["path"])
                    pending_images.append({
                        "bytes": saved_path.read_bytes(),
                        "mime": saved["mime"],
                        "name": filename,
                        "path": saved["path"],
                    })
                    if len(pending_images) > 6:
                        del pending_images[:-6]
                    return self._json(200, {
                        "kind": "image",
                        "filename": filename,
                        "path": saved["path"],
                        "mime": saved["mime"],
                        "size": size,
                        "queued": len(pending_images),
                    })
                except Exception as exc:
                    return self._json(400, {"message": str(exc)})
            # Fallback: try opening as an image via Pillow even if extension/mime is missing
            try:
                from PIL import Image
                import io as _io
                Image.open(_io.BytesIO(data)).verify()
                saved = book_lib.save_image_upload(data, filename, "image/jpeg")
                saved_path = Path(saved["path"])
                pending_images.append({
                    "bytes": saved_path.read_bytes(),
                    "mime": saved["mime"],
                    "name": filename,
                    "path": saved["path"],
                })
                if len(pending_images) > 6:
                    del pending_images[:-6]
                return self._json(200, {
                    "kind": "image", "filename": filename, "path": saved["path"],
                    "mime": saved["mime"], "size": size, "queued": len(pending_images),
                })
            except Exception:
                return self._json(400, {"message": f"Unsupported file type: {filename}. Upload an image, bill, PDF, or text file."})

        def _upload_book(self, size: int) -> None:
            """Upload and index a PDF or text book page by page for offline RAG (up to 250 MB)."""
            if not 0 < size <= 250_000_000:
                return self._json(413, {"message": "Book file must be under 250 MB."})
            data = self.rfile.read(size)
            filename = unquote(self.headers.get("X-Book-Filename", "book.pdf"))
            try:
                info = book_lib.ingest_bytes(data, filename)
                event_bus.publish(
                    "agent_done",
                    from_agent="scholar",
                    to_agent="user",
                    text=f"Indexed {info['title']} with {info['pages_total']} pages. Ask me any question and I will cite the page number.",
                    speak=True,
                )
                return self._json(200, info)
            except Exception as exc:
                return self._json(400, {"message": str(exc)})

        def _vision(self, size: int) -> None:
            """Explain a book diagram, figure, or rendered PDF page via Gemma 4 Vision."""
            if state.offline or vision is None:
                return self._json(503, {"message": "Vision requires online mode."})
            if not 0 < size <= 10_000_000:
                return self._json(413, {"message": "Image must be under 10 MB."})
            data = self.rfile.read(size)
            question = unquote(self.headers.get("X-Vision-Question", "Explain this textbook diagram clearly."))
            citation = unquote(self.headers.get("X-Vision-Citation", ""))
            mime = (self.headers.get("Content-Type") or "image/png").split(";")[0].strip()
            try:
                answer = vision.explain(data, question=question, mime=mime, citation=citation)
                payload: dict = {"answer": answer, "citation": citation}
                if hasattr(voice, "speech") and voice.speech is not None:
                    try:
                        spoken = voice.speech.speak(answer)
                        payload["wav"] = base64.b64encode(spoken["audio"]).decode()
                    except (OfflineTTSRequired, SpeechError, BudgetExceeded):
                        pass
                return self._json(200, payload)
            except (BudgetExceeded, RuntimeError, ValueError) as exc:
                return self._json(400, {"message": str(exc)})

        def _vision_multi(self, size: int) -> None:
            """Explain or compare multiple uploaded images in one Gemma 4 Vision call."""
            if state.offline or vision is None:
                return self._json(503, {"message": "Vision requires online mode."})
            if not 0 < size <= 40_000_000:
                return self._json(413, {"message": "Payload too large."})
            try:
                body = json.loads(self.rfile.read(size) or b"{}")
                question = (body.get("question") or "Compare and explain these images clearly.").strip()
                items = body.get("images") or []
                parsed = [
                    (base64.b64decode(im["b64"]), im.get("mime", "image/jpeg"), im.get("name", ""))
                    for im in items[:6] if im.get("b64")
                ]
                answer = vision.explain_many(parsed, question=question)
                return self._json(200, {"answer": answer, "count": len(parsed)})
            except (BudgetExceeded, RuntimeError, ValueError, KeyError) as exc:
                return self._json(400, {"message": str(exc)})

        def _swarm_run(self, size: int) -> None:
            """Dispatch 1+ specialist voice subagents in parallel."""
            if swarm is None:
                return self._json(503, {"message": "Subagent swarm is not enabled on this server."})
            try:
                body = json.loads(self.rfile.read(size) or b"{}")
                tasks = body.get("tasks") or []
                if not tasks and body.get("agent") and body.get("task"):
                    tasks = [{"agent": body["agent"], "task": body["task"]}]
                if not tasks:
                    return self._json(400, {"message": "Provide tasks=[{agent, task}, ...]."})
                jobs = swarm.dispatch_parallel(tasks)
                return self._json(200, {"ok": True, "jobs": jobs})
            except (ValueError, KeyError) as exc:
                return self._json(400, {"message": str(exc)})

        def _line(self, event: dict) -> None:
            self.wfile.write(json.dumps(event, ensure_ascii=False).encode()
                             + b"\n")
            self.wfile.flush()

    return Handler


def _build_swarm(voice, books: BookLibrary, bus: VoiceEventBus) -> SubagentSwarm:
    """Build specialist subagent runners (`scholar`, `chrome`, `planner`)."""
    def run_scholar(task: str) -> str:
        hits = books.search(task, top_k=3)
        if not hits:
            return f"Scholar checked your loaded books for '{task}', but no matching page was found."
        best = hits[0]
        cite = f"{best['book']}, Page {best['page']}"
        extra = ", ".join(f"Page {h['page']}" for h in hits[1:])
        more = f" (also see {extra})" if extra else ""
        return f"From {cite}{more}: {best['snippet'][:280]}"

    def run_chrome(task: str) -> str:
        # Uses ChromeController directly if Playwright/Chrome is available on this host.
        try:
            from sarvam_voice.chrome_mcp import _controller
            import re as _re
            urls = _re.findall(r"https?://\S+", task)
            if urls:
                info = _controller.open_tab(urls[0])
                return (f"Opened {info['title'] or urls[0]} in Chrome tab {info['tab_id']} "
                        f"with {info['elements_count']} interactive elements ready.")
            tabs = _controller.list_tabs()
            if not tabs:
                return "Chrome is ready with no tabs open yet. Give me a URL to open."
            summary = "; ".join(f"{t['tab_id']}: {t['title']}" for t in tabs[:4])
            return f"Chrome tabs active: {summary}."
        except Exception as exc:
            return f"Chrome subagent could not run on this host ({type(exc).__name__}: {exc})."

    def run_planner(task: str) -> str:
        # Runs through the task store cleanly (safe, never blocks main conversation lock)
        tid = voice.store.add_todo(task)
        return f"Saved task #{tid}: {task}."

    return SubagentSwarm(bus, runners={
        "scholar": run_scholar,
        "chrome": run_chrome,
        "planner": run_planner,
    })


def main() -> None:
    load_dotenv(ROOT / ".env")
    forced_offline = is_offline_forced(sys.argv[1:])
    key = os.environ.get("SARVAM_API_KEY", "").strip()
    if not key and not forced_offline:
        sys.exit("No SARVAM_API_KEY. Run: python scripts/set_key.py "
                 "(or start with --offline / SARVAM_OFFLINE=1)")
    from sarvam_voice.agent import VoiceAgent
    from sarvam_voice.gateway import Gateway
    ledger = Ledger()
    mode = ModeState(forced=forced_offline)
    online_speech = SarvamSpeech(key, ledger) if key else None
    speech = OfflineAwareSpeech(online_speech, mode)
    gate = Gateway(key, ledger, script=speech.script
                   if (online_speech and early_voice()) else None,
                   mode=mode)

    def get_local_llm():
        with gate._lock:
            if gate._local is None:
                gate._local = gate._load_local()
            return gate._local

    bill_extractor = BillExtractor(key, ledger) if key else None
    translator = Translator(key, ledger) if key else None
    books = BookLibrary()
    vision = VisionExplainer(key, ledger) if key else None
    prism = PrismClient(key, ledger) if key else None
    wf_env = os.environ.get("VOICE_WORKFLOW", "").strip()
    workflow_path = (ROOT / "workflow-pro.yml" if "--pro" in sys.argv
                     else Path(wf_env) if wf_env else ROOT / "workflow.yml")
    voice = VoiceAgent(speech, ledger, workflow=workflow_path,
                       mode=mode, get_local_llm=get_local_llm)
    bus = VoiceEventBus(speech)
    swarm = _build_swarm(voice, books, bus)
    watcher = ReminderWatcher(voice.store, bus, interval_s=5.0)
    watcher.start()
    server = ThreadingHTTPServer(("127.0.0.1", PORT),
                                 make_handler(voice, gate, mode=mode,
                                              bill_extractor=bill_extractor,
                                              translator=translator,
                                              books=books, vision=vision,
                                              bus=bus, swarm=swarm,
                                              prism=prism))
    if "--until-eof" in sys.argv:       # stop when the SSH session goes away
        threading.Thread(target=lambda: (sys.stdin.read(), server.shutdown()),
                         daemon=True).start()
    tag = "OFFLINE (Whisper + Sarvam-30B)" if mode.offline else "online"
    print(f"Voice agent ready [{tag}]: http://localhost:{PORT}  "
          f"(Rs {ledger.spent():.2f} of {ledger.cap:.0f} used)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        watcher.stop()
        swarm.close()
        voice.close()


if __name__ == "__main__":
    main()
