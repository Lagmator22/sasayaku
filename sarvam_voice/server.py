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

from sarvam_voice.audit import EnterpriseAuditLog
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
                 prism: PrismClient | None = None,
                 audit: EnterpriseAuditLog | None = None):
    one_turn = threading.Lock()     # one conversation, one turn at a time
    state = mode or getattr(gateway, "mode", None) or ModeState()
    book_lib = books or BookLibrary()
    event_bus = bus or VoiceEventBus(getattr(voice, "speech", None))
    audit_log = audit or EnterpriseAuditLog()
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
            elif self.path == "/static/neural-orb.js":
                self._reply(200, (PAGE.parent / "neural-orb.js").read_bytes(), "application/javascript; charset=utf-8")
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
                    "pitch": getattr(sp, "pitch", 0.0),
                    "loudness": getattr(sp, "loudness", 1.0),
                    "voice_preset": getattr(sp, "voice_preset", "companion"),
                    "language": getattr(sp, "language_override", "auto"),
                    "expressive_available": bool(early_voice()),
                })
            elif self.path == "/api/desktop/status" and self._allowed():
                snap = desktop_mcp.get_system_snapshot()
                snap["open_apps"] = desktop_mcp.list_running_apps()[:12]
                snap["prism_available"] = prism is not None
                snap["mouse_speed"] = desktop_mcp.get_mouse_speed()
                snap["annotations"] = desktop_mcp.get_annotations()
                self._json(200, snap)
            elif self.path == "/api/audit" and self._allowed():
                self._json(200, {
                    "entries": audit_log.entries(limit=80),
                    "chain": audit_log.verify_chain(),
                    "policy": dict(audit_log.policy),
                })
            elif self.path == "/api/audit/export" and self._allowed():
                csv_data = audit_log.export_csv().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="sasayaku_enterprise_audit.csv"')
                self.send_header("Content-Length", str(len(csv_data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(csv_data)
            elif self.path == "/api/policy" and self._allowed():
                self._json(200, {"policy": dict(audit_log.policy)})
            elif self.path == "/api/desktop/annotations" and self._allowed():
                self._json(200, {
                    "annotations": desktop_mcp.get_annotations(),
                    "mouse_speed": desktop_mcp.get_mouse_speed(),
                    "stopped": desktop_mcp.is_stopped(),
                })
            elif self.path.split("?", 1)[0] == "/api/desktop/screen" and self._allowed():
                try:
                    with_grid = "grid=1" in self.path
                    jpg = desktop_mcp.capture_screen_jpeg(max_side=1120, quality=74, with_grid=with_grid)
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
                            sp.pace = max(0.5, min(2.0, float(body["pace"])))
                        except (TypeError, ValueError):
                            pass
                    if "pitch" in body:
                        try:
                            sp.pitch = max(-0.5, min(0.5, float(body["pitch"])))
                        except (TypeError, ValueError):
                            pass
                    if "loudness" in body:
                        try:
                            sp.loudness = max(0.1, min(2.5, float(body["loudness"])))
                        except (TypeError, ValueError):
                            pass
                    if "voice_preset" in body:
                        vp = str(body["voice_preset"]).strip().lower()
                        if vp in ("default", "companion", "soft", "teacher", "podcast"):
                            sp.voice_preset = vp
                    if "language" in body:
                        sp.language_override = str(body["language"]).strip() or "auto"
                return self._json(200, {
                    "emotion_level": getattr(sp, "emotion_level", "expressive"),
                    "pace": getattr(sp, "pace", 1.0),
                    "pitch": getattr(sp, "pitch", 0.0),
                    "loudness": getattr(sp, "loudness", 1.0),
                    "voice_preset": getattr(sp, "voice_preset", "companion"),
                    "language": getattr(sp, "language_override", "auto"),
                    "expressive_available": bool(early_voice()),
                })
            if self.path == "/api/policy":
                body = json.loads(self.rfile.read(size) or b"{}")
                pol = audit_log.update_policy(body)
                audit_log.record(
                    event_type="policy_update",
                    action=f"Role={pol['role']}, Prism threshold={pol['prism_threshold']}, Maker-Checker={pol['maker_checker_enabled']}",
                    decision="UPDATED", domain="governance",
                    mode="local" if state.offline else "cloud",
                )
                return self._json(200, {"ok": True, "policy": pol})
            if self.path == "/api/prism/check":
                body = json.loads(self.rfile.read(size) or b"{}")
                action_text = (body.get("text") or "").strip()[:1000]
                if not action_text:
                    return self._json(400, {"message": "Provide text to assess."})
                threshold = float(audit_log.policy.get("prism_threshold", 0.55))
                if state.offline or prism is None:
                    risky = desktop_mcp._is_risky(action_text)
                    res = {
                        "model": "local-heuristic",
                        "needs_approval": risky,
                        "risk_probability": 0.9 if risky else 0.05,
                        "domain": "desktop",
                        "domain_confidence": 1.0,
                        "urgency_level": "1",
                    }
                    audit_log.record(
                        event_type="prism_check", action=action_text,
                        decision="FLAGGED" if risky else "AUTO_APPROVED",
                        domain="desktop", risk_probability=res["risk_probability"],
                        mode="local",
                    )
                    return self._json(200, res)
                try:
                    res = prism.assess_action(action_text)
                    res["needs_approval"] = bool(res.get("needs_approval") or float(res.get("risk_probability", 0)) >= threshold)
                    audit_log.record(
                        event_type="prism_check", action=action_text,
                        decision="FLAGGED" if res["needs_approval"] else "AUTO_APPROVED",
                        domain=str(res.get("domain") or "desktop"),
                        risk_probability=res.get("risk_probability"),
                        mode="cloud",
                    )
                    return self._json(200, res)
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
                if not confirmed and not state.offline and prism is not None and kind in ("click", "visual_click", "mouse", "type"):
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
                elif kind == "visual_click":
                    out = desktop_mcp.desktop_visual_click(action, confirmed=confirmed)
                elif kind == "mouse":
                    coords = body.get("coords") or {}
                    out = desktop_mcp.desktop_mouse(
                        action,
                        x=float(coords.get("x", 500)),
                        y=float(coords.get("y", 500)),
                        scroll_delta=int(coords.get("delta", 0)),
                        target_label=value,
                        confirmed=confirmed,
                    )
                elif kind == "click":
                    out = desktop_mcp.desktop_click_element(action, value, confirmed=confirmed)
                elif kind == "note":
                    out = desktop_mcp.desktop_files_notes("create_note", title=action, body=value)
                elif kind == "find_files":
                    out = desktop_mcp.desktop_files_notes("find_files", query=value or action)
                else:
                    out = desktop_mcp.run_system_action(action, value)
                audit_log.record(
                    event_type="desktop_action",
                    action=f"{kind}: {action} {value}".strip(),
                    decision="MAKER_CHECKER_APPROVED" if confirmed else "EXECUTED",
                    domain="desktop",
                    risk_probability=(prism_res or {}).get("risk_probability"),
                    detail=str(out)[:240],
                    mode="local" if state.offline else "cloud",
                )
                return self._json(200, {"ok": True, "result": out, "prism": prism_res})
            if self.path == "/api/desktop/stop":
                desktop_mcp.request_stop()
                return self._json(200, {"ok": True, "stopped": True})
            if self.path == "/api/desktop/speed":
                body = json.loads(self.rfile.read(size) or b"{}")
                spd = desktop_mcp.set_mouse_speed(str(body.get("speed") or "normal"))
                return self._json(200, {"ok": True, "mouse_speed": spd})
            if self.path == "/api/desktop/annotations":
                body = json.loads(self.rfile.read(size) or b"{}")
                item = desktop_mcp.add_annotation(
                    x=float(body.get("x", 500)),
                    y=float(body.get("y", 500)),
                    label=str(body.get("label") or ""),
                    shape=str(body.get("shape") or "circle"),
                    color=str(body.get("color") or "#f59e0b"),
                    bg_color=str(body.get("bg_color") or "#0b1220"),
                    text_color=str(body.get("text_color") or "#f8fafc"),
                    radius=int(body.get("radius", 38)),
                )
                return self._json(200, {"ok": True, "annotation": item, "annotations": desktop_mcp.get_annotations()})
            if self.path == "/api/desktop/annotations/clear":
                desktop_mcp.clear_annotations()
                return self._json(200, {"ok": True, "annotations": []})
            if self.path == "/api/desktop/skydive":
                return self._skydive_loop(size)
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

        def _skydive_loop(self, size: int) -> None:
            """Skydive real-time voice-first computer-use engine (NDJSON stream).
            Accepts BOTH `audio/wav` (transcribes via Saaras STT in ~250ms) AND JSON `{goal}`.
            Uses local fast-path OS commands (<150ms) + Set-of-Mark Apple Vision / UIAutomation
            grounding (100% exact click centers) + multi-action batching + live voice narration!"""
            import re as _re
            import time as _time

            ctype = (self.headers.get("Content-Type") or "").lower()
            raw_body = self.rfile.read(size) if size else b""
            heard_lang = None
            speak_reply = False
            goal = ""
            mode_kind = "auto"
            max_steps = 6
            speed = desktop_mcp.get_mouse_speed()
            confirmed = False
            overlay_color = "#e84b2c"
            overlay_bg = "#0b1220"
            overlay_text = "#f8fafc"

            if "audio/" in ctype:
                speak_reply = True
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    heard = speech.transcribe(raw_body)
                    goal = (heard.get("text") or "").strip()[:800]
                    heard_lang = heard.get("language")
                except Exception as exc:
                    self._line({"type": "error", "message": f"Could not transcribe voice: {exc}"})
                    return
                if not goal:
                    self._line({"type": "silence"})
                    return
                self._line({"type": "heard", "text": goal, "language": heard_lang})
                stream_started = True
            else:
                try:
                    body = json.loads(raw_body or b"{}")
                except Exception:
                    return self._json(400, {"message": "Invalid JSON body."})
                goal = (body.get("goal") or "").strip()[:800]
                if not goal:
                    return self._json(400, {"message": "Provide a goal for Skydive."})
                mode_kind = str(body.get("mode") or "auto").strip().lower()
                max_steps = max(1, min(8, int(body.get("max_steps", 6))))
                speed = desktop_mcp.set_mouse_speed(str(body.get("speed") or desktop_mcp.get_mouse_speed()))
                confirmed = bool(body.get("confirmed", False))
                speak_reply = bool(body.get("speak", False))
                overlay_color = str(body.get("overlay_color") or "#e84b2c")[:32]
                overlay_bg = str(body.get("overlay_bg") or "#0b1220")[:32]
                overlay_text = str(body.get("overlay_text") or "#f8fafc")[:32]
                stream_started = False

            def _ensure_stream():
                nonlocal stream_started
                if not stream_started:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    stream_started = True

            def _speak_summary(text: str) -> None:
                if not speak_reply or not text or desktop_mcp.is_stopped():
                    return
                try:
                    if state.offline:
                        self._line({"type": "audio_local", "text": text, "language": heard_lang or "en-IN"})
                        return
                    pcm = bytearray()
                    for chunk in speech.stream(text, heard=heard_lang):
                        if desktop_mcp.is_stopped():
                            return
                        pcm.extend(chunk)
                    if pcm:
                        wav_b = _pcm_to_wav(bytes(pcm))
                        self._line({"type": "audio", "wav": base64.b64encode(wav_b).decode("ascii")})
                except Exception:
                    pass

            # Auto-detect draw/point/guide intent straight from natural voice!
            low_goal = goal.lower()
            teach_only = mode_kind == "teach" or bool(_re.search(
                r"\b(show me where|point to|point at|circle|highlight|draw on|annotate|where is the|guide me)\b",
                low_goal,
            ))

            desktop_mcp.clear_stop()
            _ensure_stream()

            def _try_fast_path(g_low: str, g_orig: str) -> str | None:
                """Execute unambiguous single-step OS commands in <200ms without Vision latency."""
                if _re.fullmatch(r"(increase|raise|turn up|up)\s+(the\s+)?volume|volume up|louder", g_low):
                    return desktop_mcp.run_system_action("volume_up")
                if _re.fullmatch(r"(decrease|lower|turn down|down)\s+(the\s+)?volume|volume down|quieter", g_low):
                    return desktop_mcp.run_system_action("volume_down")
                if _re.fullmatch(r"mute(\s+audio|\s+sound)?", g_low):
                    return desktop_mcp.run_system_action("mute")
                if _re.fullmatch(r"unmute(\s+audio|\s+sound)?", g_low):
                    return desktop_mcp.run_system_action("unmute")
                if _re.fullmatch(r"(enable|turn on|switch to)\s+dark mode|dark mode", g_low):
                    return desktop_mcp.run_system_action("dark_mode_on")
                if _re.fullmatch(r"(enable|turn on|switch to)\s+light mode|light mode", g_low):
                    return desktop_mcp.run_system_action("dark_mode_off")
                if _re.fullmatch(r"(play|pause|play pause|resume|stop)\s*(music|media|video|song)?", g_low):
                    return desktop_mcp.run_system_action("play_pause")
                if _re.fullmatch(r"(next|skip)\s*(song|track|music)", g_low):
                    return desktop_mcp.run_system_action("next_track")
                if _re.fullmatch(r"scroll\s+down(\s+a\s+bit|\s+more)?", g_low):
                    return desktop_mcp.native_mouse("scroll", 500, 500, scroll_delta=-8, speed=speed)
                if _re.fullmatch(r"scroll\s+up(\s+a\s+bit|\s+more)?", g_low):
                    return desktop_mcp.native_mouse("scroll", 500, 500, scroll_delta=8, speed=speed)
                m_open = _re.fullmatch(r"(?:open|launch|switch to|focus)\s+([a-z0-9 ._-]{2,28})", g_low)
                if m_open and not any(w in g_low for w in (" and ", " then ", " search ", " type ", " click ")):
                    return desktop_mcp.desktop_open_app(m_open.group(1).strip())
                m_type = _re.fullmatch(r"(?:type|write)\s+(.+)", g_orig, flags=_re.I)
                if m_type and not any(w in g_low for w in (" in notes", " in chrome", " and click", " then ")):
                    return desktop_mcp.desktop_type_and_shortcut(text=m_type.group(1).strip(), press_enter=False, confirmed=True)
                return None

            history: list[str] = []
            try:
                self._line({"type": "start", "goal": goal, "mode": "teach" if teach_only else "act", "speed": speed, "max_steps": max_steps})

                # 1. Instant local fast-path (<200ms) for direct single OS actions!
                if not teach_only:
                    fast_res = _try_fast_path(low_goal, goal)
                    if fast_res:
                        self._line({"type": "executed", "step": 1, "action": "fast_path", "result": fast_res})
                        self._line({"type": "done", "step": 1, "summary": fast_res})
                        _speak_summary(fast_res)
                        return

                # 2. Fast local Set-of-Mark direct click ("click Settings", "tap New Tab")
                m_click = _re.fullmatch(r"(?:click|tap|press|hit|select)\s+(?:on\s+)?(?:the\s+)?(.{2,42})", low_goal)
                if m_click and not teach_only and not any(w in low_goal for w in (" and ", " then ", " type ")):
                    target_q = m_click.group(1).strip()
                    if not (desktop_mcp._is_risky(target_q) and not confirmed):
                        raw_jpg = desktop_mcp.capture_screen_jpeg(max_side=1280, quality=76, with_grid=False)
                        els = desktop_mcp.extract_screen_elements(raw_jpg)
                        hit = desktop_mcp.find_element_by_name(els, target_q)
                        if hit:
                            ann = desktop_mcp.add_annotation(hit["x"], hit["y"], label=hit["text"], shape="circle", color=overlay_color)
                            self._line({"type": "plan", "step": 1, "action": "click", "annotation": ann, "thought": f"Direct match [{hit['id']}] {hit['text']}"})
                            res = desktop_mcp.native_mouse("click", hit["x"], hit["y"], speed=speed)
                            self._line({"type": "executed", "step": 1, "action": "click", "result": res, "annotation": ann})
                            summary = f"Clicked {hit['text']}."
                            self._line({"type": "done", "step": 1, "summary": summary})
                            _speak_summary(summary)
                            return

                if state.offline or vision is None:
                    msg = "Visual Skydive needs online Vision mode (direct OS commands like open app or volume still work offline)."
                    self._line({"type": "error", "message": msg})
                    _speak_summary(msg)
                    return

                # 3. Full Set-of-Mark Vision Multi-Action Loop
                for step in range(1, max_steps + 1):
                    if desktop_mcp.is_stopped():
                        self._line({"type": "stopped", "step": step, "message": "Skydive stopped immediately."})
                        return
                    snap = desktop_mcp.get_system_snapshot(fast=True)
                    self._line({
                        "type": "step", "step": step, "phase": "observing",
                        "front_app": snap.get("front_app", ""),
                        "front_window": snap.get("front_window", ""),
                    })
                    try:
                        raw_jpg = desktop_mcp.capture_screen_jpeg(max_side=1200, quality=74, with_grid=False)
                    except Exception as exc:
                        self._line({"type": "error", "step": step, "message": str(exc)})
                        return

                    if desktop_mcp.is_stopped():
                        self._line({"type": "stopped", "step": step, "message": "Skydive stopped immediately."})
                        return

                    elements = desktop_mcp.extract_screen_elements(raw_jpg)
                    by_id = {e["id"]: e for e in elements}
                    som_jpg = desktop_mcp.annotate_som_jpeg(raw_jpg, elements, quality=74) if elements else desktop_mcp.capture_screen_jpeg(max_side=1200, quality=74, with_grid=True)
                    el_table = "\n".join(f"[{e['id']}] {e['role']}: {e['text']} ({e['x']},{e['y']})" for e in elements[:50]) or "(no text/AX elements detected; use 0-1000 yellow grid)"
                    hist_str = "\n".join(f"- {h}" for h in history[-6:]) or "(none yet)"

                    if teach_only:
                        instruction = (
                            f"You are Sasayaku Skydive guiding the user visually on screen. User request: {goal}\n"
                            f"OS: {snap.get('os')} | App: {snap.get('front_app')} | Window: {snap.get('front_window')}\n"
                            f"Detected Set-of-Mark elements (red numbered badges on image):\n{el_table}\n"
                            f"Pick the exact target using its badge id (preferred) OR yellow 0-1000 coordinates, and reply ONLY with ONE JSON object. "
                            f"Never mention red badges, grids, or step numbers in summary — speak naturally:\n"
                            f"{{\"action\":\"annotate\",\"id\":12,\"shape\":\"circle\",\"label\":\"Click here\",\"summary\":\"short spoken explanation\"}}\n"
                            f"or {{\"action\":\"annotate\",\"x\":500,\"y\":300,\"shape\":\"circle\",\"label\":\"Click here\",\"summary\":\"short spoken explanation\"}}"
                        )
                    else:
                        instruction = (
                            f"You are Sasayaku Skydive, a fast real-time computer-use agent. User goal: {goal}\n"
                            f"OS: {snap.get('os')} | Active app: {snap.get('front_app')} | Window: {snap.get('front_window')}\n"
                            f"Previous steps:\n{hist_str}\n"
                            f"Detected UI elements marked with red badges [1..{len(elements)}] on the screenshot:\n{el_table}\n\n"
                            f"RULES FOR 100% CLICK ACCURACY & SPEED:\n"
                            f"1. ALWAYS prefer `click_id` / `double_click_id` with a red badge `id` when clicking a labeled element — it clicks the exact mathematical center!\n"
                            f"2. Only use raw `x`,`y` (yellow 0-1000 grid) for unlabeled icons or blank canvas.\n"
                            f"3. You may return a short `actions` array (up to 3 sequential atomic actions, e.g. click_id search box + type + Enter) in ONE turn to move super fast!\n"
                            f"4. Reply ONLY with ONE JSON object (no markdown, no extra prose):\n"
                            f"   Single: {{\"action\":\"click_id\",\"id\":12,\"label\":\"Search\",\"thought\":\"...\"}}\n"
                            f"   Batch:  {{\"actions\":[{{\"action\":\"click_id\",\"id\":12,\"label\":\"Search\"}},{{\"action\":\"type\",\"text\":\"Sarvam AI\",\"press_enter\":true}}],\"thought\":\"...\"}}\n"
                            f"   Supported actions: open_app(app), click_id(id), double_click_id(id), right_click_id(id), click(x,y,label), double_click(x,y,label), type(text,press_enter), shortcut(shortcut), scroll(x,y,delta), system(sys_action,value), annotate(id or x,y,shape,label), done(summary)."
                        )

                    ans = vision.explain(som_jpg, question=instruction, mime="image/jpeg", citation=f"Skydive Step {step}")
                    # Parse outer JSON object (supports nested actions array!)
                    start_brace = ans.find("{")
                    end_brace = ans.rfind("}")
                    if start_brace < 0 or end_brace <= start_brace:
                        summary = ans[:280].strip()
                        self._line({"type": "done", "step": step, "summary": summary})
                        _speak_summary(summary)
                        return
                    try:
                        plan = json.loads(ans[start_brace:end_brace + 1])
                    except Exception:
                        summary = ans[:280].strip()
                        self._line({"type": "done", "step": step, "summary": summary})
                        _speak_summary(summary)
                        return

                    raw_actions = plan.get("actions") if isinstance(plan.get("actions"), list) else [plan]
                    top_thought = str(plan.get("thought") or "").strip()

                    for sub in raw_actions[:4]:
                        if not isinstance(sub, dict):
                            continue
                        act = str(sub.get("action") or "done").strip().lower()
                        thought = str(sub.get("thought") or top_thought).strip()

                        # Resolve Set-of-Mark badge ID -> exact mathematical (x, y) center!
                        el_hit = None
                        if "id" in sub and sub["id"] is not None:
                            try:
                                el_hit = by_id.get(int(sub["id"]))
                            except Exception:
                                el_hit = None
                        if el_hit:
                            sub["x"] = el_hit["x"]
                            sub["y"] = el_hit["y"]
                            if not sub.get("label"):
                                sub["label"] = el_hit["text"]
                        if act == "click_id":
                            act = "click"
                        elif act == "double_click_id":
                            act = "double_click"
                        elif act == "right_click_id":
                            act = "right_click"

                        label = str(sub.get("label") or sub.get("app") or sub.get("text") or sub.get("shortcut") or act).strip()

                        if act == "done":
                            summary = str(sub.get("summary") or plan.get("summary") or thought or "Done.")
                            self._line({"type": "done", "step": step, "summary": summary})
                            _speak_summary(summary)
                            return

                        ann = None
                        if "x" in sub and "y" in sub:
                            ann = desktop_mcp.add_annotation(
                                x=float(sub["x"]), y=float(sub["y"]),
                                label=label[:60],
                                shape=str(sub.get("shape") or ("circle" if act in ("click", "double_click", "annotate") else "callout")),
                                color=overlay_color, bg_color=overlay_bg, text_color=overlay_text,
                            )
                        self._line({"type": "plan", "step": step, "action": act, "plan": sub, "thought": thought, "annotation": ann})

                        if desktop_mcp.is_stopped():
                            self._line({"type": "stopped", "step": step, "message": "Skydive stopped immediately."})
                            return

                        # Zero-latency safety gate: only invoke remote Prism HTTP for risky/external/destructive actions!
                        desc_for_prism = f"desktop {act}: {label} {sub.get('text', '')} {sub.get('shortcut', '')}"
                        is_sensitive = desktop_mcp._is_risky(desc_for_prism) or str(sub.get("shortcut", "")).lower() in ("cmd+q", "alt+f4", "cmd+backspace")
                        if act != "annotate" and not confirmed and is_sensitive and audit_log.policy.get("maker_checker_enabled", True):
                            threshold = float(audit_log.policy.get("prism_threshold", 0.55))
                            prism_res = None
                            if prism is not None:
                                try:
                                    prism_res = prism.assess_action(f"{desc_for_prism} (goal: {goal})")
                                except Exception:
                                    prism_res = None
                            if prism_res is None:
                                prism_res = {"model": "local-guard", "needs_approval": True, "risk_probability": 0.88, "domain": "desktop"}
                            needs_app = bool(prism_res.get("needs_approval") or float(prism_res.get("risk_probability", 0)) >= threshold)
                            prism_res["needs_approval"] = needs_app
                            self._line({"type": "prism", "step": step, "prism": prism_res})
                            if needs_app:
                                audit_log.record(
                                    event_type="skydive_gate", action=f"{act}: {label}",
                                    decision="PAUSED_FOR_APPROVAL", domain=str(prism_res.get("domain") or "desktop"),
                                    risk_probability=prism_res.get("risk_probability"), detail=goal,
                                    mode="local" if state.offline else "cloud",
                                )
                                warn_msg = f"Paused before {label}. Please approve to continue."
                                self._line({
                                    "type": "approval_required", "step": step,
                                    "action": act, "plan": sub, "prism": prism_res,
                                    "message": warn_msg,
                                })
                                _speak_summary(warn_msg)
                                return

                        if act == "annotate":
                            res = str(sub.get("summary") or plan.get("summary") or thought or f"Highlighted {label} on screen.")
                            history.append(f"Step {step}: annotated {label}")
                            self._line({"type": "executed", "step": step, "action": act, "result": res, "annotation": ann})
                            if teach_only:
                                self._line({"type": "done", "step": step, "summary": res})
                                _speak_summary(res)
                                return
                        elif act == "open_app":
                            res = desktop_mcp.desktop_open_app(str(sub.get("app") or label))
                        elif act in ("click", "double_click", "right_click", "move"):
                            if "x" not in sub or "y" not in sub:
                                res = f"Skipped {act}: missing coordinates."
                            else:
                                res = desktop_mcp.native_mouse(act, float(sub["x"]), float(sub["y"]), speed=speed)
                        elif act == "scroll":
                            res = desktop_mcp.native_mouse("scroll", float(sub.get("x", 500)), float(sub.get("y", 500)),
                                                           scroll_delta=int(sub.get("delta", -6)), speed=speed)
                        elif act == "type":
                            res = desktop_mcp.desktop_type_and_shortcut(
                                text=str(sub.get("text") or ""),
                                press_enter=bool(sub.get("press_enter", False)),
                                confirmed=True,
                            )
                        elif act == "shortcut":
                            res = desktop_mcp.desktop_type_and_shortcut(shortcut=str(sub.get("shortcut") or ""), confirmed=True)
                        elif act == "system":
                            res = desktop_mcp.run_system_action(str(sub.get("sys_action") or label), str(sub.get("value") or ""))
                        else:
                            res = f"Skipped unknown action '{act}'."

                        if str(res).startswith(("USER_TAKEOVER:", "STOPPED:")):
                            self._line({"type": "takeover", "step": step, "message": res})
                            return

                        history.append(f"Step {step}: {act}({label}) -> {res}")
                        audit_log.record(
                            event_type="skydive_step", action=f"{act}: {label}",
                            decision="MAKER_CHECKER_APPROVED" if confirmed else "AUTO_APPROVED",
                            domain="desktop", detail=str(res)[:240],
                            mode="local" if state.offline else "cloud",
                        )
                        self._line({"type": "executed", "step": step, "action": act, "result": res})
                        _time.sleep(0.18)

                final_sum = f"Done with {goal}."
                self._line({"type": "done", "step": max_steps, "summary": final_sum})
                _speak_summary(final_sum)
            except Exception as exc:
                self._line({"type": "error", "message": str(exc)})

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
