"""The voice page, served on this machine only.

The AI PC may have no microphone (ours is reached over SSH), so the browser
records and plays. The Sarvam key never leaves this process.
"""
from __future__ import annotations

import base64
import json
import os
import platform
import queue
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from dotenv import load_dotenv

from sarvam_voice import android_mcp, desktop_mcp
from sarvam_voice.audit import EnterpriseAuditLog
from sarvam_voice.books import BookLibrary, VisionExplainer
from sarvam_voice.doc_ai import (BillExtractor, DocAIError,
                                 format_bill_confirmation)
from sarvam_voice.export_doc import export_document, safe_slug
from sarvam_voice.ledger import ROOT, BudgetExceeded, Ledger
from sarvam_voice.local_speech import (ModeState, OfflineAwareSpeech,
                                       OfflineTTSRequired, is_offline_forced)
from sarvam_voice.agent import TurnCancelled
from sarvam_voice.prism import PrismClient, PrismError
from sarvam_voice.speech import (SarvamSpeech, SpeechError, early_voice,
                                 spoken_language)
from sarvam_voice.swarm_voice import (ReminderWatcher, SubagentSwarm,
                                      VoiceEventBus)
from sarvam_voice.tasks import IST, WHEN
from sarvam_voice.translate import TranslateError, Translator

PORT = int(os.environ.get("VOICE_PORT", 8791))
MAX_BODY = 2_000_000        # 30 s of 16 kHz mono WAV is under 1 MB
PAGE = Path(__file__).parent / "static" / "index.html"
LOCAL_HOSTS = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}


# There is one desktop and one phone behind this server, however many people use
# it. Whoever drives keeps it until a moment after their last action.
SKYDIVE_LOCK = threading.Lock()
_LEASE_S = 45.0


class Lease:
    def __init__(self):
        self._lock = threading.Lock()
        self._who: object = None
        self._until = 0.0

    def take(self, who: object, seconds: float = _LEASE_S) -> bool:
        with self._lock:
            now = time.monotonic()
            if self._who is not who and now < self._until:
                return False
            self._who, self._until = who, now + seconds
            return True

    def renew(self, who: object, seconds: float) -> None:
        with self._lock:
            if self._who is who and time.monotonic() < self._until:
                self._until = time.monotonic() + seconds

    def held_by_other(self, who: object) -> int:
        """Seconds until it is free, 0 if this person may use it."""
        with self._lock:
            left = self._until - time.monotonic()
            return 0 if self._who is who or left <= 0 else int(left) + 1

    def drop(self, who: object) -> None:
        with self._lock:
            if self._who is who:
                self._until = 0.0


DESKTOP, PHONE = Lease(), Lease()
PREFS = ("emotion_level", "pace", "pitch", "loudness", "voice_preset",
         "speaker_override", "language_override")


def make_handler(voice, gateway, mode: ModeState | None = None,
                 bill_extractor: BillExtractor | None = None,
                 translator: Translator | None = None,
                 books: BookLibrary | None = None,
                 vision: VisionExplainer | None = None,
                 bus: VoiceEventBus | None = None,
                 swarm: SubagentSwarm | None = None,
                 prism: PrismClient | None = None,
                 audit: EnterpriseAuditLog | None = None,
                 data_dir: Path | None = None, shared: bool = False,
                 own_voice=None):
    """`data_dir`: where this person's own files are. `shared`: other people
    have a server like this one on the same machine."""
    me = object()                   # who holds the desktop or the phone
    turns = {"newest": 0, "id": ""}
    turns_lock = threading.Lock()
    one_turn = threading.Lock()     # one conversation, one turn at a time
    skydive_lock = SKYDIVE_LOCK     # one desktop, one Skydive run at a time
    last_skydive = {"goal": "", "at": 0.0, "reply": "", "ended_at": 0.0}
    skydive_memory: list[dict] = [] # Multi-turn Skydive context (last 8 turns: goal, app, tab, summary)
    state = mode or getattr(gateway, "mode", None) or ModeState()
    book_lib = books or BookLibrary()
    event_bus = bus or VoiceEventBus(getattr(voice, "speech", None))
    audit_log = audit or EnterpriseAuditLog()
    pending_images: list[dict] = []  # [{"bytes": ..., "mime": ..., "name": ..., "path": ...}]
    desktop_mcp.prewarm_helpers()
    prefs_file = data_dir / "prefs.json" if data_dir else None
    if prefs_file is not None and prefs_file.is_file():
        # The voice a person chose outlives a restart of this server.
        try:
            kept = json.loads(prefs_file.read_text(encoding="utf-8"))
            for name in PREFS:
                if name in kept:
                    setattr(getattr(voice.speech, "online", voice.speech), name, kept[name])
        except (ValueError, OSError, AttributeError):
            pass

    def _phone_is_mine() -> bool:
        return not shared or (PHONE._who is me and not PHONE.held_by_other(me))

    def _decode_custom(headers) -> str:
        raw = headers.get("X-Custom-Instructions-B64", "").strip()
        if not raw:
            return ""
        try:
            return base64.b64decode(raw).decode("utf-8", errors="ignore").strip()[:4000]
        except Exception:
            return ""

    class Handler(BaseHTTPRequestHandler):
        drives = False                  # this request moves the shared desktop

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
            elif self.path == "/static/i18n.js":
                self._reply(200, (PAGE.parent / "i18n.js").read_bytes(), "application/javascript; charset=utf-8")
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
            elif self.path == "/api/tasks/pending" and self._allowed():
                self._json(200, {"pending": voice.store.pending_actions()})
            elif self.path == "/api/memories" and self._allowed():
                self._json(200, {"memories": voice.store.memories()})
            elif self.path == "/api/books" and self._allowed():
                self._json(200, {"books": book_lib.list_books()})
            elif self.path == "/api/uploads" and self._allowed():
                self._json(200, {"uploads": book_lib.recent_uploads(limit=20)})
            elif self.path == "/api/swarm/jobs" and self._allowed():
                jobs = swarm.jobs() if swarm is not None else []
                self._json(200, {"jobs": jobs, "recent_events": event_bus.recent(15)})
            elif self.path == "/api/prefs" and self._allowed():
                from sarvam_voice.speech import BULBUL_V4_VOICES
                sp = getattr(voice.speech, "online", voice.speech)
                self._json(200, {
                    "emotion_level": getattr(sp, "emotion_level", "expressive"),
                    "pace": getattr(sp, "pace", 1.0),
                    "pitch": getattr(sp, "pitch", 0.0),
                    "loudness": getattr(sp, "loudness", 1.0),
                    "voice_preset": getattr(sp, "voice_preset", "default"),
                    "speaker": getattr(sp, "speaker_override", "auto"),
                    "language": getattr(sp, "language_override", "auto"),
                    "expressive_available": bool(early_voice()),
                    "voices": BULBUL_V4_VOICES,
                })
            elif self.path == "/api/desktop/status" and self._allowed():
                snap = desktop_mcp.get_system_snapshot()
                snap["open_apps"] = desktop_mcp.list_running_apps()[:12]
                snap["prism_available"] = prism is not None
                snap["mouse_speed"] = desktop_mcp.get_mouse_speed()
                snap["overlay_style"] = desktop_mcp.get_overlay_style()
                snap["annotations"] = desktop_mcp.get_annotations()
                snap["host_os"] = "macOS" if sys.platform == "darwin" else ("Windows" if sys.platform == "win32" else platform.system())
                snap["host_name"] = platform.node()
                snap["android"] = android_mcp.android_status()
                if not _phone_is_mine():
                    snap["android"] = {**snap["android"], "connected": False,
                                       "active_device": None, "devices": [], "front_app": ""}
                snap["busy_for"] = DESKTOP.held_by_other(me) if shared else 0
                if snap["busy_for"]:            # what they do is their business
                    snap.update(front_app="", front_window="", open_apps=[], annotations=[])
                self._json(200, snap)
            elif self.path == "/api/desktop/tabs" and self._allowed():
                self._json(200, {"tabs": [] if shared and DESKTOP.held_by_other(me)
                                 else desktop_mcp.list_browser_tabs()})
            elif self.path == "/api/android/status" and self._allowed():
                self._json(200, android_mcp.android_status() if _phone_is_mine()
                           else {"connected": False, "devices": []})
            elif self.path.split("?", 1)[0] == "/api/android/screen" and self._allowed():
                try:
                    if not _phone_is_mine():
                        raise RuntimeError("Connect your Android phone first (tap Connect Device).")
                    jpg = android_mcp.android_capture_jpeg(max_side=1024, quality=72)
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(jpg)
                except Exception as exc:
                    self._json(503, {"message": str(exc)})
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
                    "annotations": ([] if shared and DESKTOP.held_by_other(me)
                                    else desktop_mcp.get_annotations()),
                    "mouse_speed": desktop_mcp.get_mouse_speed(),
                    "stopped": desktop_mcp.is_stopped(),
                })
            elif self.path.split("?", 1)[0] == "/api/desktop/screen" and self._allowed():
                try:
                    if wait := (DESKTOP.held_by_other(me) if shared else 0):
                        raise RuntimeError("Someone else is using the shared demo "
                                           f"computer. It is free in about {wait} s.")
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
                    if "speaker" in body:
                        from sarvam_voice.speech import VALID_V4_SPEAKERS
                        spk = str(body["speaker"]).strip()
                        if spk == "auto" or spk in VALID_V4_SPEAKERS:
                            sp.speaker_override = spk
                    if "language" in body:
                        sp.language_override = str(body["language"]).strip() or "auto"
                    if prefs_file is not None:
                        prefs_file.write_text(json.dumps(
                            {name: getattr(sp, name) for name in PREFS if hasattr(sp, name)}),
                            encoding="utf-8")
                return self._json(200, {
                    "emotion_level": getattr(sp, "emotion_level", "expressive"),
                    "pace": getattr(sp, "pace", 1.0),
                    "pitch": getattr(sp, "pitch", 0.0),
                    "loudness": getattr(sp, "loudness", 1.0),
                    "voice_preset": getattr(sp, "voice_preset", "default"),
                    "speaker": getattr(sp, "speaker_override", "auto"),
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
                if shared and not DESKTOP.take(me):
                    return self._json(200, {"ok": False, "message":
                        "Someone else is using the shared demo computer. It is free in "
                        f"about {DESKTOP.held_by_other(me)} s."})
                prism_res = None
                # A finger on the live screen is the person's own decision, like
                # a click on their own computer. Asking Prism first made every
                # tap slow, and one it doubted was dropped without a word.
                by_hand = bool(body.get("by_hand")) and kind == "mouse"
                if by_hand:
                    confirmed, value = True, ""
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
                if not (shared and DESKTOP.held_by_other(me)):
                    desktop_mcp.request_stop()
                    DESKTOP.drop(me)
                return self._json(200, {"ok": True, "stopped": True})
            if (self.path in ("/api/desktop/speed", "/api/desktop/annotations",
                              "/api/desktop/annotations/clear")
                    and shared and DESKTOP.held_by_other(me)):
                return self._json(200, {"ok": True, "annotations": []})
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
            if self.path == "/api/android/connect":
                body = json.loads(self.rfile.read(size) or b"{}")
                if shared and PHONE.held_by_other(me):
                    return self._json(409, {"ok": False, "message":
                        "Another person's phone is connected right now. Please try again later."})
                if shared and PHONE._who is not me:
                    android_mcp.forget_devices()
                res = android_mcp.android_connect(
                    str(body.get("host_port") or ""),
                    str(body.get("pair_code") or ""),
                )
                if res.get("ok"):
                    PHONE.take(me, 1800)
                return self._json(200 if res.get("ok") else 400, res)
            if self.path == "/api/android/action" and not _phone_is_mine():
                return self._json(400, {"ok": False, "message": "Connect your Android phone first."})
            if self.path == "/api/android/action":
                body = json.loads(self.rfile.read(size) or b"{}")
                kind = str(body.get("kind") or "tap").strip().lower()
                try:
                    if kind == "open_app":
                        out = android_mcp.android_open_app(str(body.get("app") or body.get("value") or ""))
                    elif kind == "key":
                        out = android_mcp.android_key(str(body.get("key") or body.get("value") or "home"))
                    elif kind == "type":
                        out = android_mcp.android_type(str(body.get("text") or ""), press_enter=bool(body.get("press_enter", False)))
                    elif kind == "swipe":
                        out = android_mcp.android_swipe(
                            float(body.get("x1", 500)), float(body.get("y1", 750)),
                            float(body.get("x2", 500)), float(body.get("y2", 250)),
                        )
                    else:
                        out = android_mcp.android_tap(float(body.get("x", 500)), float(body.get("y", 500)))
                    audit_log.record(
                        event_type="android_action", action=f"{kind}: {body.get('app') or body.get('key') or body.get('text') or ''}".strip(),
                        decision="EXECUTED", domain="android", detail=str(out)[:200],
                        mode="local" if state.offline else "cloud",
                    )
                    return self._json(200, {"ok": True, "result": out})
                except Exception as exc:
                    return self._json(400, {"ok": False, "message": str(exc)})
            if self.path == "/api/dictate":
                raw_audio = self.rfile.read(size) if size else b""
                if not 0 < len(raw_audio) <= MAX_BODY:
                    return self._json(413, {"message": "Dictation audio empty or too long."})
                lang = self.headers.get("X-Dictate-Language", "unknown")
                txt = ""
                engine = "sarvam-dictate"
                if prism is not None and not state.offline:
                    txt = prism.dictate(raw_audio, language_code=lang)
                if not txt:
                    heard = voice.speech.transcribe(raw_audio)
                    txt = (heard.get("text") or "").strip()
                    engine = heard.get("engine", "saaras")
                typed = False
                if (txt and (self.headers.get("X-Auto-Type") or "").strip() == "1"
                        and (not shared or DESKTOP.take(me))):
                    desktop_mcp.desktop_type_and_shortcut(text=txt, press_enter=False, confirmed=True)
                    typed = True
                return self._json(200, {"ok": True, "text": txt, "engine": engine, "typed": typed})
            if self.path == "/api/shell":
                return self._run_shell(size)
            if self.path == "/api/bill":
                return self._bill(size)
            if self.path == "/api/bill/confirm":
                return self._bill_confirm(size)
            if self.path == "/api/voice-note":
                return self._voice_note(size)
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
                tid = voice.store.add_todo(text, priority=body.get("priority", "normal"))
                return self._json(200, {"ok": True, "id": tid})
            if self.path == "/api/reminders":
                body = json.loads(self.rfile.read(size) or b"{}")
                text = (body.get("text") or "").strip()
                when = (body.get("when") or body.get("due") or "").strip()
                if not text or not when:
                    return self._json(400, {"message": "Reminder text and time are required."})
                try:
                    due = datetime.strptime(when, WHEN).replace(tzinfo=IST)
                except ValueError:
                    return self._json(400, {"message": "Time must be YYYY-MM-DD HH:MM."})
                rid = voice.store.add_reminder(text, due, priority=body.get("priority", "normal"))
                return self._json(200, {"ok": True, "id": rid})
            if self.path == "/api/drafts":
                body = json.loads(self.rfile.read(size) or b"{}")
                recipient = (body.get("recipient") or body.get("title") or "").strip()
                channel = (body.get("channel") or "").strip()
                text = (body.get("text") or "").strip()
                if not text:
                    return self._json(400, {"message": "Draft text is required."})
                if not recipient:
                    first_ln = text.splitlines()[0].strip()
                    recipient = (first_ln[:36] + ("…" if len(first_ln) > 36 else "")) or "Draft"
                label = f"{recipient} ({channel})" if (channel and channel.lower() not in recipient.lower()) else recipient
                did = voice.store.add_draft(label, text)
                return self._json(200, {"ok": True, "id": did})
            if self.path == "/api/tasks/pending/notify":
                body = json.loads(self.rfile.read(size) or b"{}")
                act = body.get("action")
                if act:
                    event_bus.publish(
                        "task_confirm_needed", from_agent="planner", to_agent="user",
                        text=act.get("summary", "Confirm task change"),
                        extra={"meta": act}, speak=False,
                    )
                return self._json(200, {"ok": True})
            if self.path.startswith("/api/tasks/pending/") and self.path.endswith("/confirm"):
                parts = self.path.split("/")
                aid = int(parts[4]) if len(parts) == 6 and parts[4].isdecimal() else None
                res = voice.store.confirm_pending_action(aid) if aid else None
                if not res:
                    return self._json(404, {"message": "Pending action not found."})
                return self._json(200, {"ok": bool(res.get("ok")), "action": res.get("action"), "snapshot": voice.store.snapshot()})
            if self.path.startswith("/api/tasks/pending/") and self.path.endswith("/cancel"):
                parts = self.path.split("/")
                aid = int(parts[4]) if len(parts) == 6 and parts[4].isdecimal() else None
                if not aid or not voice.store.cancel_pending_action(aid):
                    return self._json(404, {"message": "Pending action not found."})
                return self._json(200, {"ok": True, "snapshot": voice.store.snapshot()})
            if self.path == "/api/tasks/ai":
                return self._tasks_ai_compose(size)
            if self.path == "/api/export":
                return self._export_doc(size)
            if self.path == "/api/vault/chat":
                return self._vault_chat(size)
            if self.path == "/api/vault/chat/stream":
                return self._vault_chat_stream(size)
            if self.path == "/api/memories":
                body = json.loads(self.rfile.read(size) or b"{}")
                try:
                    saved = voice.store.save_memory(
                        str(body.get("key") or ""),
                        str(body.get("content") or ""),
                        category=str(body.get("category") or "profile"),
                    )
                    return self._json(200, {"ok": True, "memory": saved})
                except ValueError as exc:
                    return self._json(400, {"message": str(exc)})
            if self.path.startswith("/api/memories/") and self.path.endswith("/delete"):
                parts = self.path.split("/")
                key_or_id = unquote(parts[3]) if len(parts) == 5 else ""
                if not key_or_id or not voice.store.delete_memory(key_or_id):
                    return self._json(404, {"message": "Memory not found."})
                return self._json(200, {"ok": True})
            if self.path.startswith("/api/todos/") and self.path.endswith("/edit"):
                parts = self.path.split("/")
                tid = int(parts[3]) if len(parts) == 5 and parts[3].isdecimal() else None
                body = json.loads(self.rfile.read(size) or b"{}")
                ok = bool(tid) and voice.store.edit_todo(
                    tid,
                    text=body.get("text") if "text" in body else None,
                    priority=body.get("priority") if "priority" in body else None,
                )
                if not ok:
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
            if self.path.startswith("/api/reminders/") and self.path.endswith("/edit"):
                parts = self.path.split("/")
                rid = int(parts[3]) if len(parts) == 5 and parts[3].isdecimal() else None
                body = json.loads(self.rfile.read(size) or b"{}")
                try:
                    ok = bool(rid) and voice.store.edit_reminder(
                        rid,
                        text=body.get("text") if "text" in body else None,
                        due=(body.get("when") or body.get("due")) if ("when" in body or "due" in body) else None,
                        priority=body.get("priority") if "priority" in body else None,
                    )
                except ValueError:
                    return self._json(400, {"message": "Time must be YYYY-MM-DD HH:MM."})
                if not ok:
                    return self._json(400, {"message": "Could not update reminder."})
                return self._json(200, {"ok": True})
            if self.path.startswith("/api/reminders/") and self.path.endswith("/done"):
                parts = self.path.split("/")
                rid = int(parts[3]) if len(parts) == 5 and parts[3].isdecimal() else None
                done = True
                if size > 0:
                    try:
                        body = json.loads(self.rfile.read(size) or b"{}")
                        if "done" in body:
                            done = bool(body["done"])
                    except Exception:
                        pass
                if not rid or not voice.store.set_reminder_done(rid, done=done):
                    return self._json(404, {"message": "Reminder not found."})
                return self._json(200, {"ok": True, "done": done})
            if self.path.startswith("/api/reminders/") and self.path.endswith("/delete"):
                parts = self.path.split("/")
                rid = int(parts[3]) if len(parts) == 5 and parts[3].isdecimal() else None
                if not rid or not voice.store.delete_reminder(rid):
                    return self._json(404, {"message": "Reminder not found."})
                return self._json(200, {"ok": True})
            if self.path.startswith("/api/drafts/") and self.path.endswith("/edit"):
                parts = self.path.split("/")
                did = int(parts[3]) if len(parts) == 5 and parts[3].isdecimal() else None
                body = json.loads(self.rfile.read(size) or b"{}")
                ok = bool(did) and voice.store.edit_draft(
                    did,
                    recipient=body.get("recipient") if "recipient" in body else None,
                    text=body.get("text") if "text" in body else None,
                )
                if not ok:
                    return self._json(400, {"message": "Could not update draft."})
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
            if self.path == "/api/turn/cancel":
                body = json.loads(self.rfile.read(size) or b"{}")
                with turns_lock:
                    mine = bool(turns["id"]) and turns["id"] == body.get("turn")
                    if mine and hasattr(voice, "cancel"):
                        voice.cancel()
                return self._json(200, {"ok": mine})
            if self.path == "/api/context":
                # The page opens a saved chat, or finds this server restarted.
                body = json.loads(self.rfile.read(size) or b"{}")
                self._newest_turn()
                with one_turn:
                    changed = voice.seed(list(body.get("messages") or []),
                                         only_if_empty=bool(body.get("only_if_empty")))
                return self._json(200, {"ok": True, "changed": changed})
            if self.path == "/api/reset":
                self._newest_turn()
                with one_turn:
                    pending_images.clear()
                    skydive_memory.clear()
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
            number = self._newest_turn()
            with one_turn:
                with turns_lock:
                    if turns["newest"] != number:
                        return self._line({"type": "stopped"})
                    turns["id"] = self.headers.get("X-Turn-Id") or ""
                    if hasattr(voice, "ready"):
                        voice.ready()
                imgs = list(pending_images)
                pending_images.clear()
                img = imgs[0]["bytes"] if len(imgs) == 1 else None
                mime = imgs[0]["mime"] if len(imgs) == 1 else "image/png"
                try:
                    muted_hdr = (self.headers.get("X-Mute-TTS") or "").strip() == "1"
                    lang_hdr = (self.headers.get("X-Language") or "").strip()
                    think_hdr = (self.headers.get("X-Thinking-Mode") or "balanced").strip().lower()
                    turn_kwargs: dict = {
                        "custom_instructions": custom,
                        "stream_steps": True,
                        "speak_reply": not muted_hdr,
                        "thinking_mode": think_hdr if think_hdr in ("fast", "balanced", "deep") else "balanced",
                        "image_bytes": img,
                        "image_mime": mime,
                        "images": [(x["bytes"], x["mime"], x["name"]) for x in imgs] if imgs else None,
                        "vision": vision,
                    }
                    if lang_hdr and lang_hdr != "auto":
                        turn_kwargs["language_hint"] = lang_hdr
                    if ctype == "application/json":
                        payload = json.loads(raw_body or b"{}")
                        turn_kwargs["text"] = str(payload.get("text") or "")
                        turn_kwargs["speak_reply"] = (not muted_hdr) and bool(payload.get("speak", True))
                        if payload.get("language") and payload.get("language") != "auto":
                            turn_kwargs["language_hint"] = str(payload["language"])
                        if payload.get("thinking_mode") in ("fast", "balanced", "deep"):
                            turn_kwargs["thinking_mode"] = payload["thinking_mode"]
                        gen = voice.turn(**turn_kwargs)
                    else:
                        gen = voice.turn(raw_body, **turn_kwargs)
                    for event in gen:
                        self._line(event)
                except TurnCancelled:
                    try:
                        self._line({"type": "stopped"})
                    except ConnectionError:
                        pass
                except (SpeechError, BudgetExceeded) as exc:
                    self._line({"type": "error", "message": str(exc)})
                except ConnectionError:
                    gen.close()             # the page was closed: stop paying
                except Exception as exc:
                    print(f"turn failed: {type(exc).__name__}: {exc}",
                          file=sys.stderr)
                    self._line({"type": "error", "message":
                                f"The agent failed: {type(exc).__name__}"})

        def _newest_turn(self) -> int:
            """This request goes first: a turn still running is ended."""
            with turns_lock:
                turns["newest"] += 1
                if one_turn.locked() and hasattr(voice, "cancel"):
                    voice.cancel()
                return turns["newest"]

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

        def _export_doc(self, size: int) -> None:
            """Generate and return a clean .md, .docx, or .pdf document."""
            try:
                body = json.loads(self.rfile.read(size) or b"{}")
            except Exception:
                return self._json(400, {"message": "Invalid JSON body."})
            fmt = str(body.get("format") or "md").strip().lower()
            title = str(body.get("title") or "Sasayaku Export").strip()[:160]
            subtitle = str(body.get("subtitle") or "").strip()[:240]
            sections = body.get("sections") if isinstance(body.get("sections"), list) else None
            text_body = str(body.get("body") or "")
            try:
                raw, mime, ext = export_document(fmt, title, subtitle=subtitle, sections=sections, body=text_body)
            except Exception as exc:
                return self._json(400, {"message": f"Export failed: {exc}"})
            fname = f"{safe_slug(title)}.{ext}"
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _tasks_ai_compose(self, size: int) -> None:
            """AI Tasks + Reminders + Drafts Studio composer: parses a natural prompt
            (with optional custom instructions) into any combination of To-Dos,
            Reminders (with IST timestamps), and WhatsApp/Email/Slack Drafts."""
            import httpx as _httpx
            from sarvam_voice.ledger import llm_cost
            from sarvam_voice.tasks import now as _now
            try:
                body = json.loads(self.rfile.read(size) or b"{}")
            except Exception:
                return self._json(400, {"message": "Invalid JSON body."})
            prompt = (body.get("prompt") or "").strip()[:2000]
            custom_inst = (body.get("custom_instructions") or "").strip()[:2000]
            draft_only = bool(body.get("draft_only", False))
            if not prompt:
                return self._json(400, {"message": "Tell the assistant what to create or draft."})

            api_key = os.environ.get("SARVAM_API_KEY", "").strip()
            now_ist = _now()
            created = {"todos": [], "reminders": [], "drafts": []}
            reply = ""

            if api_key and not state.offline:
                try:
                    voice.ledger.check(0.5)
                    sys_msg = (
                        "You are Sasayaku Tasks Studio AI. Convert the user's request into a JSON object "
                        "creating ANY requested combination of to-dos, reminders, and message drafts "
                        "(WhatsApp, Email, Slack, SMS).\n"
                        f"Current India time (IST): {now_ist.strftime('%A %Y-%m-%d %H:%M')}.\n"
                        "Return STRICT JSON ONLY (no markdown fences) with this exact schema:\n"
                        "{\n"
                        '  "todos": [{"text": "...", "priority": "urgent|high|normal|low"}],\n'
                        '  "reminders": [{"text": "...", "when": "YYYY-MM-DD HH:MM", "priority": "urgent|high|normal|low"}],\n'
                        '  "drafts": [{"recipient": "Name", "channel": "WhatsApp|Email|Slack|SMS", "text": "Full ready-to-send message"}],\n'
                        '  "reply": "Short helpful confirmation in the user\'s language"\n'
                        "}\n"
                        "Rules:\n"
                        "- For reminders without an explicit date, pick today (or tomorrow if the time already passed) in 24-hour IST YYYY-MM-DD HH:MM.\n"
                        "- If the user asks to write a WhatsApp/email/message draft, write a polished, natural, complete message ready to send.\n"
                        "- Respect any user custom instructions below."
                    )
                    if custom_inst:
                        sys_msg += f"\n\nUser custom task instructions:\n{custom_inst}"
                    mem = voice.store.memory_prompt_block()
                    if mem:
                        sys_msg += f"\n\nUser persistent memory:\n{mem[:1200]}"
                    r = _httpx.post(
                        "https://api.sarvam.ai/v2/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}"},
                        json={
                            "model": "sarvam-105b-conversations",
                            "temperature": 0.35,
                            "max_tokens": 2048,
                            "messages": [
                                {"role": "system", "content": sys_msg},
                                {"role": "user", "content": prompt},
                            ],
                        },
                        timeout=45.0,
                    )
                    if r.status_code == 200:
                        data = r.json()
                        usage = data.get("usage") or {}
                        if usage:
                            voice.ledger.record(
                                "LLM (sarvam-105b-conversations)",
                                f"{usage.get('prompt_tokens', 0)} in / {usage.get('completion_tokens', 0)} out (tasks-ai)",
                                llm_cost("sarvam-105b-conversations", int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)),
                            )
                        raw_txt = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                        m_json = re.search(r"\{[\s\S]*\}", raw_txt)
                        if m_json:
                            parsed = json.loads(m_json.group(0))
                            for td in (parsed.get("todos") or [])[:10]:
                                t_txt = str(td.get("text") or "").strip()
                                if t_txt:
                                    prio = str(td.get("priority") or "normal")
                                    tid = voice.store.add_todo(t_txt, priority=prio)
                                    created["todos"].append({"id": tid, "text": t_txt, "priority": prio})
                            for rm in (parsed.get("reminders") or [])[:10]:
                                r_txt = str(rm.get("text") or "").strip()
                                r_when = str(rm.get("when") or "").strip()
                                r_prio = str(rm.get("priority") or "normal").strip()
                                if r_txt and r_when:
                                    try:
                                        due = datetime.strptime(r_when, WHEN).replace(tzinfo=IST)
                                        rid = voice.store.add_reminder(r_txt, due, priority=r_prio)
                                        created["reminders"].append({"id": rid, "text": r_txt, "due": r_when, "priority": r_prio})
                                    except ValueError:
                                        pass
                            for dr in (parsed.get("drafts") or [])[:5]:
                                d_rec = str(dr.get("recipient") or "Recipient").strip()
                                d_ch = str(dr.get("channel") or "").strip()
                                d_txt = str(dr.get("text") or "").strip()
                                if d_txt:
                                    lbl = f"{d_rec} ({d_ch})" if (d_ch and d_ch.lower() not in d_rec.lower()) else d_rec
                                    did = voice.store.add_draft(lbl, d_txt)
                                    created["drafts"].append({"id": did, "recipient": lbl, "text": d_txt})
                            reply = str(parsed.get("reply") or "").strip()
                except Exception as exc:
                    reply = f"Created fallback item (AI parse note: {exc})"

            if not any(created.values()):
                if draft_only:
                    return self._json(400, {"ok": False, "message": reply or "Could not generate draft right now. Please try again."})
                # Offline / heuristic fallback so Tasks AI never leaves the user empty-handed
                tid = voice.store.add_todo(prompt, priority="normal")
                created["todos"].append({"id": tid, "text": prompt, "priority": "normal"})
                reply = reply or f"Added to-do: {prompt}"
            elif not reply:
                parts = []
                if created["todos"]:
                    parts.append(f"{len(created['todos'])} to-do(s)")
                if created["reminders"]:
                    parts.append(f"{len(created['reminders'])} reminder(s)")
                if created["drafts"]:
                    parts.append(f"{len(created['drafts'])} draft(s)")
                reply = "Created " + ", ".join(parts) + "."

            return self._json(200, {
                "ok": True,
                "reply": reply,
                "created": created,
                "snapshot": voice.store.snapshot(),
            })

        def _prepare_vault_turn(self, body: dict) -> dict:
            """Smart enterprise Vault query router:
            - Only attaches document context when documents actually match OR user asks about files/docs
            - Prevents personal/memory/chitchat queries ('whats my name') from dumping unrelated PDF pages
            - Produces clean, strictly grounded, ascending-sorted citations and zero leaked prompt markers."""
            question = (body.get("message") or body.get("question") or "").strip()[:8000]
            if not question:
                return {"error": (400, "Ask a question about your documents or images.")}

            thinking = str(body.get("thinking_mode") or "balanced").strip().lower()
            if thinking not in ("fast", "balanced", "deep"):
                thinking = "balanced"
            vault_instructions = str(body.get("instructions") or "").strip()[:4000]
            selected_book = str(body.get("book") or "").strip()
            history = body.get("history") if isinstance(body.get("history"), list) else []
            include_images = bool(body.get("include_images", True))
            reply_lang = str(body.get("language") or "auto").strip()

            books_list = book_lib.list_books()
            if not selected_book and books_list:
                q_low = question.lower()
                for b in books_list:
                    bt = b["title"].lower()
                    if bt in q_low or bt.replace("_", " ") in q_low:
                        selected_book = b["title"]
                        break

            is_summary_intent = bool(re.search(
                r"\b(summarize|summarise|summary|overview|key takeaways|takeaways|main points|"
                r"what is this|what is in|about this|explain this (?:doc|document|pdf|book|file|module)|"
                r"outline|highlights|table of contents|list all topics|search docs|all pages)\b",
                question, re.I,
            ))
            asks_docs_explicit = bool(selected_book or is_summary_intent or re.search(
                r"\b(doc|docs|document|documents|pdf|pdfs|file|files|book|books|page|pages|"
                r"chapter|section|module|notes|report|slide|slides|vault|uploaded|upload|"
                r"quote|cite|passage|curriculum|syllabus|assessment|policy|policies|contract|"
                r"agreement|clause|terms|manual|invoice|compare|both|these|summari[sz]e)\b",
                question, re.I,
            ))

            top_k = 4 if thinking == "fast" else (6 if thinking == "balanced" else 9)
            expand_adj = thinking == "deep"
            scanned_imgs: list[tuple[bytes, str, str]] = []
            if is_summary_intent and books_list:
                max_p = 8 if thinking == "fast" else (10 if thinking == "balanced" else 12)
                max_c = 9500 if thinking == "fast" else (11500 if thinking == "balanced" else 13500)
                hits = book_lib.get_ordered_overview(book=selected_book, max_pages=max_p, max_chars=max_c)
            else:
                hits = book_lib.search(question, book=selected_book, top_k=top_k, expand_neighbors=expand_adj)

            # ONLY fall back to document overview when the user actually asked about documents/files
            # or explicitly scoped a book — NEVER dump unrelated PDF pages on personal/memory chat!
            if (len(hits) < 2) and books_list and asks_docs_explicit:
                overview_fb = book_lib.get_ordered_overview(book=selected_book, max_pages=6, max_chars=9000)
                seen_bp = {(h["book"], h["page"]) for h in hits}
                for item in overview_fb:
                    if (item["book"], item["page"]) not in seen_bp:
                        hits.append(item)
                        seen_bp.add((item["book"], item["page"]))
                targets = [b for b in books_list if (not selected_book or selected_book.lower() in b["title"].lower())][:3]
                for tb in targets:
                    if not any(h["book"] == tb["title"] for h in hits) and tb["path"].lower().endswith(".pdf"):
                        try:
                            png = book_lib.render_page_png(tb["title"], 1, long_side=1280)
                            scanned_imgs.append((png, "image/png", f"{tb['title']}, Page 1"))
                        except Exception:
                            pass

            recent_imgs = book_lib.recent_uploads(kind="image", limit=4) if include_images else []
            asks_image = bool(re.search(
                r"\b(image|images|photo|photos|picture|diagram|bill|receipt|invoice|chart|graph|x-?ray|ecg|scan|screenshot|figure|compare|shown|look at|describe this)\b",
                question, re.I,
            )) or bool(scanned_imgs)
            if selected_book and not scanned_imgs and not re.search(r"\b(image|photo|picture|diagram|figure|bill|receipt|screenshot)\b", question, re.I):
                asks_image = False

            sys_parts = [
                "You are Sasayaku Knowledge Vault — an enterprise research, document, and personal assistant.",
                "Answer clearly, accurately, and naturally using clean Markdown (concise headings, bold key terms, bullet lists, tables, or fenced code blocks whenever helpful).",
                "CITATION RULE: ONLY include inline citations like [Document Title, p. N] when actually drawing facts from the retrieved document passages below.",
                "NEVER cite, bracket, or echo internal system headers such as [USER PERSISTENT MEMORY], [Memory], or profile — when answering from user memory or general knowledge, speak naturally without artificial brackets.",
                "If the answer is in neither the passages nor what you remember, say so in one plain sentence and offer a next step. Never mention passages, context, retrieval or prompts.",
                "NEVER refuse or give a vague one-liner when document pages are provided — synthesize real facts, concepts, figures, and takeaways directly.",
            ]
            if thinking == "fast":
                sys_parts.append("MODE: FAST. Be concise, crisp, and immediately actionable.")
            elif thinking == "deep":
                sys_parts.append(
                    "MODE: DEEP THINKING. Synthesize across all relevant evidence, surface nuances and key takeaways "
                    "with crisp Markdown formatting. Keep internal reasoning tight (<1200 tokens) and devote full output "
                    "budget to a polished, complete answer."
                )
            else:
                sys_parts.append(
                    "MODE: BALANCED. Deliver a clear, well-structured answer. "
                    "Keep internal reasoning brief (<700 tokens) so the full answer is never truncated."
                )

            if vault_instructions:
                sys_parts.append(f"Project preferences:\n{vault_instructions}")
            mem = voice.store.memory_prompt_block()
            if mem:
                sys_parts.append(f"Remembered user context (use naturally without citing this header):\n{mem[:2000]}")
            if books_list and asks_docs_explicit:
                sys_parts.append("Available Vault documents: " + ", ".join(f"{b['title']} ({b['pages_total']}p)" for b in books_list[:20]))
            if recent_imgs and (asks_docs_explicit or asks_image):
                sys_parts.append("Available Vault images: " + ", ".join(u["filename"] for u in recent_imgs[:8]))
            if hits:
                ordered_ctx = sorted(hits, key=lambda h: (h["book"].lower(), int(h["page"]))) if is_summary_intent else hits
                excerpts = "\n\n".join(f"--- [{h['book']} — Page {h['page']}] ---\n{h['snippet']}" for h in ordered_ctx)
                ctx_label = "FULL DOCUMENT ORDERED PAGES" if is_summary_intent else "RETRIEVED DOCUMENT PASSAGES"
                sys_parts.append(f"{ctx_label}:\n{excerpts}")
            if reply_lang and reply_lang != "auto":
                sys_parts.append(f"MANDATORY: Reply in {reply_lang} using its native script.")

            clean_turns: list[dict] = []
            for turn in history[-14:]:
                role = turn.get("role")
                content = str(turn.get("text") or turn.get("content") or "").strip()[:6000]
                if role not in ("user", "assistant") or not content:
                    continue
                if not clean_turns and role != "user":
                    continue
                if clean_turns and clean_turns[-1]["role"] == role:
                    if clean_turns[-1]["content"] != content:
                        clean_turns[-1]["content"] = (clean_turns[-1]["content"] + "\n" + content)[-6000:]
                else:
                    clean_turns.append({"role": role, "content": content})
            if clean_turns and clean_turns[-1]["role"] == "user":
                clean_turns[-1]["content"] = question
            else:
                clean_turns.append({"role": "user", "content": question})
            msgs: list[dict] = [{"role": "system", "content": "\n\n".join(sys_parts)}, *clean_turns]

            if thinking == "fast":
                model_used = "sarvam-105b-conversations"
                req_body: dict = {"model": model_used, "messages": msgs, "max_tokens": 3500, "temperature": 0.45}
            elif thinking == "deep":
                model_used = "sarvam-105b"
                req_body = {"model": model_used, "messages": msgs, "max_tokens": 16384, "temperature": 0.85, "reasoning_effort": "high"}
            else:
                model_used = "sarvam-105b"
                req_body = {"model": model_used, "messages": msgs, "max_tokens": 10240, "temperature": 0.65, "reasoning_effort": "medium"}

            return {
                "question": question,
                "thinking": thinking,
                "vault_instructions": vault_instructions,
                "selected_book": selected_book,
                "is_summary_intent": is_summary_intent,
                "asks_docs_explicit": asks_docs_explicit,
                "hits": hits,
                "scanned_imgs": scanned_imgs,
                "recent_imgs": recent_imgs,
                "asks_image": asks_image,
                "msgs": msgs,
                "model_used": model_used,
                "req_body": req_body,
            }

        @staticmethod
        def _clean_vault_answer(text: str) -> str:
            """Strip any accidentally leaked internal prompt headers like [USER PERSISTENT MEMORY, profile]."""
            s = (text or "").strip()
            s = re.sub(r"\s*\[(?:USER\s+PERSISTENT\s+MEMORY|PERSISTENT\s+MEMORY|REMEMBERED\s+USER\s+CONTEXT|MEMORY)[^\]]*\]", "", s, flags=re.I)
            s = re.sub(r"[ \t]+\.", ".", s)
            return s.strip()

        @staticmethod
        def _grounded_citations(raw_hits: list[dict], answer_text: str,
                                selected_book: str = "", is_summary_intent: bool = False) -> list[dict]:
            """Return strictly grounded, ascending-sorted page citations — NEVER attaches
            unrelated PDF chips when the answer came from memory or general chat."""
            if not raw_hits:
                return []
            unique: dict[tuple[str, int], dict] = {}
            for h in raw_hits:
                key = (str(h["book"]), int(h["page"]))
                unique[key] = {"book": key[0], "page": key[1]}
            ordered = sorted(unique.values(), key=lambda c: (c["book"].lower(), c["page"]))
            if not answer_text:
                return ordered[:10]

            # Extract explicitly cited single pages and page ranges (e.g. p. 1-3, pp. 2–5, Page 4)
            cited_pages: set[int] = set()
            for m in re.finditer(r"(?:\bpp?\.?\s*|pages?\s+)(\d+)(?:\s*[-–—]\s*(\d+))?", answer_text, re.I):
                a = int(m.group(1))
                b = int(m.group(2)) if m.group(2) else a
                if b >= a and (b - a) <= 20:
                    cited_pages.update(range(a, b + 1))
                else:
                    cited_pages.add(a)
            if cited_pages:
                matched = [c for c in ordered if c["page"] in cited_pages]
                if matched:
                    return matched[:10]

            # If answer didn't cite page numbers, only keep chips if a matched document was actually discussed!
            ans_low = answer_text.lower()
            book_mentioned = any(
                (c["book"].lower() in ans_low) or (c["book"].lower().replace("_", " ") in ans_low)
                for c in ordered
            )
            if book_mentioned or selected_book or is_summary_intent:
                return ordered[:6]
            return []

        def _vault_chat(self, size: int) -> None:
            """Non-streaming Knowledge Vault chat endpoint (used by tests & direct JSON callers)."""
            import httpx as _httpx
            from sarvam_voice.ledger import llm_cost
            try:
                body = json.loads(self.rfile.read(size) or b"{}")
            except Exception:
                return self._json(400, {"message": "Invalid JSON body."})

            ctx = self._prepare_vault_turn(body)
            if "error" in ctx:
                return self._json(ctx["error"][0], {"message": ctx["error"][1]})

            hits = ctx["hits"]
            scanned_imgs = ctx["scanned_imgs"]
            recent_imgs = ctx["recent_imgs"]
            thinking = ctx["thinking"]

            if ctx["asks_image"] and (recent_imgs or scanned_imgs) and vision is not None and not state.offline:
                img_batch: list[tuple[bytes, str, str]] = list(scanned_imgs[:3])
                for u in recent_imgs[:max(0, 4 - len(img_batch))]:
                    p = Path(u["path"])
                    if p.is_file():
                        img_batch.append((p.read_bytes(), u.get("mime") or "image/jpeg", u.get("filename") or p.name))
                if img_batch:
                    try:
                        ctx_note = ""
                        if hits:
                            ctx_note = "\n\nRelevant indexed document excerpts:\n" + "\n\n".join(
                                f"[{h['book']} — Page {h['page']}]\n{h['snippet']}" for h in hits[:5]
                            )
                        v_prompt = ctx["question"] + ctx_note
                        if ctx["vault_instructions"]:
                            v_prompt = f"Project Instructions:\n{ctx['vault_instructions']}\n\nQuestion:\n{v_prompt}"
                        ans = self._clean_vault_answer(vision.explain_many(img_batch, question=v_prompt))
                        return self._json(200, {
                            "ok": True,
                            "answer": ans,
                            "citations": self._grounded_citations(hits, ans, ctx["selected_book"], ctx["is_summary_intent"]),
                            "images_used": [n for _, _, n in img_batch],
                            "thinking_mode": thinking,
                            "model": "gemma4",
                        })
                    except Exception:
                        pass

            api_key = os.environ.get("SARVAM_API_KEY", "").strip()
            if not api_key or state.offline:
                if hits:
                    summary = "\n\n".join(f"[{h['book']} — Page {h['page']}]\n{h['snippet']}" for h in hits[:5])
                    return self._json(200, {
                        "ok": True,
                        "answer": f"Offline Vault search results:\n\n{summary}",
                        "citations": self._grounded_citations(hits, summary, ctx["selected_book"], True),
                        "thinking_mode": thinking,
                        "model": "offline-fts5",
                    })
                return self._json(503, {"message": "Vault AI chat requires online mode or indexed documents."})

            try:
                voice.ledger.check(0.5)
            except BudgetExceeded as exc:
                return self._json(400, {"message": str(exc)})

            model_used = ctx["model_used"]
            req_body = ctx["req_body"]
            msgs = ctx["msgs"]
            try:
                r = _httpx.post(
                    "https://api.sarvam.ai/v2/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=req_body,
                    timeout=90.0,
                )
                if r.status_code != 200:
                    return self._json(400, {"message": f"Vault AI returned {r.status_code}: {r.text[:200]}"})
                data = r.json()
                usage = data.get("usage") or {}
                if usage:
                    voice.ledger.record(
                        f"LLM ({model_used})",
                        f"{usage.get('prompt_tokens', 0)} in / {usage.get('completion_tokens', 0)} out (vault-{thinking})",
                        llm_cost(model_used, int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)),
                    )
                msg_out = ((data.get("choices") or [{}])[0]).get("message") or {}
                ans = self._clean_vault_answer(msg_out.get("content") or "")
                reasoning_summary = (msg_out.get("reasoning_content") or "").strip()[:1600]

                if not ans:
                    fb_body = {"model": "sarvam-105b-conversations", "messages": msgs, "max_tokens": 4096, "temperature": 0.45}
                    r2 = _httpx.post(
                        "https://api.sarvam.ai/v2/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}"},
                        json=fb_body,
                        timeout=60.0,
                    )
                    if r2.status_code == 200:
                        d2 = r2.json()
                        u2 = d2.get("usage") or {}
                        if u2:
                            voice.ledger.record(
                                "LLM (sarvam-105b-conversations)",
                                f"{u2.get('prompt_tokens', 0)} in / {u2.get('completion_tokens', 0)} out (vault-fallback)",
                                llm_cost("sarvam-105b-conversations", int(u2.get("prompt_tokens") or 0), int(u2.get("completion_tokens") or 0)),
                            )
                        ans = self._clean_vault_answer((((d2.get("choices") or [{}])[0].get("message") or {}).get("content") or ""))
                        model_used = "sarvam-105b-conversations"

                if not ans and hits:
                    ans = "Here are the relevant passages from your Vault documents:\n\n" + "\n\n".join(
                        f"### {h['book']} (p.{h['page']})\n{h['snippet'][:600]}" for h in hits[:4]
                    )

                return self._json(200, {
                    "ok": True,
                    "answer": ans or "No indexed documents matched yet — upload a PDF, DOCX, or image to get started.",
                    "reasoning": reasoning_summary,
                    "citations": self._grounded_citations(hits, ans, ctx["selected_book"], ctx["is_summary_intent"]),
                    "thinking_mode": thinking,
                    "model": model_used,
                })
            except Exception as exc:
                return self._json(400, {"message": f"Vault chat failed: {exc}"})

        def _vault_chat_stream(self, size: int) -> None:
            """Real-time NDJSON streaming Knowledge Vault chat (token-by-token reasoning & Markdown)."""
            import httpx as _httpx
            import time as _time
            from sarvam_voice.ledger import llm_cost
            try:
                body = json.loads(self.rfile.read(size) or b"{}")
            except Exception:
                return self._json(400, {"message": "Invalid JSON body."})

            ctx = self._prepare_vault_turn(body)
            if "error" in ctx:
                return self._json(ctx["error"][0], {"message": ctx["error"][1]})

            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

            hits = ctx["hits"]
            scanned_imgs = ctx["scanned_imgs"]
            recent_imgs = ctx["recent_imgs"]
            thinking = ctx["thinking"]

            try:
                # 1. Multimodal Vision path (Gemma 4)
                if ctx["asks_image"] and (recent_imgs or scanned_imgs) and vision is not None and not state.offline:
                    img_batch: list[tuple[bytes, str, str]] = list(scanned_imgs[:3])
                    for u in recent_imgs[:max(0, 4 - len(img_batch))]:
                        p = Path(u["path"])
                        if p.is_file():
                            img_batch.append((p.read_bytes(), u.get("mime") or "image/jpeg", u.get("filename") or p.name))
                    if img_batch:
                        try:
                            self._line({"type": "status", "text": "Inspecting image with Gemma 4 Vision…"})
                            ctx_note = ""
                            if hits:
                                ctx_note = "\n\nRelevant indexed document excerpts:\n" + "\n\n".join(
                                    f"[{h['book']} — Page {h['page']}]\n{h['snippet']}" for h in hits[:5]
                                )
                            v_prompt = ctx["question"] + ctx_note
                            if ctx["vault_instructions"]:
                                v_prompt = f"Project Instructions:\n{ctx['vault_instructions']}\n\nQuestion:\n{v_prompt}"
                            ans = self._clean_vault_answer(vision.explain_many(img_batch, question=v_prompt))
                            self._line({"type": "delta", "text": ans})
                            self._line({
                                "type": "done",
                                "answer": ans,
                                "reasoning": "",
                                "citations": self._grounded_citations(hits, ans, ctx["selected_book"], ctx["is_summary_intent"]),
                                "images_used": [n for _, _, n in img_batch],
                                "thinking_mode": thinking,
                                "model": "gemma4",
                            })
                            return
                        except Exception:
                            pass

                api_key = os.environ.get("SARVAM_API_KEY", "").strip()
                if not api_key or state.offline:
                    if hits:
                        summary = "\n\n".join(f"### {h['book']} (p.{h['page']})\n{h['snippet']}" for h in hits[:5])
                        self._line({"type": "delta", "text": summary})
                        self._line({
                            "type": "done",
                            "answer": summary,
                            "reasoning": "",
                            "citations": self._grounded_citations(hits, summary, ctx["selected_book"], True),
                            "thinking_mode": thinking,
                            "model": "offline-fts5",
                        })
                        return
                    self._line({"type": "error", "message": "Vault AI chat requires online mode or indexed documents."})
                    return

                try:
                    voice.ledger.check(0.5)
                except BudgetExceeded as exc:
                    self._line({"type": "error", "message": str(exc)})
                    return

                model_used = ctx["model_used"]
                req_body = ctx["req_body"]
                msgs = ctx["msgs"]

                def _stream_sarvam(payload: dict) -> tuple[str, str, dict]:
                    acc_c: list[str] = []
                    acc_r: list[str] = []
                    buf_c: list[str] = []
                    buf_r: list[str] = []
                    last_flush = _time.monotonic()
                    usage_out: dict = {}

                    def _flush(force: bool = False):
                        nonlocal last_flush
                        now_m = _time.monotonic()
                        if not force and (now_m - last_flush) < 0.045 and sum(len(x) for x in buf_c) < 24 and sum(len(x) for x in buf_r) < 48:
                            return
                        if buf_r:
                            self._line({"type": "reasoning", "text": "".join(buf_r)})
                            buf_r.clear()
                        if buf_c:
                            self._line({"type": "delta", "text": "".join(buf_c)})
                            buf_c.clear()
                        last_flush = now_m

                    with _httpx.stream(
                        "POST",
                        "https://api.sarvam.ai/v2/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}"},
                        json={**payload, "stream": True},
                        timeout=95.0,
                    ) as resp:
                        if resp.status_code != 200:
                            err_txt = resp.read().decode("utf-8", errors="ignore")[:220]
                            raise RuntimeError(f"Vault AI returned {resp.status_code}: {err_txt}")
                        for raw_line in resp.iter_lines():
                            ln = (raw_line or "").strip()
                            if not ln or not ln.startswith("data:"):
                                continue
                            data_str = ln[5:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data_str)
                            except Exception:
                                continue
                            if chunk.get("usage"):
                                usage_out = chunk["usage"]
                            choices = chunk.get("choices") or []
                            if not choices:
                                continue
                            delta = choices[0].get("delta") or {}
                            rc = delta.get("reasoning_content")
                            if rc:
                                acc_r.append(rc)
                                if sum(len(x) for x in acc_r) <= 2200:
                                    buf_r.append(rc)
                            cc = delta.get("content")
                            if cc:
                                acc_c.append(cc)
                                buf_c.append(cc)
                            _flush(False)
                    _flush(True)
                    return "".join(acc_c), "".join(acc_r), usage_out

                self._line({"type": "status", "text": "Deep Thinking…" if thinking == "deep" else ("Thinking…" if thinking == "balanced" else "Writing…")})
                raw_ans, raw_reason, usage = _stream_sarvam(req_body)

                in_est = sum(len(str(m.get("content") or "")) for m in msgs) // 4
                out_est = max(1, (len(raw_ans) + len(raw_reason)) // 4)
                p_tok = int(usage.get("prompt_tokens") or in_est)
                c_tok = int(usage.get("completion_tokens") or out_est)
                voice.ledger.record(
                    f"LLM ({model_used})",
                    f"{p_tok} in / {c_tok} out (vault-{thinking}-stream)",
                    llm_cost(model_used, p_tok, c_tok),
                )

                ans = self._clean_vault_answer(raw_ans)
                if not ans:
                    self._line({"type": "status", "text": "Synthesizing answer…"})
                    fb_ans, _, u2 = _stream_sarvam({
                        "model": "sarvam-105b-conversations",
                        "messages": msgs,
                        "max_tokens": 4096,
                        "temperature": 0.45,
                    })
                    model_used = "sarvam-105b-conversations"
                    p2 = int(u2.get("prompt_tokens") or in_est)
                    c2 = int(u2.get("completion_tokens") or max(1, len(fb_ans) // 4))
                    voice.ledger.record(
                        "LLM (sarvam-105b-conversations)",
                        f"{p2} in / {c2} out (vault-fallback-stream)",
                        llm_cost("sarvam-105b-conversations", p2, c2),
                    )
                    ans = self._clean_vault_answer(fb_ans)

                if not ans and hits:
                    ans = "Here are the relevant passages from your Vault documents:\n\n" + "\n\n".join(
                        f"### {h['book']} (p.{h['page']})\n{h['snippet'][:600]}" for h in hits[:4]
                    )
                    self._line({"type": "delta", "text": ans})

                final_ans = ans or "No indexed documents matched yet — upload a PDF, DOCX, or image to get started."
                self._line({
                    "type": "done",
                    "answer": final_ans,
                    "reasoning": raw_reason.strip()[:1600],
                    "citations": self._grounded_citations(hits, final_ans, ctx["selected_book"], ctx["is_summary_intent"]),
                    "thinking_mode": thinking,
                    "model": model_used,
                })
            except Exception as exc:
                self._line({"type": "error", "message": f"Vault chat failed: {exc}"})

        def _translate(self, size: int) -> None:
            """Translate short text using Sarvam Translate API."""
            if state.offline or translator is None:
                return self._json(503, {"message": "Translate requires online mode."})
            try:
                body = json.loads(self.rfile.read(size) or b"{}")
                out = translator.translate(
                    body.get("text", ""),
                    body.get("target_language") or body.get("target_language_code") or "",
                    body.get("source_language") or body.get("source_language_code") or "auto",
                )
                return self._json(200, out)
            except (TranslateError, BudgetExceeded, ValueError) as exc:
                return self._json(400, {"message": str(exc)})

        def _voice_note(self, size: int) -> None:
            """A draft in the person's own voice, in the language they chose."""
            if own_voice is None or state.offline:
                return self._json(503, {"message": "Voice notes need online mode."})
            if not 0 < size <= MAX_BODY:
                return self._json(413, {"message": "That recording is too long."})
            try:
                body = json.loads(self.rfile.read(size))
                if body.get("consent") is not True:
                    return self._json(400, {"message": "Please confirm that this is your own voice."})
                text, language = str(body.get("text") or "").strip(), str(body.get("language") or "")
                sample = base64.b64decode(body.get("sample") or "")
                if translator is not None and spoken_language(text, language) != language:
                    text = translator.translate(text[:1000], language)["translated_text"]
                note = own_voice.say(text, sample, language)
            except (SpeechError, TranslateError, BudgetExceeded) as exc:
                return self._json(400, {"message": str(exc)})
            except (ValueError, KeyError):
                return self._json(400, {"message": "That recording could not be read."})
            audit_log.record(event_type="voice_note", action=f"Own-voice note, {len(text)} chars ({language})",
                             decision="USER_CONSENTED", domain="voice")
            return self._json(200, {"ok": True, "text": text, "seconds": note["seconds"],
                                    "mp3": base64.b64encode(note["audio"]).decode()})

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
                    or suffix in (".pdf", ".docx", ".txt", ".md", ".markdown", ".rst", ".csv", ".json", ".html", ".htm")
                    or mime in (
                        "application/pdf", "application/x-pdf", "text/plain", "text/markdown", "text/csv",
                        "text/html", "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    )):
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

        def _run_shell(self, size: int) -> None:
            """Direct native OS shell execution for Terminal `!` mode (`!ls`, `!git status`, etc.).
            When PUBLIC_SANDBOX=1 is enabled (for public sharing), strictly sandboxes commands
            into an isolated workspace directory with a safe read-only/workspace allowlist!"""
            try:
                body = json.loads(self.rfile.read(size) or b"{}")
            except Exception:
                return self._json(400, {"message": "Invalid JSON body."})
            cmd = (body.get("command") or body.get("cmd") or "").strip()[:1000]
            confirmed = bool(body.get("confirmed", False))
            if not cmd:
                return self._json(400, {"message": "Command is empty."})
            # Strip leading '!' if passed verbatim
            if cmd.startswith("!"):
                cmd = cmd[1:].strip()
            if not cmd:
                return self._json(400, {"message": "Command is empty."})

            public_sandbox = os.environ.get("PUBLIC_SANDBOX", "0").strip().lower() in ("1", "true", "yes")
            host_os = "macOS" if sys.platform == "darwin" else ("Windows" if sys.platform == "win32" else platform.system())

            if public_sandbox:
                import shlex as _shlex
                data_root = data_dir or Path(os.environ.get("SASAYAKU_DATA_DIR") or (ROOT / "work" / "public-data"))
                sandbox_dir = (data_root / "sandbox").resolve()
                sandbox_dir.mkdir(parents=True, exist_ok=True)
                # Reject shell chaining, pipes, redirections, subshells, env dumps, or path traversal
                if re.search(r"[;|&><`$()\r\n]|\.\.|~|/[a-zA-Z]|[A-Za-z]:\\", cmd):
                    return self._json(200, {
                        "ok": False, "command": cmd, "stdout": "",
                        "stderr": "Public sandbox: shell chaining, pipes, redirections, and host paths outside the sandbox are disabled.",
                        "exit_code": 126, "cwd": str(sandbox_dir), "os": f"{host_os} Sandbox", "ms": 0,
                    })
                try:
                    parts = _shlex.split(cmd)
                except ValueError:
                    parts = cmd.split()
                prog = (parts[0] if parts else "").lower()
                safe_progs = {"pwd", "ls", "dir", "echo", "date", "whoami", "uname", "cat", "head", "wc", "mkdir", "touch", "python", "python3"}
                if prog not in safe_progs:
                    return self._json(200, {
                        "ok": False, "command": cmd, "stdout": "",
                        "stderr": "Public sandbox: only safe workspace commands (pwd, ls, echo, date, uname, python3 --version, mkdir, touch, cat, head, wc) are allowed.",
                        "exit_code": 126, "cwd": str(sandbox_dir), "os": f"{host_os} Sandbox", "ms": 0,
                    })
                if prog in ("python", "python3") and parts[1:] not in (["--version"], ["-V"]):
                    return self._json(200, {
                        "ok": False, "command": cmd, "stdout": "",
                        "stderr": "Public sandbox: python only permits '--version' here (use OVAT assistant for code!).",
                        "exit_code": 126, "cwd": str(sandbox_dir), "os": f"{host_os} Sandbox", "ms": 0,
                    })
                cwd = sandbox_dir
                # Execute Python-native portable handlers for ls/pwd/echo/date/cat/mkdir/touch so Windows & macOS behave identically!
                t0 = time.monotonic()
                out_s, err_s, rc_s = "", "", 0
                try:
                    if prog == "pwd":
                        out_s = str(sandbox_dir)
                    elif prog in ("ls", "dir"):
                        entries = sorted(p.name + ("/" if p.is_dir() else "") for p in sandbox_dir.iterdir())
                        out_s = "\n".join(entries) if entries else "(sandbox workspace is empty)"
                    elif prog == "echo":
                        out_s = " ".join(parts[1:])
                    elif prog == "date":
                        from sarvam_voice.tasks import now as _now
                        out_s = _now().strftime("%Y-%m-%d %H:%M:%S IST")
                    elif prog == "whoami":
                        out_s = "sasayaku-sandbox"
                    elif prog == "uname":
                        out_s = f"{platform.system()} {platform.machine()} (Sasayaku Public Sandbox)"
                    elif prog in ("python", "python3"):
                        out_s = f"Python {platform.python_version()}"
                    elif prog == "mkdir" and len(parts) == 2 and re.fullmatch(r"[A-Za-z0-9._-]{1,48}", parts[1]):
                        (sandbox_dir / parts[1]).mkdir(exist_ok=True)
                        out_s = f"Created directory {parts[1]}/"
                    elif prog == "touch" and len(parts) == 2 and re.fullmatch(r"[A-Za-z0-9._-]{1,48}", parts[1]):
                        (sandbox_dir / parts[1]).touch()
                        out_s = f"Touched {parts[1]}"
                    elif prog in ("cat", "head", "wc") and len(parts) == 2 and re.fullmatch(r"[A-Za-z0-9._-]{1,48}", parts[1]):
                        fp = (sandbox_dir / parts[1]).resolve()
                        if fp.parent != sandbox_dir or not fp.is_file():
                            err_s, rc_s = f"File not found in sandbox: {parts[1]}", 1
                        else:
                            txt = fp.read_text("utf-8", errors="replace")[:8000]
                            if prog == "head":
                                out_s = "\n".join(txt.splitlines()[:20])
                            elif prog == "wc":
                                out_s = f"{len(txt.splitlines())} lines, {len(txt.split())} words, {len(txt)} chars"
                            else:
                                out_s = txt
                    else:
                        err_s, rc_s = "Public sandbox: specify a simple filename inside the sandbox.", 1
                except Exception as exc:
                    err_s, rc_s = str(exc), 1
                dt_ms = round((time.monotonic() - t0) * 1000)
                return self._json(200, {
                    "ok": rc_s == 0, "command": cmd, "stdout": out_s, "stderr": err_s,
                    "exit_code": rc_s, "cwd": str(sandbox_dir), "os": f"{host_os} Sandbox", "ms": dt_ms,
                })

            dangerous_re = re.compile(
                r"(?:^|\s|;|&|\|)(?:rm\s+-[a-z]*r[a-z]*f|rm\s+-rf|mkfs\b|dd\s+if=|shutdown\b|reboot\b|halt\b|format\s+[a-z]:|del\s+/s|remove-item\s+.*-recurse.*-force|sudo\s+rm|:\(\)\s*\{)",
                re.I,
            )
            if dangerous_re.search(cmd) and not confirmed:
                audit_log.record(
                    event_type="shell_gate", action=f"!{cmd}",
                    decision="PAUSED_FOR_APPROVAL", domain="shell",
                    risk_probability=0.95, mode="local" if state.offline else "cloud",
                )
                return self._json(200, {
                    "ok": False,
                    "approval_required": True,
                    "command": cmd,
                    "message": "Destructive shell command paused for confirmation.",
                })

            raw_cwd = str(body.get("cwd") or "").strip()
            cwd = ROOT
            if raw_cwd:
                try:
                    cand = Path(raw_cwd).expanduser().resolve()
                    if cand.is_dir():
                        cwd = cand
                except Exception:
                    pass

            # Strip secrets from shell child env
            clean_env = {
                k: v for k, v in os.environ.items()
                if not any(s in k.upper() for s in ("SARVAM_API_KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL"))
            }
            t0 = time.monotonic()
            try:
                if sys.platform == "win32":
                    argv = ["powershell", "-NoProfile", "-Command", cmd]
                elif sys.platform == "darwin" and Path("/bin/zsh").exists():
                    argv = ["/bin/zsh", "-lc", cmd]
                else:
                    argv = ["/bin/bash", "-lc", cmd]
                proc = subprocess.run(
                    argv, cwd=str(cwd), env=clean_env,
                    capture_output=True, text=True, timeout=15.0,
                )
                dt_ms = round((time.monotonic() - t0) * 1000)
                stdout = (proc.stdout or "")[:12000]
                stderr = (proc.stderr or "")[:4000]
                audit_log.record(
                    event_type="shell_exec", action=f"!{cmd}",
                    decision="EXECUTED", domain="shell",
                    detail=f"exit={proc.returncode} ({dt_ms}ms)",
                    mode="local" if state.offline else "cloud",
                )
                return self._json(200, {
                    "ok": proc.returncode == 0,
                    "command": cmd,
                    "stdout": stdout,
                    "stderr": stderr,
                    "exit_code": proc.returncode,
                    "cwd": str(cwd),
                    "os": host_os,
                    "ms": dt_ms,
                })
            except subprocess.TimeoutExpired:
                return self._json(200, {
                    "ok": False, "command": cmd, "stdout": "",
                    "stderr": "Command timed out after 15s.", "exit_code": 124,
                    "cwd": str(cwd), "os": host_os,
                })
            except Exception as exc:
                return self._json(400, {"ok": False, "message": str(exc)})

        def _skydive_loop(self, size: int) -> None:
            """Skydive 3-Tier Ultra-Fast Voice Computer-Use Engine (macOS, Windows, Android).
            - Single-flight lock + 3.5s echo/duplicate suppression (ZERO looping or overlap!)
            - Tier 0 (<50ms): Smart OS/Browser/URL/Overlay-Color/Dictate/Android fast-paths
            - Tier 1 (~400ms): Native Set-of-Mark direct click/tap (AXUI/Vision/UIA/Android UIAutomator)
            - Tier 2 (~680ms): Sarvam Token Factory Qwen 3.8 VL (`reasoning_effort: none`, fallback `gemma4`)
              + Sarvam Prism System-1 completion guard (`check_skydive_done`)
            - Smart 200 WPM write-on typing engine (native CGEvent/SendInput Unicode)
            - Brief `tap` ripple for clicks vs OpenAI-Skydive `callout` write-on bubble for drawing/teaching
            - Respects `X-Mute-TTS: 1` for instant silent action mode (0ms voice delay)."""
            import re as _re
            import time as _time
            import httpx as _httpx

            ctype = (self.headers.get("Content-Type") or "").lower()
            muted_hdr = (self.headers.get("X-Mute-TTS") or "").strip() == "1"
            target_hdr = (self.headers.get("X-Skydive-Target") or "").strip().lower()
            raw_body = self.rfile.read(size) if size else b""
            heard_lang = None
            speak_reply = False
            goal = ""
            mode_kind = "auto"
            target = target_hdr if target_hdr in ("desktop", "android") else "desktop"
            max_steps = 16
            speed = desktop_mcp.get_mouse_speed()
            confirmed = False
            style_now = desktop_mcp.get_overlay_style()
            overlay_color = style_now["color"]
            overlay_bg = style_now["bg_color"]
            overlay_text = style_now["text_color"]
            is_audio_req = "audio/" in ctype

            if is_audio_req:
                speak_reply = not muted_hdr
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    heard = voice.speech.transcribe(raw_body)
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
                if str(body.get("target") or "").strip().lower() in ("desktop", "android"):
                    target = str(body.get("target")).strip().lower()
                max_steps = max(1, min(25, int(body.get("max_steps", 16))))
                speed = desktop_mcp.set_mouse_speed(str(body.get("speed") or desktop_mcp.get_mouse_speed()))
                confirmed = bool(body.get("confirmed", False))
                speak_reply = (not muted_hdr) and bool(body.get("speak", False))
                overlay_color = str(body.get("overlay_color") or overlay_color)[:32]
                overlay_bg = str(body.get("overlay_bg") or overlay_bg)[:32]
                overlay_text = str(body.get("overlay_text") or overlay_text)[:32]
                stream_started = False

            def _ensure_stream():
                nonlocal stream_started
                if not stream_started:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    stream_started = True

            def _clean_speech(text: str) -> str:
                s = (text or "").strip()
                # Strip markdown & any accidental prompt/step/debug prefixes
                s = _re.sub(r"[*_`#]+", "", s)
                s = _re.sub(r",?\s*(?:highlighted\s+)?(?:by|at|on|in|with)\s+badge\s*\[?\d+\]?", "", s, flags=_re.I)
                s = _re.sub(r"\bbadge\s*\[?\d+\]?", "", s, flags=_re.I)
                s = _re.sub(r"^(?:in\s+)?skydive\s*(?:step\s*\d+)?[:.\-\s]*", "", s, flags=_re.I)
                s = _re.sub(r"^done\s+with\s+", "Done — ", s, flags=_re.I)
                s = _re.sub(r"\s+", " ", s).strip()
                if len(s) > 600:
                    cut = s[:600]
                    for sep in (". ", "! ", "? ", "। "):
                        idx = cut.rfind(sep)
                        if idx > 80:
                            s = cut[:idx + 1]
                            break
                    else:
                        s = cut.rstrip() + "."
                return s

            def _speak_summary(text: str) -> None:
                clean = _clean_speech(text)
                if len(clean) > 460:
                    clean = clean[:457].rstrip() + "..."
                last_skydive["reply"] = clean.lower()
                last_skydive["ended_at"] = _time.monotonic()
                if not speak_reply or not clean or desktop_mcp.is_stopped():
                    return
                try:
                    if state.offline:
                        self._line({"type": "audio_local", "text": clean, "language": heard_lang or "en-IN"})
                        return
                    spoken = voice.speech.speak(clean, heard_lang)
                    wav_b = spoken.get("audio")
                    if wav_b:
                        self._line({"type": "audio", "wav": base64.b64encode(wav_b).decode("ascii")})
                        return
                except Exception:
                    pass
                # Never stay silent when unmuted: fall back cleanly to browser TTS if cloud TTS fails
                try:
                    self._line({"type": "audio_local", "text": clean, "language": heard_lang or "en-IN"})
                except Exception:
                    pass

            def _fast_vlm_plan(img_jpg: bytes, prompt_text: str, max_tok: int = 1024, deep: bool = True) -> str:
                """Thinking-first Token Factory `/v2/chat/completions` computer-use planner:
                - Default (`deep=True`): Qwen 3.8 VL (`reasoning_effort: low`) so it ALWAYS thinks
                  visually before clicking/typing (no mindless clicks!) with fast fallbacks."""
                api_key = os.environ.get("SARVAM_API_KEY", "").strip()
                if api_key and not state.offline:
                    from sarvam_voice.ledger import llm_cost
                    voice.ledger.check(0.5)
                    b64_img = base64.b64encode(img_jpg).decode("ascii")
                    headers = {"api-subscription-key": api_key, "Content-Type": "application/json"}
                    chain = (
                        (("qwen38-27b", {"reasoning_effort": "low"}), ("qwen38-27b", {"reasoning_effort": "none"}), ("gemma4", {}))
                        if deep else
                        (("qwen38-27b", {"reasoning_effort": "none"}), ("qwen38-27b", {"reasoning_effort": "low"}), ("gemma4", {}))
                    )
                    for model_id, extra in chain:
                        try:
                            payload = {
                                "model": model_id,
                                "temperature": 0.05,
                                "max_tokens": max_tok,
                                **extra,
                                "messages": [{
                                    "role": "user",
                                    "content": [
                                        {"type": "text", "text": prompt_text},
                                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                                    ],
                                }],
                            }
                            r = _httpx.post("https://api.sarvam.ai/v2/chat/completions", headers=headers, json=payload, timeout=22.0)
                            if r.status_code == 200:
                                used = r.json().get("usage") or {}
                                sent, got = int(used.get("prompt_tokens") or 0), int(used.get("completion_tokens") or 0)
                                voice.ledger.record(f"LLM ({model_id})", f"{sent} in / {got} out (skydive)",
                                                    llm_cost(model_id, sent, got))
                                msg = r.json()["choices"][0]["message"]
                                out_txt = (msg.get("content") or "").strip()
                                if out_txt:
                                    return out_txt
                        except Exception:
                            continue
                if vision is not None:
                    return vision.explain(img_jpg, question=prompt_text, mime="image/jpeg", citation="Skydive")
                return ""

            low_goal = _re.sub(r"[.!?।]+$", "", goal.strip()).strip().lower()
            _ensure_stream()

            # Tight echo & duplicate-transcript guard (blocks speaker bleed, NEVER drops real Turn 2 follow-ups!)
            now_mono = _time.monotonic()
            if is_audio_req and not confirmed:
                if low_goal == last_skydive["goal"] and (now_mono - last_skydive["at"]) < 2.4:
                    self._line({"type": "silence"})
                    return
                if last_skydive["reply"] and (now_mono - last_skydive["ended_at"]) < 2.2:
                    g_toks = set(_re.findall(r"[a-z0-9]+", low_goal))
                    r_toks = set(_re.findall(r"[a-z0-9]+", last_skydive["reply"]))
                    if g_toks and r_toks and (len(g_toks & r_toks) / max(1, len(g_toks))) >= 0.85:
                        self._line({"type": "silence"})
                        return
                if _re.fullmatch(r"(?:done|okay|ok|uh|um|hmm|ah|oh|all set)", low_goal):
                    if (now_mono - last_skydive["ended_at"]) < 2.5:
                        self._line({"type": "silence"})
                        return

            def _remember_turn(summary_txt: str, app_name: str = "", tab_hint: str = "") -> None:
                skydive_memory.append({
                    "goal": goal[:180],
                    "target": target,
                    "app": app_name[:40],
                    "tab": tab_hint[:90],
                    "summary": _clean_speech(summary_txt)[:160],
                    "at": _time.time(),
                })
                if len(skydive_memory) > 8:
                    del skydive_memory[:-8]

            # Auto-switch target if user explicitly says "on my phone / on android"
            if _re.search(r"\b(on my phone|on android|android phone|my android)\b", low_goal):
                target = "android"
                low_goal = _re.sub(r"\b(on my phone|on android|android phone|my android)\b", "", low_goal).strip()
            # Only now is it certain which device this is about.
            if target == "android" and not _phone_is_mine():
                self._line({"type": "error", "message": "Connect your Android phone first (tap Connect Device)."})
                return
            if target == "desktop" and shared and not DESKTOP.take(me, 90):
                self._line({"type": "error", "message":
                            "Someone else is using the shared demo computer. It is free in "
                            f"about {DESKTOP.held_by_other(me)} s."})
                return

            has_action_verb = bool(_re.search(
                r"\b(scroll|click|tap|open|type|write|search|run|switch|go to|navigate|press|create|close|delete|edit|paste|copy)\b",
                low_goal,
            ))
            starts_pure_locate = bool(_re.match(
                r"^(?:please\s+)?(?:where(?:'s| is| are)|show me(?: where)?|point (?:to|at|out)|circle|highlight|draw (?:on|a box|an arrow)|annotate|locate|guide me|teach me|what(?:'s| is) on(?: the)? screen|can you see)\b",
                low_goal,
            )) and not bool(_re.search(
                r"\b(?:and|then)\s+(?:click|tap|open|type|write|search|run|switch|scroll|press|create|close|paste)\b",
                low_goal,
            ))
            teach_only = mode_kind == "teach" or starts_pure_locate or (
                bool(_re.search(
                    r"\b(where(?:'s| is| are)|show me(?: where)?|point (?:to|at|out)|circle|highlight|draw (?:on|a box|an arrow)|annotate|locate|guide me|teach me|what(?:'s| is) on(?: the)? screen|can you see)\b",
                    low_goal,
                )) and not has_action_verb
            )

            # Single-flight lock: cleanly abort any prior Skydive turn before starting!
            if target == "desktop" or not shared:   # a phone run ends nobody else's
                desktop_mcp.request_stop()
            with skydive_lock:
                if target == "desktop" and shared:
                    # The wait may have been long: is it still this person's?
                    if not DESKTOP.take(me, 90):
                        self._line({"type": "error", "message": "Someone else is using the shared demo computer now."})
                        return
                    self.drives = True
                desktop_mcp.clear_stop()
                last_skydive["goal"] = low_goal
                last_skydive["at"] = _time.monotonic()

                mod_key = "cmd" if desktop_mcp.IS_MAC else "ctrl"
                known_apps = set(desktop_mcp.MAC_APP_ALIASES.keys()) if desktop_mcp.IS_MAC else set(desktop_mcp.WIN_APP_ALIASES.keys())

                # 0A. Voice Overlay Style Customization ("make the text box green", "white background black text")
                color_map = {
                    "green": ("#4ade80", "#0b1220"),
                    "lime": ("#4ade80", "#0b1220"),
                    "mint": ("#34d399", "#0b1220"),
                    "white": ("#ffffff", "#0b1220"),
                    "light": ("#ffffff", "#0b1220"),
                    "black": ("#111827", "#f8fafc"),
                    "dark": ("#111827", "#f8fafc"),
                    "blue": ("#2563eb", "#ffffff"),
                    "intel": ("#0071c5", "#ffffff"),
                    "red": ("#ef4444", "#ffffff"),
                    "crimson": ("#dc2626", "#ffffff"),
                    "yellow": ("#facc15", "#0b1220"),
                    "amber": ("#f59e0b", "#0b1220"),
                    "orange": ("#f97316", "#ffffff"),
                    "purple": ("#9333ea", "#ffffff"),
                    "pink": ("#ec4899", "#ffffff"),
                }
                if _re.search(r"\b(text box|bubble|overlay|words|background|text color|callout)\b", low_goal):
                    found_bg, found_fg = None, None
                    for cname, (bg_hex, fg_hex) in color_map.items():
                        if _re.search(rf"\b{cname}\b", low_goal):
                            if _re.search(rf"\b{cname}\s+text\b(?!\s+box\b)|\btext\s+color\s+(?:to\s+)?{cname}\b", low_goal):
                                found_fg = bg_hex
                            elif not found_bg:
                                found_bg, found_fg = bg_hex, fg_hex
                    if found_bg or found_fg:
                        st = desktop_mcp.set_overlay_style(bg_color=found_bg, text_color=found_fg)
                        overlay_bg, overlay_text = st["bg_color"], st["text_color"]
                        # Pure style-change command (no other action/highlight requested) -> reply immediately!
                        if _re.search(r"\b(change|make|set|turn|switch)\b", low_goal) and not _re.search(r"\b(scroll|highlight|point|click|open|search|paragraph|heading)\b", low_goal):
                            ann = desktop_mcp.add_annotation(
                                x=500, y=280,
                                label="On-screen notes updated. Hover over any note to keep it pinned.",
                                shape="bubble", color=st["color"], bg_color=st["bg_color"],
                                text_color=st["text_color"], ttl=5.5,
                            )
                            summary = "Updated the on-screen text style."
                            self._line({"type": "start", "goal": goal, "mode": "teach", "target": target, "speed": speed, "max_steps": 1})
                            self._line({"type": "executed", "step": 1, "action": "overlay_style", "result": summary, "annotation": ann})
                            self._line({"type": "done", "step": 1, "summary": summary, "annotation": ann})
                            _remember_turn(summary)
                            _speak_summary(summary)
                            return

                # 0B. Sarvam Dictate Fast-Path ("dictate ...", or mode == "dictate")
                if mode_kind == "dictate" or low_goal.startswith("dictate "):
                    self._line({"type": "start", "goal": goal, "mode": "dictate", "target": target, "speed": speed, "max_steps": 1})
                    dict_text = ""
                    if is_audio_req and prism is not None and not state.offline:
                        dict_text = prism.dictate(raw_body, language_code=heard_lang or "unknown")
                        dict_text = _re.sub(r"^dictate[\s,:-]+", "", dict_text, flags=_re.I).strip()
                    if not dict_text:
                        dict_text = _re.sub(r"^dictate[\s,:-]+", "", goal, flags=_re.I).strip()
                    if dict_text:
                        res = android_mcp.android_type(dict_text) if target == "android" else desktop_mcp.desktop_type_and_shortcut(text=dict_text, press_enter=False, confirmed=True)
                        summary = "Dictated your text."
                        self._line({"type": "executed", "step": 1, "action": "dictate", "result": res})
                        self._line({"type": "done", "step": 1, "summary": summary})
                        _remember_turn(summary)
                        _speak_summary(summary)
                        return

                # 0C. Smart Typing Test / On-Screen Passage Typing (200 WPM, high accuracy, fixes Monkeytype!)
                is_typing_test = bool(_re.search(
                    r"\b(monkeytype|typing test|type the words|type the text|type the passage|type what(?:'s| is) on screen|start typing test|do the typing)\b",
                    low_goal,
                ))
                if is_typing_test and target == "desktop":
                    self._line({"type": "start", "goal": goal, "mode": "act", "target": "desktop", "speed": speed, "max_steps": 1})
                    try:
                        # Auto-bring Monkeytype tab to front if it is behind another tab/window!
                        if "monkeytype" in low_goal:
                            desktop_mcp.switch_browser_tab("monkeytype", open_if_missing=False)
                        snap = desktop_mcp.get_system_snapshot(fast=True)
                        self._line({"type": "step", "step": 1, "phase": "observing", "front_app": snap.get("front_app", ""), "front_window": snap.get("front_window", "")})
                        raw_jpg = desktop_mcp.capture_screen_jpeg(max_side=1280, quality=84, with_grid=False, fresh=True)
                        prompt_tp = (
                            "Look closely at this typing test / text area on screen.\n"
                            "Find the active vertical cursor caret or highlighted current word.\n"
                            "Output ONLY the exact UNTYPED words starting from the active cursor onward "
                            "(about 18 to 32 words), separated by single spaces, matching exact capitalization and punctuation shown.\n"
                            "CRITICAL: Do NOT include words already typed to the left of the cursor. "
                            "Do NOT output quotes, labels, timers, menus, or explanations — ONLY the exact characters to type next."
                        )
                        words = _fast_vlm_plan(raw_jpg, prompt_tp, max_tok=180)
                        words = _re.sub(r"^[\"'`\s]+|[\"'`\s]+$", "", words)
                        words = _re.sub(r"\s+", " ", words).strip()
                        if words:
                            res = desktop_mcp.native_type_text(words + " ", char_delay=0.0045)
                            summary = f"Typed {len(words.split())} words smoothly."
                            self._line({"type": "executed", "step": 1, "action": "type_passage", "result": res})
                            self._line({"type": "done", "step": 1, "summary": summary})
                            _remember_turn(summary, snap.get("front_app", ""), "monkeytype")
                            _speak_summary(summary)
                            return
                    except Exception as exc:
                        self._line({"type": "error", "message": str(exc)})
                        return

                # 0D. Android Fast-Paths + Continuous Multi-Turn Vision Loop (target == "android")
                if target == "android":
                    self._line({"type": "start", "goal": goal, "mode": "teach" if teach_only else "act", "target": "android", "speed": speed, "max_steps": max_steps})
                    try:
                        # Instant Android commands
                        if _re.fullmatch(r"(?:go\s+)?home|home screen", low_goal):
                            res = android_mcp.android_key("home")
                            self._line({"type": "executed", "step": 1, "action": "android_key", "result": res})
                            self._line({"type": "done", "step": 1, "summary": "Went to the home screen."})
                            _remember_turn("Went home", "Android")
                            _speak_summary("Went to the home screen.")
                            return
                        if _re.fullmatch(r"(?:go\s+)?back", low_goal):
                            res = android_mcp.android_key("back")
                            self._line({"type": "executed", "step": 1, "action": "android_key", "result": res})
                            self._line({"type": "done", "step": 1, "summary": "Went back."})
                            _remember_turn("Went back", "Android")
                            _speak_summary("Went back.")
                            return
                        if _re.fullmatch(r"(?:open\s+)?notifications?", low_goal):
                            res = android_mcp.android_key("notifications")
                            self._line({"type": "executed", "step": 1, "action": "android_key", "result": res})
                            self._line({"type": "done", "step": 1, "summary": "Opened notifications."})
                            _remember_turn("Opened notifications", "Android")
                            _speak_summary("Opened notifications.")
                            return
                        if _re.fullmatch(r"scroll\s+down|swipe\s+up", low_goal):
                            res = android_mcp.android_swipe(500, 760, 500, 260)
                            self._line({"type": "executed", "step": 1, "action": "android_swipe", "result": res})
                            self._line({"type": "done", "step": 1, "summary": "Scrolled down."})
                            _remember_turn("Scrolled down", "Android")
                            _speak_summary("Scrolled down.")
                            return
                        if _re.fullmatch(r"scroll\s+up|swipe\s+down", low_goal):
                            res = android_mcp.android_swipe(500, 260, 500, 760)
                            self._line({"type": "executed", "step": 1, "action": "android_swipe", "result": res})
                            self._line({"type": "done", "step": 1, "summary": "Scrolled up."})
                            _remember_turn("Scrolled up", "Android")
                            _speak_summary("Scrolled up.")
                            return
                        m_aurl = _re.fullmatch(r"(?:open|go to|visit)\s+(?:https?://)?([a-z0-9-]+(?:\.[a-z0-9-]+)+(?:/\S*)?)", low_goal)
                        if m_aurl:
                            res = android_mcp.android_open_url(m_aurl.group(1).strip())
                            self._line({"type": "executed", "step": 1, "action": "android_url", "result": res})
                            self._line({"type": "done", "step": 1, "summary": res})
                            _remember_turn(res, "Android")
                            _speak_summary(res)
                            return
                        m_aopen = _re.fullmatch(r"(?:please\s+)?(?:open|launch)\s+(?:the\s+)?([a-z0-9 ._-]{2,26})", low_goal)
                        if m_aopen:
                            res = android_mcp.android_open_app(m_aopen.group(1).strip())
                            self._line({"type": "executed", "step": 1, "action": "android_open", "result": res})
                            self._line({"type": "done", "step": 1, "summary": res})
                            _remember_turn(res, "Android")
                            _speak_summary(res)
                            return
                        m_atap = _re.fullmatch(r"(?:please\s+)?(?:tap|click|press|select)\s+(?:on\s+)?(?:the\s+)?(.{2,40})", low_goal)
                        if m_atap and not teach_only:
                            els = android_mcp.android_extract_elements()
                            hit = android_mcp.android_find_element(els, m_atap.group(1).strip())
                            if hit:
                                ann = {"x": hit["x"], "y": hit["y"], "label": hit["text"], "shape": "tap", "ttl": 0.38}
                                self._line({"type": "plan", "step": 1, "action": "tap", "annotation": ann})
                                res = android_mcp.android_tap(hit["x"], hit["y"])
                                self._line({"type": "executed", "step": 1, "action": "tap", "result": res, "annotation": ann})
                                summary = f"Tapped {hit['text']}."
                                self._line({"type": "done", "step": 1, "summary": summary})
                                _remember_turn(summary, "Android")
                                _speak_summary(summary)
                                return

                        # Android strict single-action loop: capture -> think -> 1 action -> capture -> verify
                        a_mem = "\n".join(f"- User: {m['goal']} -> {m['summary']}" for m in skydive_memory[-4:] if m["target"] == "android") or "(first turn)"
                        a_hist: list[str] = []
                        a_repeat: dict[str, int] = {}
                        prev_a_jpg: bytes | None = None
                        for step in range(1, max_steps + 1):
                            if desktop_mcp.is_stopped():
                                self._line({"type": "stopped", "step": step, "message": "Skydive stopped."})
                                return
                            self._line({"type": "step", "step": step, "phase": "observing", "front_app": "Android", "front_window": ""})
                            raw_jpg = android_mcp.android_capture_jpeg(max_side=960, quality=72)
                            if prev_a_jpg is not None and desktop_mcp.frame_diff_score(prev_a_jpg, raw_jpg) < 0.006:
                                a_hist.append("Notice: screen did not change visually after the previous action — tap the exact target element or try another approach.")
                            prev_a_jpg = raw_jpg
                            els = android_mcp.android_extract_elements()
                            by_id = {e["id"]: e for e in els}
                            som_jpg = desktop_mcp.annotate_som_jpeg(raw_jpg, els, quality=72) if els else raw_jpg
                            el_table = "\n".join(f"[{e['id']}] {e['role']}: {e['text']} ({e['x']},{e['y']})" for e in els[:45]) or "(no UI nodes)"
                            prompt_a = (
                                f"You are Sasayaku Skydive controlling an Android phone.\n"
                                f"Goal: {goal}\n"
                                f"Recent turns:\n{a_mem}\n"
                                f"Completed steps this turn:\n" + ("\n".join(a_hist[-6:]) or "(none)") + "\n"
                                f"Android UI badges:\n{el_table}\n\n"
                                f"STRICT SINGLE-ACTION PROTOCOL:\n"
                                f"- Return ONLY ONE atomic action per turn. After it executes, you will IMMEDIATELY get a fresh screenshot to verify what happened before deciding the next step.\n"
                                f"- NEVER return 'done' until you VISUALLY VERIFY on the current screenshot that the goal is completely finished!\n"
                                f"- Return ONLY compact JSON (no markdown): {{\"thought\":\"...\",\"action\":\"tap_id\",\"id\":5,\"label\":\"Search\"}}\n"
                                f"  Or when visually verified complete: {{\"thought\":\"...\",\"action\":\"done\",\"summary\":\"One natural sentence.\"}}\n"
                                f"Actions: open_app(app), open_url(url), tap_id(id), tap(x,y,label), long_press(x,y), swipe(x1,y1,x2,y2), clear_field(), type(text,press_enter), key(home|back|recents|enter), done(summary)."
                            )
                            ans = _fast_vlm_plan(som_jpg, prompt_a)
                            sb, eb = ans.find("{"), ans.rfind("}")
                            if sb < 0 or eb <= sb:
                                self._line({"type": "done", "step": step, "summary": "Done."})
                                _remember_turn("Done.", "Android")
                                return
                            plan = json.loads(ans[sb:eb + 1], strict=False)
                            plan_sum = _clean_speech(str(plan.get("summary") or ""))
                            subs = plan.get("actions") if isinstance(plan.get("actions"), list) and plan.get("actions") else [plan]
                            # Strictly execute ONLY ONE atomic action per screenshot cycle!
                            sub = subs[0] if isinstance(subs[0], dict) else None
                            if not sub:
                                continue
                            act = str(sub.get("action") or "done").lower()
                            if act == "done":
                                if step == 1 and not a_hist and has_action_verb:
                                    a_hist.append("Notice: you returned 'done' without performing any action yet. Perform the first action now.")
                                    continue
                                s = _clean_speech(str(sub.get("summary") or plan_sum)) or "All set."
                                self._line({"type": "done", "step": step, "summary": s})
                                _remember_turn(s, "Android")
                                _speak_summary(s)
                                return
                            if sub.get("id") is not None:
                                h = by_id.get(int(sub["id"]))
                                if h:
                                    sub["x"], sub["y"] = h["x"], h["y"]
                                    sub.setdefault("label", h["text"])
                            if act == "tap_id":
                                act = "tap"
                            lbl = str(sub.get("label") or sub.get("app") or sub.get("text") or act)
                            sig = f"android:{act}:{lbl.lower()}"
                            a_repeat[sig] = a_repeat.get(sig, 0) + 1
                            if a_repeat[sig] >= 3 and act not in ("swipe", "type"):
                                a_hist.append(f"Notice: already repeated {act}({lbl}) multiple times — try a different element or approach.")
                                if a_repeat[sig] >= 4:
                                    self._line({"type": "done", "step": step, "summary": plan_sum or "All set."})
                                    _remember_turn(plan_sum or "All set.", "Android")
                                    _speak_summary(plan_sum or "All set.")
                                    return
                            ann = {"x": float(sub["x"]), "y": float(sub["y"]), "label": lbl[:48], "shape": "tap", "ttl": 0.38} if "x" in sub and "y" in sub else None
                            self._line({"type": "plan", "step": step, "action": act, "annotation": ann})
                            if act == "open_app":
                                res = android_mcp.android_open_app(str(sub.get("app") or lbl))
                            elif act == "open_url":
                                res = android_mcp.android_open_url(str(sub.get("url") or lbl))
                            elif act == "tap" and "x" in sub and "y" in sub:
                                res = android_mcp.android_tap(float(sub["x"]), float(sub["y"]))
                            elif act == "long_press" and "x" in sub and "y" in sub:
                                res = android_mcp.android_long_press(float(sub["x"]), float(sub["y"]))
                            elif act == "swipe":
                                res = android_mcp.android_swipe(float(sub.get("x1", 500)), float(sub.get("y1", 750)), float(sub.get("x2", 500)), float(sub.get("y2", 250)))
                            elif act == "clear_field":
                                res = android_mcp.android_clear_field()
                            elif act == "type":
                                res = android_mcp.android_type(str(sub.get("text") or ""), press_enter=bool(sub.get("press_enter", False)))
                            elif act == "key":
                                res = android_mcp.android_key(str(sub.get("key") or lbl))
                            else:
                                res = f"Skipped {act}."
                            a_hist.append(f"Step {step}: {act}({lbl}) -> {res}")
                            self._line({"type": "executed", "step": step, "action": act, "result": res, "annotation": ann})
                            _time.sleep(0.26)
                        self._line({"type": "done", "step": max_steps, "summary": "All set."})
                        _remember_turn("All set.", "Android")
                        _speak_summary("All set.")
                        return
                    except Exception as exc:
                        self._line({"type": "error", "message": str(exc)})
                        _speak_summary(str(exc))
                        return

                # 1. Desktop Tier 0: Comet-Style Tab / Window / OS Fast-Paths (<150ms)
                def _try_fast_path(g_low: str, g_orig: str) -> tuple[str, str] | None:
                    """Returns (summary, tab_or_app_hint) for instant local actions."""
                    # Pure tab switching ("switch to chatgpt", "go to monkeytype tab", "open chatgpt")
                    m_sw_tab = _re.fullmatch(
                        r"(?:please\s+)?(?:switch to|go to|go back to|focus|open|show)\s+(?:the\s+)?([a-z0-9 ._-]{2,28}?)(?:\s+tab)?",
                        g_low,
                    )
                    if m_sw_tab:
                        cand = m_sw_tab.group(1).strip()
                        if cand in desktop_mcp.KNOWN_WEB_DESTINATIONS:
                            sw = desktop_mcp.switch_browser_tab(cand, open_if_missing=True)
                            if sw.get("ok"):
                                return (sw.get("message") or f"Switched to {cand}."), cand
                        if cand in known_apps:
                            return desktop_mcp.desktop_open_app(cand), cand
                        # Try matching any open browser tab by title (e.g. "hackathon", "delhi temperature")
                        if cand not in ("a tab", "new tab", "tab", "next tab", "previous tab", "last tab"):
                            sw_any = desktop_mcp.switch_browser_tab(cand, open_if_missing=False)
                            if sw_any.get("ok"):
                                return (sw_any.get("message") or f"Switched to {cand}."), cand

                    # Window tiling & arrangement (Comet / Skydive native controls!)
                    if _re.fullmatch(r"(?:tile|snap|move)\s+(?:window\s+)?left|left half", g_low):
                        return desktop_mcp.window_manage("tile_left"), ""
                    if _re.fullmatch(r"(?:tile|snap|move)\s+(?:window\s+)?right|right half", g_low):
                        return desktop_mcp.window_manage("tile_right"), ""
                    if _re.fullmatch(r"maximize(?:\s+window)?|full\s*width", g_low):
                        return desktop_mcp.window_manage("maximize"), ""
                    if _re.fullmatch(r"minimize(?:\s+window)?", g_low):
                        return desktop_mcp.window_manage("minimize"), ""
                    if _re.fullmatch(r"center(?:\s+window)?", g_low):
                        return desktop_mcp.window_manage("center"), ""

                    # Browser / Tab shortcuts (NEVER mistaking 'a tab' for an app!)
                    if _re.fullmatch(r"(?:please\s+)?(?:open|create|make|start)\s+(?:a\s+)?(?:new\s+)?tab|new tab", g_low):
                        desktop_mcp.desktop_type_and_shortcut(shortcut=f"{mod_key}+t", confirmed=True)
                        return "Opened a new tab.", ""
                    if _re.fullmatch(r"(?:please\s+)?close\s+(?:this\s+|the\s+)?tab", g_low):
                        desktop_mcp.desktop_type_and_shortcut(shortcut=f"{mod_key}+w", confirmed=True)
                        return "Closed the tab.", ""
                    # Direct browser + URL fast-path (matches g_orig to preserve case-sensitive paths like /wiki/Main_Page!)
                    m_br_url = _re.fullmatch(
                        r"(?:please\s+)?(?:now\s+)?(?:(?:open|launch)\s+(safari|chrome|google chrome)\s+and\s+|(?:open\s+(?:a\s+)?(?:new\s+)?tab\s+(?:in\s+(safari|chrome|google chrome)\s+)?and\s+))?(?:go to|open|visit|navigate to)\s+(?:https?://)?([a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+(?:/\S*)?)",
                        g_orig.strip().rstrip(".!?"),
                        flags=_re.I,
                    )
                    if m_br_url:
                        br_req = (m_br_url.group(1) or m_br_url.group(2) or "").strip()
                        url_str = m_br_url.group(3).strip()
                        res_u = desktop_mcp.open_url_in_browser(url_str, new_tab=True, browser=br_req)
                        return res_u, url_str
                    # Direct browser + web search fast-path ("open chrome and search for X", "search X on google/chrome")
                    m_br_search = _re.fullmatch(
                        r"(?:please\s+)?(?:(?:open|launch|use)\s+(?:google\s+)?(chrome|safari|edge|browser)\s+and\s+(?:search|google|look up)\s+(?:for\s+)?(.+)|(?:search|google|look up)\s+(?:for\s+)?(.+?)\s+(?:in|on)\s+(?:google\s+)?(chrome|safari|edge|google|browser)|search\s+google\s+(?:for\s+)?(.+))",
                        g_orig.strip().rstrip(".!?"),
                        flags=_re.I,
                    )
                    if m_br_search and not _re.search(r"\b(?:in|on|inside|at)\s+(?:amazon|flipkart|youtube|chatgpt|claude|github|gmail|wikipedia|reddit|perplexity|notes|myntra|spotify)\b", g_low):
                        br_hint_s = (m_br_search.group(1) or m_br_search.group(4) or "chrome").strip()
                        q_txt = (m_br_search.group(2) or m_br_search.group(3) or m_br_search.group(5) or "").strip()
                        if len(q_txt) >= 2:
                            from urllib.parse import quote_plus as _qp
                            res_s = desktop_mcp.open_url_in_browser(
                                f"https://www.google.com/search?q={_qp(q_txt)}",
                                new_tab=True,
                                browser="" if br_hint_s.lower() in ("google", "browser") else br_hint_s,
                            )
                            return f"Searched Google for {q_txt}. ({res_s})", "google"

                    # Only hijack to Google when the user explicitly says "google <q>" or "open a new tab and search <q>"
                    # (NEVER hijack plain "search MacBook" or "search MacBook on Amazon" — those search INSIDE the active/target site!)
                    m_tab_search = _re.fullmatch(
                        r"(?:please\s+)?(?:(?:open\s+(?:a\s+)?(?:new\s+)?tab\s+and\s+(?:search|google|look up))|google)\s+(?:for\s+)?(.+)",
                        g_low,
                    )
                    if m_tab_search and not _re.search(r"\b(?:in|on|inside|at)\s+(?:amazon|flipkart|youtube|chatgpt|claude|github|gmail|wikipedia|reddit|perplexity|notes|myntra|spotify)\b", g_low):
                        q_txt = m_tab_search.group(1).strip()
                        if len(q_txt) >= 2:
                            from urllib.parse import quote_plus as _qp
                            desktop_mcp.open_url_in_browser(f"https://www.google.com/search?q={_qp(q_txt)}", new_tab=True)
                            return f"Searched Google for {q_txt}.", "google"
                    if _re.fullmatch(r"(?:refresh|reload)(?:\s+(?:the\s+)?(?:page|tab))?", g_low):
                        desktop_mcp.desktop_type_and_shortcut(shortcut=f"{mod_key}+r", confirmed=True)
                        return "Reloaded the page.", ""
                    if _re.fullmatch(r"(?:go\s+)?back|previous page", g_low):
                        desktop_mcp.desktop_type_and_shortcut(shortcut=f"{mod_key}+[" if desktop_mcp.IS_MAC else "alt+left", confirmed=True)
                        return "Went back.", ""
                    if _re.fullmatch(r"(?:go\s+)?forward|next page", g_low):
                        desktop_mcp.desktop_type_and_shortcut(shortcut=f"{mod_key}+]" if desktop_mcp.IS_MAC else "alt+right", confirmed=True)
                        return "Went forward.", ""
                    if _re.fullmatch(r"(?:switch to\s+)?next tab|switch tab", g_low):
                        desktop_mcp.desktop_type_and_shortcut(shortcut="ctrl+tab", confirmed=True)
                        return "Switched to the next tab.", ""
                    if _re.fullmatch(r"(?:switch to\s+)?previous tab", g_low):
                        desktop_mcp.desktop_type_and_shortcut(shortcut="ctrl+shift+tab", confirmed=True)
                        return "Switched to the previous tab.", ""
                    if _re.fullmatch(r"reopen\s+(?:closed\s+)?tab", g_low):
                        desktop_mcp.desktop_type_and_shortcut(shortcut=f"{mod_key}+shift+t", confirmed=True)
                        return "Reopened the last closed tab.", ""
                    if _re.fullmatch(r"copy(?:\s+(?:this|that))?", g_low):
                        desktop_mcp.desktop_type_and_shortcut(shortcut=f"{mod_key}+c", confirmed=True)
                        return "Copied.", ""
                    if _re.fullmatch(r"paste(?:\s+(?:it|that|here))?", g_low):
                        desktop_mcp.desktop_type_and_shortcut(shortcut=f"{mod_key}+v", confirmed=True)
                        return "Pasted.", ""
                    if _re.fullmatch(r"undo", g_low):
                        desktop_mcp.desktop_type_and_shortcut(shortcut=f"{mod_key}+z", confirmed=True)
                        return "Undid that.", ""
                    if _re.fullmatch(r"select all", g_low):
                        desktop_mcp.desktop_type_and_shortcut(shortcut=f"{mod_key}+a", confirmed=True)
                        return "Selected all.", ""

                    # System controls
                    if _re.fullmatch(r"(increase|raise|turn up|up)\s+(the\s+)?volume|volume up|louder", g_low):
                        return desktop_mcp.run_system_action("volume_up"), ""
                    if _re.fullmatch(r"(decrease|lower|turn down|down)\s+(the\s+)?volume|volume down|quieter", g_low):
                        return desktop_mcp.run_system_action("volume_down"), ""
                    if _re.fullmatch(r"mute(\s+audio|\s+sound)?", g_low):
                        return desktop_mcp.run_system_action("mute"), ""
                    if _re.fullmatch(r"unmute(\s+audio|\s+sound)?", g_low):
                        return desktop_mcp.run_system_action("unmute"), ""
                    if _re.fullmatch(r"(enable|turn on|switch to)\s+dark mode|dark mode", g_low):
                        return desktop_mcp.run_system_action("dark_mode_on"), ""
                    if _re.fullmatch(r"(enable|turn on|switch to)\s+light mode|light mode", g_low):
                        return desktop_mcp.run_system_action("dark_mode_off"), ""
                    if _re.fullmatch(r"(play|pause|play pause|resume)\s*(music|media|video|song)?", g_low):
                        return desktop_mcp.run_system_action("play_pause"), ""
                    if _re.fullmatch(r"(next|skip)\s*(song|track|music)", g_low):
                        return desktop_mcp.run_system_action("next_track"), ""
                    if _re.fullmatch(r"scroll\s+down(\s+a\s+bit|\s+more)?", g_low):
                        return desktop_mcp.native_mouse("scroll", 500, 500, scroll_delta=-8, speed=speed), ""
                    if _re.fullmatch(r"scroll\s+up(\s+a\s+bit|\s+more)?", g_low):
                        return desktop_mcp.native_mouse("scroll", 500, 500, scroll_delta=8, speed=speed), ""

                    # Direct typing ONLY when there is NO target app/site/field preposition!
                    # Fixes "type in ChatGPT what is the temperature in Punjab" being hijacked!
                    m_type = _re.fullmatch(r"(?:type|write)\s+(.+)", g_orig.strip().rstrip(".!?"), flags=_re.I)
                    if m_type and not _re.search(
                        r"\b(in|into|on|inside|to|at|ask|chatgpt|chat gpt|claude|youtube|google|github|gmail|notes|chrome|safari|search|box|bar|field|and|then|screen)\b",
                        g_low,
                    ):
                        return desktop_mcp.desktop_type_and_shortcut(text=m_type.group(1).strip(), press_enter=False, confirmed=True), ""
                    return None

                def _prefocus_behind_screen(g_low: str) -> tuple[str, str]:
                    """Comet-style pre-focus returning (kind: 'app'|'tab'|'', name).
                    Checks explicit native desktop apps FIRST (longest match, e.g. 'visual studio code',
                    'safari') before web tabs or 'now' continuations so VS Code is NEVER yanked back to Chrome!"""
                    # 1. Explicit native desktop app mention (longest alias first; never confuse 'integrated terminal' with macOS Terminal.app!)
                    g_for_app = _re.sub(r"\bintegrated\s+terminal\b", "panel", g_low)
                    for app_alias in sorted(known_apps, key=len, reverse=True):
                        if len(app_alias) < 4:
                            continue
                        if _re.search(rf"\b{_re.escape(app_alias)}\b", g_for_app):
                            desktop_mcp.desktop_open_app(app_alias)
                            return "app", app_alias
                    # 2. Explicit web app / browser tab mention:
                    #    NEVER blindly open a new tab before seeing the screen! Only switch if ALREADY open!
                    for dest in sorted(desktop_mcp.KNOWN_WEB_DESTINATIONS.keys(), key=len, reverse=True):
                        if len(dest) < 3:
                            continue
                        if _re.search(rf"\b{_re.escape(dest)}\b", g_low):
                            snap_cur = desktop_mcp.get_system_snapshot(fast=True)
                            cur_w = (snap_cur.get("front_window") or "").lower()
                            if dest in cur_w:
                                return "tab", dest
                            sw = desktop_mcp.switch_browser_tab(dest, open_if_missing=False)
                            if sw.get("ok"):
                                return "tab", dest
                    # 3. Continuation follow-up ("now ask it about Punjab", "what about Mumbai")
                    if skydive_memory and _re.search(r"\b(now|also|again|next|what about|how about|ask it|type it|same|follow up|continue)\b", g_low):
                        prev = skydive_memory[-1]
                        if prev.get("tab") and prev.get("target") == "desktop":
                            snap_now = desktop_mcp.get_system_snapshot(fast=True)
                            cur_app = (snap_now.get("front_app") or "").lower()
                            if not any(b in cur_app for b in ("chrome", "safari", "arc", "brave", "edge", "firefox")):
                                sw_prev = desktop_mcp.switch_browser_tab(prev["tab"], open_if_missing=False)
                                if sw_prev.get("ok"):
                                    return "tab", prev["tab"]
                    return "", ""

                history: list[str] = []
                seen_sigs: set[str] = set()
                active_tab_hint = ""
                try:
                    self._line({"type": "start", "goal": goal, "mode": "teach" if teach_only else "act", "target": "desktop", "speed": speed, "max_steps": max_steps})

                    if not teach_only:
                        fast_out = _try_fast_path(low_goal, goal)
                        if fast_out:
                            fast_res, f_hint = fast_out
                            self._line({"type": "executed", "step": 1, "action": "fast_path", "result": fast_res})
                            self._line({"type": "done", "step": 1, "summary": fast_res})
                            _remember_turn(fast_res, "", f_hint)
                            _speak_summary(fast_res)
                            return

                    # Bring referenced behind-the-screen app/tab to foreground ONLY for action commands!
                    # For visual/locate questions ("where is gpt written?"), ALWAYS look at the LIVE screen FIRST
                    # without ever switching or opening tabs!
                    if not teach_only:
                        pf_kind, pf_name = _prefocus_behind_screen(low_goal)
                        if pf_name:
                            active_tab_hint = pf_name if pf_kind == "tab" else ""
                            history.append(f"Focused {pf_name} ({pf_kind}).")
                            self._line({"type": "executed", "step": 0, "action": "focus_" + pf_kind, "result": f"Focused {pf_name}."})

                    # 2. Tier 1: Fast local Set-of-Mark direct click ("click Settings", "tap Reload")
                    m_click = _re.fullmatch(r"(?:please\s+)?(?:click|tap|press|hit|select)\s+(?:on\s+)?(?:the\s+)?(.{2,42})", low_goal)
                    if m_click and not teach_only and not any(w in low_goal for w in (" and ", " then ", " type ")):
                        target_q = m_click.group(1).strip()
                        if not (desktop_mcp._is_risky(target_q) and not confirmed):
                            raw_jpg = desktop_mcp.capture_screen_jpeg(max_side=1024, quality=72, with_grid=False, fresh=True)
                            els = desktop_mcp.extract_screen_elements(raw_jpg)
                            hit = desktop_mcp.find_element_by_name(els, target_q)
                            if hit:
                                ann = desktop_mcp.add_annotation(hit["x"], hit["y"], label=hit["text"], shape="tap", color=overlay_color, ttl=0.38)
                                self._line({"type": "plan", "step": 1, "action": "click", "annotation": ann, "thought": f"Clicking {hit['text']}"})
                                res = desktop_mcp.native_mouse("click", hit["x"], hit["y"], speed=speed)
                                self._line({"type": "executed", "step": 1, "action": "click", "result": res, "annotation": ann})
                                summary = f"Clicked {hit['text']}."
                                self._line({"type": "done", "step": 1, "summary": summary})
                                _remember_turn(summary, "", active_tab_hint)
                                _speak_summary(summary)
                                return

                    if state.offline and vision is None:
                        msg = "Visual Skydive needs online Vision mode (shortcuts and direct OS commands still work offline)."
                        self._line({"type": "error", "message": msg})
                        _speak_summary(msg)
                        return

                    # 3. Tier 2: Strict Single-Action ReAct Loop:
                    #    Capture live screen -> Read AX focus -> Think -> 1 Atomic Action -> Capture -> Verify -> Done
                    mem_str = "\n".join(
                        f"- User: \"{m['goal']}\" ({m['app'] or m['tab'] or 'desktop'}) -> {m['summary']}"
                        for m in skydive_memory[-4:] if m["target"] == "desktop"
                    ) or "(first turn)"
                    prev_jpg: bytes | None = None
                    cached_tabs: list[dict] | None = None
                    repeat_counts: dict[str, int] = {}

                    for step in range(1, max_steps + 1):
                        if desktop_mcp.is_stopped():
                            self._line({"type": "stopped", "step": step, "message": "Skydive stopped."})
                            return
                        snap = desktop_mcp.get_system_snapshot(fast=True)
                        cur_fa = (snap.get("front_app") or "").lower()
                        is_browser_front = any(b in cur_fa for b in ("chrome", "safari", "arc", "brave", "edge", "firefox"))
                        if cached_tabs is None:
                            cached_tabs = desktop_mcp.list_browser_tabs()
                        open_tabs = cached_tabs
                        tabs_str = "\n".join(
                            f"- [{'ACTIVE' if t['active'] else 'bg'}] {t['browser']} Tab {t['index']}: {t['title']} ({t['url']})"
                            for t in open_tabs[:10]
                        ) or "(none)"
                        if not is_browser_front:
                            active_tab_hint = ""
                        elif not active_tab_hint:
                            act_t = next((t for t in open_tabs if t.get("active")), None)
                            if act_t:
                                active_tab_hint = act_t.get("url") or act_t.get("title") or ""

                        self._line({
                            "type": "step", "step": step, "phase": "observing",
                            "front_app": snap.get("front_app", ""),
                            "front_window": snap.get("front_window", ""),
                        })
                        try:
                            raw_jpg = desktop_mcp.capture_screen_jpeg(max_side=960, quality=68, with_grid=False, fresh=True)
                        except Exception as exc:
                            self._line({"type": "error", "step": step, "message": str(exc)})
                            return

                        focused = desktop_mcp.get_focused_element()
                        if focused.get("ok"):
                            focus_str = (
                                f"role={focused.get('role')} editable={focused.get('editable')} "
                                f"desc={focused.get('desc')!r} title={focused.get('title')!r} "
                                f"pos=({focused.get('x')},{focused.get('y')}) hazard={focused.get('hazard') or 'none'}"
                            )
                        else:
                            focus_str = f"unknown (front_app={snap.get('front_app', '')})"

                        stuck_screen = False
                        if prev_jpg is not None:
                            diff = desktop_mcp.frame_diff_score(prev_jpg, raw_jpg)
                            if diff < 0.005:
                                stuck_screen = True
                                history.append(
                                    f"Notice (Step {step}): screen barely changed visually after the last action (diff={diff:.4f}, {focus_str}). "
                                    f"Verify focus or pick a different element/coordinate."
                                )
                        prev_jpg = raw_jpg

                        if desktop_mcp.is_stopped():
                            self._line({"type": "stopped", "step": step, "message": "Skydive stopped."})
                            return

                        elements = desktop_mcp.extract_screen_elements(raw_jpg)
                        by_id = {e["id"]: e for e in elements}
                        som_jpg = desktop_mcp.annotate_som_jpeg(raw_jpg, elements, quality=68) if elements else desktop_mcp.capture_screen_jpeg(max_side=960, quality=68, with_grid=True, fresh=True)
                        el_table = "\n".join(f"[{e['id']}] {e['role']}: {e['text']} ({e['x']},{e['y']})" for e in elements[:68]) or "(use yellow 0-1000 grid)"
                        hist_str = "\n".join(f"- {h}" for h in history[-7:]) or "(none yet)"

                        if teach_only:
                            instruction = (
                                f"You are Sasayaku Skydive visually locating and highlighting ONE exact target on the LIVE screen.\n"
                                f"User question: {goal}\n"
                                f"OS: {snap.get('os')} | Front App: {snap.get('front_app')} | Window: {snap.get('front_window')}\n"
                                f"Detected UI elements on LIVE screen (red badges [1..{len(elements)}]):\n{el_table}\n\n"
                                f"RULES:\n"
                                f"1. FIRST carefully inspect the live screenshot and choose the SINGLE cleanest, most prominent visible match on screen (prefer the main page/logo/heading over tiny tab text unless the user specifically asked about a tab).\n"
                                f"2. Use the exact badge `id` whenever the target has a badge so the highlight box tightly hugs the exact text/element.\n"
                                f"3. Write an ultra-concise, minimal label (3 to 8 words max, crystal clear, e.g. 'ChatGPT heading — top-left sidebar'). No filler.\n"
                                f"4. If the requested item is NOT visible on the current screen at all, return action='done' with a clear explanation instead of drawing a wrong box.\n"
                                f"Return ONLY compact JSON: {{\"thought\":\"...\",\"action\":\"annotate\",\"id\":12,\"shape\":\"box\",\"label\":\"ChatGPT — top-left sidebar\",\"summary\":\"ChatGPT is written in the top-left sidebar.\"}}"
                            )
                        else:
                            instruction = (
                                f"You are Sasayaku Skydive, a precision computer-use agent operating in a STRICT SINGLE-ACTION VERIFY LOOP.\n"
                                f"Step {step} of {max_steps}.\n"
                                f"Current user goal: {goal}\n"
                                f"Recent conversation turns:\n{mem_str}\n"
                                f"OS: {snap.get('os')} (use {mod_key} shortcuts!) | Front App: {snap.get('front_app')} | Window: {snap.get('front_window')}\n"
                                f"Live OS Focused Element: {focus_str}\n"
                                f"Open browser tabs:\n{tabs_str}\n"
                                f"Completed steps so far:\n{hist_str}\n"
                                f"Detected UI elements on LIVE screen (red badges [1..{len(elements)}]):\n{el_table}\n\n"
                                f"STRICT SINGLE-ACTION & VERIFICATION RULES:\n"
                                f"1. Emit EXACTLY ONE atomic action per turn! After your single action runs, you will IMMEDIATELY receive a fresh screenshot + updated Focused Element telemetry before deciding the next step.\n"
                                f"2. NEVER batch click+type together! Click/focus FIRST -> inspect the next fresh screenshot & Focused Element -> ONLY THEN type on the next step!\n"
                                f"3. NEVER emit 'done' until you have VISUALLY VERIFIED on THIS live screenshot that the entire user goal is visibly completed on screen (e.g. code is visible inside the editor, search results loaded, command ran in terminal).\n"
                                f"4. BEFORE emitting `type`: verify the cursor is inside the right text box / editor (`editable=True` and NOT `hazard=sidebar_tree` or `file_rename_input`).\n"
                                f"   - In VS Code / IDEs: clicking a file in the left Explorer sidebar selects the tree item (pressing Enter there RENAMES the file!). NEVER type code while the left sidebar/Explorer is focused! Either press `{mod_key}+n` for a brand-new untitled editor file (which focuses the editor automatically), OR click the file on one step and then click inside the big dark code editor canvas (around x=520, y=360) on the next step BEFORE typing code!\n"
                                f"   - In VS Code: once the requested code is cleanly visible inside the editor, return `done` immediately — do NOT open Save As (`{mod_key}+s`) unless the user explicitly asked to save the file under a filename! Use `ctrl+backtick` to open/focus the integrated terminal.\n"
                                f"   - If a file-rename input or unwanted popup is accidentally open, press `shortcut` `escape` first!\n"
                                f"5. WEB NAVIGATION & IN-SITE SEARCH RULES (CRITICAL!):\n"
                                f"   - To open ANY website (Amazon, Flipkart, YouTube, Wikipedia, ChatGPT, GitHub, etc.), NEVER type the website name into Google! Call `open_url` directly with the real URL (e.g. `open_url(url='https://www.amazon.in')` or `https://www.amazon.com`) — or `switch_tab(query)` if it's already in `Open browser tabs`!\n"
                                f"   - When searching INSIDE a website (e.g. searching for 'MacBook' on Amazon, a video on YouTube, a prompt in ChatGPT), NEVER click `BROWSER_URL_BAR` (Chrome's top address bar at y<130)! ALWAYS click the WEBSITE'S OWN search input box INSIDE the webpage (y > 130, e.g. 'Search Amazon.in', 'Search YouTube', 'Ask ChatGPT')!\n"
                                f"   - NEVER click a decorative logo or Google right-hand Knowledge Panel image (x > 550) expecting navigation — click the actual left-column blue link OR call `open_url` directly!\n"
                                f"   - Ignore macOS Stage Manager mini-thumbnails along the far right edge (x > 880) and NEVER click blank desktop wallpaper (clicking wallpaper hides the active window in Stage Manager!). If the browser window is hidden/minimized, call `open_app('Chrome')` or `open_url(...)`.\n"
                                f"   - For a specific browser (e.g. Safari), pass `browser='Safari'` to `open_url`.\n"
                                f"6. If the user asks to scroll AND highlight/annotate something, `scroll` on Step 1, then on Step 2 inspect the newly scrolled screen and call `annotate` on the exact visible target.\n"
                                f"7. Write `summary` in the user's spoken language ({heard_lang or 'en-IN'} — English if English, Hindi Devanagari if Hindi, Punjabi Gurmukhi if Punjabi, etc.).\n"
                                f"8. Return ONLY ONE compact JSON object (no markdown, no actions array):\n"
                                f"   Example click: {{\"thought\":\"Click the search box first to focus it\",\"action\":\"click_id\",\"id\":18,\"label\":\"Search\"}}\n"
                                f"   Example type:  {{\"thought\":\"Editor is focused and ready; enter the code\",\"action\":\"type\",\"text\":\"def foo():\\n    return 1\",\"press_enter\":false}}\n"
                                f"   Example done:  {{\"thought\":\"Verified the binary search function is visible in the editor\",\"action\":\"done\",\"summary\":\"Wrote the binary search function in VS Code.\"}}\n"
                                f"   Actions: switch_tab(query), open_url(url,browser), open_app(app), window(tile_left|tile_right|maximize|center|minimize), click_id(id), double_click_id(id), right_click_id(id), click(x,y,label), double_click(x,y,label), type(text,press_enter), shortcut(shortcut), scroll(x,y,delta), system(sys_action,value), annotate(id or x,y,shape,label), done(summary)."
                            )

                        ans = _fast_vlm_plan(som_jpg, instruction, deep=True)
                        ans_clean = _re.sub(r"^```(?:json)?\s*|\s*```$", "", (ans or "").strip(), flags=_re.I)
                        plan = None
                        first_obj = ans_clean.find("{")
                        first_arr = ans_clean.find("[")
                        cands: list[str] = []
                        if first_arr >= 0 and (first_obj < 0 or first_arr < first_obj):
                            end_arr = ans_clean.rfind("]")
                            if end_arr > first_arr:
                                cands.append(ans_clean[first_arr:end_arr + 1])
                        if first_obj >= 0:
                            end_obj = ans_clean.rfind("}")
                            if end_obj > first_obj:
                                s_obj = ans_clean[first_obj:end_obj + 1]
                                cands.append(s_obj)
                                cands.append('{"actions":[' + s_obj)
                                cands.append('[' + s_obj + ']')
                        for raw_c in cands:
                            for candidate in (raw_c, _re.sub(r"(?<!\\)\r?\n", r"\\n", raw_c)):
                                try:
                                    parsed = json.loads(candidate, strict=False)
                                    if isinstance(parsed, list):
                                        plan = {"actions": [x for x in parsed if isinstance(x, dict)]}
                                    elif isinstance(parsed, dict):
                                        plan = parsed
                                    if plan:
                                        break
                                except Exception:
                                    continue
                            if plan:
                                break
                        if not isinstance(plan, dict):
                            history.append(f"Notice (Step {step}): model output was not valid JSON; re-observing screen.")
                            continue

                        plan_summary = _clean_speech(str(plan.get("summary") or ""))
                        raw_actions = (
                            plan.get("actions") if isinstance(plan.get("actions"), list) and plan.get("actions")
                            else plan.get("steps") if isinstance(plan.get("steps"), list) and plan.get("steps")
                            else [plan]
                        )
                        top_thought = str(plan.get("thought") or "").strip()

                        # HARD ENFORCEMENT: execute STRICTLY ONE atomic action per screenshot cycle!
                        # Never blind-batch click+type or skip post-action visual verification.
                        sub = next((x for x in raw_actions if isinstance(x, dict)), None)
                        if not sub:
                            continue

                        act = str(sub.get("action") or sub.get("type") or "done").strip().lower()
                        thought = str(sub.get("thought") or top_thought).strip()

                        el_hit = None
                        bid = sub.get("id") if sub.get("id") is not None else sub.get("element")
                        if bid is not None:
                            try:
                                el_hit = by_id.get(int(bid))
                            except Exception:
                                el_hit = None
                        if el_hit:
                            sub["x"] = el_hit["x"]
                            sub["y"] = el_hit["y"]
                            sub["w"] = el_hit.get("w")
                            sub["h"] = el_hit.get("h")
                            if not sub.get("label"):
                                sub["label"] = el_hit["text"]
                        if act == "click_id":
                            act = "click"
                        elif act == "double_click_id":
                            act = "double_click"
                        elif act == "right_click_id":
                            act = "right_click"
                        elif act == "keyboard":
                            act = "shortcut"
                            sub["shortcut"] = sub.get("shortcut") or sub.get("text") or ""

                        label = str(sub.get("label") or sub.get("query") or sub.get("url") or sub.get("app") or sub.get("text") or sub.get("shortcut") or act).strip()

                        if act == "done":
                            real_acts = [h for h in history if not h.startswith(("Focused ", "Notice ", "BLOCKED "))]
                            if step == 1 and not real_acts and has_action_verb:
                                history.append("Notice: you returned 'done' without executing any action yet. Perform the first requested action now.")
                                continue
                            summary = _clean_speech(str(sub.get("summary") or plan_summary or thought)) or "All set."
                            self._line({"type": "done", "step": step, "summary": summary})
                            _remember_turn(summary, snap.get("front_app", ""), active_tab_hint)
                            _speak_summary(summary)
                            return

                        # Hard anti-CAPTCHA / anti-bot guard: never click "I am human" or CAPTCHA checkboxes!
                        if act in ("click", "double_click") and _re.search(
                            r"\b(i am human|not a robot|captcha|recaptcha|hcaptcha|turnstile|verify you are human|security check)\b",
                            f"{label} {thought}".lower(),
                        ):
                            msg_cap = "Paused at a human verification check — please complete it directly on screen, then tell me to continue."
                            self._line({"type": "done", "step": step, "summary": msg_cap})
                            _remember_turn(msg_cap, snap.get("front_app", ""), active_tab_hint)
                            _speak_summary(msg_cap)
                            return

                        # HARD FOCUS-SAFETY GUARD before typing: prevents typing code into VS Code Explorer / file-rename boxes!
                        if act == "type":
                            txt_to_type = str(sub.get("text") or "")
                            live_focus = desktop_mcp.get_focused_element() if not focused.get("ok") else focused
                            haz = str(live_focus.get("hazard") or "")
                            is_code_or_long = ("\n" in txt_to_type) or len(txt_to_type) > 35
                            wants_rename = "rename" in low_goal or "name the file" in low_goal or "save as" in low_goal
                            if haz in ("file_rename_input", "sidebar_tree", "sidebar_rename_or_filter") and (is_code_or_long or not wants_rename):
                                if haz in ("file_rename_input", "sidebar_rename_or_filter"):
                                    desktop_mcp.desktop_type_and_shortcut(shortcut="escape", confirmed=True)
                                    _time.sleep(0.18)
                                warn_blk = (
                                    f"BLOCKED typing into {haz} (role={live_focus.get('role')}, desc={live_focus.get('desc')!r}, "
                                    f"pos=({live_focus.get('x')},{live_focus.get('y')})). "
                                    f"NEVER type code into the left Explorer sidebar or a rename box! "
                                    f"First press {mod_key}+n for a new editor tab OR click inside the large code editor canvas (e.g. x=520, y=360), "
                                    f"then verify focus on the next screenshot before typing."
                                )
                                history.append(warn_blk)
                                self._line({"type": "executed", "step": step, "action": "focus_guard", "result": f"Prevented typing into {haz}; refocusing editor."})
                                continue
                            if live_focus.get("ok") and not live_focus.get("editable") and haz == "non_editable_control" and is_code_or_long:
                                warn_blk = (
                                    f"BLOCKED typing {len(txt_to_type)} chars into non-editable control "
                                    f"(role={live_focus.get('role')}, desc={live_focus.get('desc')!r}). "
                                    f"Click the actual text input/editor first and verify on the next screenshot."
                                )
                                history.append(warn_blk)
                                self._line({"type": "executed", "step": step, "action": "focus_guard", "result": "Clicked control is not editable; refocusing."})
                                continue

                        # Stuck-loop detector: warn on 2nd identical action, abort cleanly on 4th
                        sig = f"{act}:{label[:60].lower()}:{round(float(sub.get('x', -1)), -1)}:{round(float(sub.get('y', -1)), -1)}"
                        repeat_counts[sig] = repeat_counts.get(sig, 0) + 1
                        if repeat_counts[sig] == 2 and act not in ("scroll",):
                            history.append(f"Notice: you just repeated {act}({label[:40]}). If it did not take effect, try a different target, shortcut, or coordinate.")
                        elif repeat_counts[sig] >= 4 and act not in ("scroll",):
                            summary = plan_summary or "Stopped to avoid repeating the same action."
                            self._line({"type": "done", "step": step, "summary": summary})
                            _remember_turn(summary, snap.get("front_app", ""), active_tab_hint)
                            _speak_summary(summary)
                            return

                        ann = None
                        if "x" in sub and "y" in sub:
                            is_teach_ann = (act == "annotate" or teach_only)
                            ann_shape = str(sub.get("shape") or ("box" if is_teach_ann else "tap"))
                            if not is_teach_ann and act in ("click", "double_click", "right_click"):
                                ann_shape = "tap"
                            ann_ttl = 6.5 if is_teach_ann else 0.38
                            ann = desktop_mcp.add_annotation(
                                x=float(sub["x"]), y=float(sub["y"]),
                                w=sub.get("w"), h=sub.get("h"),
                                label=label[:150] if is_teach_ann else label[:40],
                                shape=ann_shape,
                                color=overlay_color, bg_color=overlay_bg, text_color=overlay_text,
                                ttl=ann_ttl,
                            )
                        self._line({"type": "plan", "step": step, "action": act, "plan": sub, "thought": thought, "annotation": ann})

                        if desktop_mcp.is_stopped():
                            self._line({"type": "stopped", "step": step, "message": "Skydive stopped."})
                            return

                        desc_for_prism = f"desktop {act}: {label} {sub.get('text', '')} {sub.get('shortcut', '')}"
                        is_sensitive = desktop_mcp._is_risky(desc_for_prism) or str(sub.get("shortcut", "")).lower() in ("cmd+q", "alt+f4", "cmd+backspace")
                        if act not in ("annotate", "switch_tab", "window") and not confirmed and is_sensitive and audit_log.policy.get("maker_checker_enabled", True):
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

                        settle_s = 0.24
                        if act == "annotate":
                            res = _clean_speech(str(sub.get("summary") or plan_summary or label)) or "Highlighted it on screen."
                            history.append(f"Step {step}: annotated {label}")
                            self._line({"type": "executed", "step": step, "action": act, "result": res, "annotation": ann})
                            if teach_only or not has_action_verb or step >= 2:
                                self._line({"type": "done", "step": step, "summary": res, "annotation": ann})
                                _remember_turn(res, snap.get("front_app", ""), active_tab_hint)
                                _speak_summary(res)
                                return
                            continue
                        elif act == "switch_tab":
                            q_tab = str(sub.get("query") or label)
                            sw = desktop_mcp.switch_browser_tab(q_tab, open_if_missing=True)
                            res = sw.get("message") or f"Switched to {q_tab}."
                            active_tab_hint = q_tab
                            cached_tabs = None
                            settle_s = 0.35
                        elif act == "open_url":
                            u_str = str(sub.get("url") or label)
                            br_arg = str(sub.get("browser") or ("Safari" if "safari" in low_goal else ""))
                            res = desktop_mcp.open_url_in_browser(u_str, new_tab=True, browser=br_arg)
                            active_tab_hint = u_str
                            cached_tabs = None
                            settle_s = 1.45
                        elif act == "window":
                            res = desktop_mcp.window_manage(str(sub.get("layout") or sub.get("value") or label))
                        elif act == "open_app":
                            res = desktop_mcp.desktop_open_app(str(sub.get("app") or label))
                            cached_tabs = None
                            settle_s = 0.38
                        elif act in ("click", "double_click", "right_click", "move"):
                            if "x" not in sub or "y" not in sub:
                                res = f"Skipped {act}: missing coordinates."
                            else:
                                res = desktop_mcp.native_mouse(act, float(sub["x"]), float(sub["y"]), speed=speed)
                        elif act == "scroll":
                            res = desktop_mcp.native_mouse("scroll", float(sub.get("x", 500)), float(sub.get("y", 500)),
                                                           scroll_delta=int(sub.get("delta", -6)), speed=speed)
                            settle_s = 0.28
                        elif act == "type":
                            res = desktop_mcp.desktop_type_and_shortcut(
                                text=str(sub.get("text") or ""),
                                press_enter=bool(sub.get("press_enter", False)),
                                confirmed=True,
                            )
                            settle_s = 0.32 if bool(sub.get("press_enter", False)) else 0.24
                        elif act == "shortcut":
                            sc_norm = str(sub.get("shortcut") or "")
                            if desktop_mcp.IS_MAC and sc_norm.lower().startswith("ctrl+") and sc_norm.lower() not in ("ctrl+tab", "ctrl+shift+tab", "ctrl+`", "ctrl+backtick"):
                                sc_norm = "cmd+" + sc_norm[5:]
                            res = desktop_mcp.desktop_type_and_shortcut(shortcut=sc_norm, confirmed=True)
                            if sc_norm.lower() in ("cmd+t", "ctrl+t", "cmd+n", "ctrl+n", "cmd+l", "ctrl+l", "cmd+j", "ctrl+`", "ctrl+backtick", "cmd+shift+p"):
                                settle_s = 0.45
                        elif act == "system":
                            res = desktop_mcp.run_system_action(str(sub.get("sys_action") or label), str(sub.get("value") or ""))
                        else:
                            res = f"Skipped unknown action '{act}'."

                        if str(res).startswith(("USER_TAKEOVER:", "STOPPED:")):
                            self._line({"type": "takeover", "step": step, "message": res})
                            return
                        if str(res).startswith("Safe Demo mode "):
                            self._line({"type": "executed", "step": step, "action": act, "result": res, "annotation": ann})
                            self._line({"type": "done", "step": step, "summary": res})
                            _remember_turn(res, snap.get("front_app", ""), active_tab_hint)
                            _speak_summary(res)
                            return

                        history.append(f"Step {step}: {act}({label[:70]}) -> {res}")
                        audit_log.record(
                            event_type="skydive_step", action=f"{act}: {label[:120]}",
                            decision="MAKER_CHECKER_APPROVED" if confirmed else "AUTO_APPROVED",
                            domain="desktop", detail=str(res)[:240],
                            mode="local" if state.offline else "cloud",
                        )
                        self._line({"type": "executed", "step": step, "action": act, "result": res, "annotation": ann})
                        _time.sleep(settle_s)
                        # Always loop back to capture a fresh post-action screenshot & verify before finishing!

                    final_sum = "All set."
                    self._line({"type": "done", "step": max_steps, "summary": final_sum})
                    _remember_turn(final_sum, "", active_tab_hint)
                    _speak_summary(final_sum)
                except Exception as exc:
                    self._line({"type": "error", "message": str(exc)})

        def _line(self, event: dict) -> None:
            if self.drives:
                DESKTOP.renew(me, 90)       # as long as the run says something
            self.wfile.write(json.dumps(event, ensure_ascii=False).encode()
                             + b"\n")
            self.wfile.flush()

    return Handler


def _build_swarm(voice, books: BookLibrary, bus: VoiceEventBus,
                 chrome_profile: Path | None = None) -> SubagentSwarm:
    """Build specialist subagent runners (`scholar`, `chrome`, `planner`)."""
    chrome: dict = {}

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
            from sarvam_voice.chrome_mcp import ChromeController, _controller
            if chrome_profile is not None:      # this person's own tabs
                if "own" not in chrome:
                    chrome["own"] = ChromeController(profile_dir=chrome_profile)
                _controller = chrome["own"]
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
