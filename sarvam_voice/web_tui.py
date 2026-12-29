"""Browser-hosted OVAT Terminal (xterm.js + Unix PTY + Browser Audio Bridge).

Runs the real OVAT Textual TUI (`python -m sarvam_voice.tui`) inside a real
pseudo-terminal and streams it over WebSocket to xterm.js in any desktop or
mobile browser — WITH a full-duplex browser microphone & speaker bridge:

- Browser Mic -> POST /api/tui/listen -> Saaras STT (or Whisper offline) ->
  injects the spoken text directly into the live OVAT PTY and submits it.
- OVAT BulbulNarrator -> POST /_bridge/<sid>/speak -> WebSocket -> plays on
  the remote user's own phone/laptop speaker (never on the host's speakers).
- SARVAM_API_KEY stays strictly inside the local voice server process and is
  stripped from every PTY child environment.
- Backup Classic UI stays available at `/classic`.
"""
from __future__ import annotations

import asyncio
import base64
import codecs
from collections import OrderedDict, defaultdict
from contextlib import asynccontextmanager
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import struct
import sys
import tempfile
import threading
import time
from datetime import datetime
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

IS_WIN = sys.platform == "win32"
if not IS_WIN:
    import fcntl
    import pty
    import termios

import httpx
import uvicorn
from dotenv import load_dotenv
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from sarvam_voice import server as server_mod
from sarvam_voice.books import BookLibrary, VisionExplainer
from sarvam_voice.doc_ai import BillExtractor
from sarvam_voice.ledger import IST, ROOT, Ledger
from sarvam_voice.local_speech import ModeState, OfflineAwareSpeech, is_offline_forced
from sarvam_voice.prism import PrismClient
from sarvam_voice.speech import SarvamSpeech, early_voice
from sarvam_voice.swarm_voice import ReminderWatcher, VoiceEventBus
from sarvam_voice.translate import Translator
from sarvam_voice.workspaces import (COOKIE, TOKEN, Shared, TooManyVisitors,
                                     Workspace, Workspaces, start_workspace)

STATIC_DIR = Path(__file__).parent / "static"
VENDOR_DIR = STATIC_DIR / "vendor"
APP_PAGE = STATIC_DIR / "app.html"
TERMINAL_PAGE = STATIC_DIR / "terminal.html"
CLASSIC_PAGE = STATIC_DIR / "index.html"

DEFAULT_PORT = 8792
DEFAULT_INTERNAL_VOICE_PORT = 8793
DEFAULT_DAILY_CAP = 0.0         # 0 = no extra daily demo limit (global ledger cap still applies)
MAX_SESSIONS = 10
MAX_JOBS = 256
IDLE_TIMEOUT_S = 1800
MAX_AUDIO_BYTES = 2_000_000
MAX_UPLOAD_BYTES = 250_000_000  # Supports 1,000-5,000+ page medical textbooks & PDFs


def _set_winsize(fd: int, rows: int, cols: int) -> None:
    if IS_WIN:
        return
    rows = max(10, min(200, int(rows)))
    cols = max(20, min(300, int(cols)))
    winsize = struct.pack("HHHH", rows, cols, 0, 0)
    try:
        fcntl.ioctl(fd, termios.TIOCSWINSZ, winsize)
    except OSError:
        pass


def _safe_filename(name: str) -> str:
    base = Path(name or "upload").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned[:100] or "upload.bin"


def _is_public_sandbox() -> bool:
    return os.environ.get("PUBLIC_SANDBOX", "0").strip().lower() in ("1", "true", "yes")


def _build_runtime_workflow(base_workflow: Path, voice_server: str,
                            dest_dir: Path, custom_instructions: str = "",
                            env: dict[str, str] | None = None) -> Path:
    """Create a session-local workflow YAML pointing ovms_url and every
    mcp_stdio tool's SARVAM_VOICE_SERVER env var at voice_server.
    When PUBLIC_SANDBOX=1, removes host desktop control tools and adds sandbox boundaries."""
    import yaml

    cfg = yaml.safe_load(base_workflow.read_text(encoding="utf-8"))
    srv = voice_server.rstrip("/")
    cfg.setdefault("model", {})["ovms_url"] = srv + "/v3"
    sandbox = _is_public_sandbox()
    passthrough = {
        k: os.environ[k]
        for k in ("VOICE_TASKS_DB", "VOICE_BOOKS_DB", "VOICE_BOOKS_DIR",
                  "CHROME_HEADLESS", "CHROME_NO_SANDBOX", "CHROME_PROFILE_DIR",
                  "CHROME_CDP_URL", "DESKTOP_CONTROL", "PUBLIC_SANDBOX", "SASAYAKU_DATA_DIR")
        if os.environ.get(k)
    }
    own = env or {}
    passthrough.update(own)
    if sandbox:
        passthrough["DESKTOP_CONTROL"] = "0"
    filtered_tools = []
    for tool in cfg.get("tools") or []:
        if isinstance(tool, dict) and tool.get("type") == "mcp_stdio":
            if sandbox and tool.get("name") in ("desktop",):
                continue
            env = dict(tool.get("env") or {})
            env.update(passthrough)
            env["SARVAM_VOICE_SERVER"] = srv
            # A visitor's terminal does not run in this folder, and the tools
            # are started with only the variables named here.
            env["PYTHONPATH"] = str(ROOT)
            tool["env"] = env
        filtered_tools.append(tool)
    cfg["tools"] = filtered_tools
    if sandbox:
        prompt = cfg.setdefault("agent", {}).get("system_prompt", "")
        cfg["agent"]["system_prompt"] = (
            prompt.rstrip()
            + "\nPUBLIC SANDBOX MODE: You are running inside an isolated public demo sandbox. "
              "Never modify or inspect host system files outside the current sandbox workspace."
        )
    custom = (custom_instructions or "").strip()[:4000]
    if custom:
        prompt = cfg.setdefault("agent", {}).get("system_prompt", "")
        cfg["agent"]["system_prompt"] = (
            prompt.rstrip() + "\nUser custom instructions: " + " ".join(custom.splitlines())
        )
    out = dest_dir / "workflow-runtime.yml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True, width=4096), encoding="utf-8")
    return out


class PtySession:
    """One isolated OVAT TUI process running inside a Unix PTY."""

    def __init__(self, sid: str, voice_server: str, bridge_base_url: str,
                 base_workflow: Path, custom_instructions: str = "",
                 cols: int = 100, rows: int = 32,
                 workspace: Workspace | None = None):
        self.sid = sid
        self.workspace = workspace
        self.token = secrets.token_urlsafe(18)
        self.voice_server = voice_server.rstrip("/")
        self.bridge_base_url = bridge_base_url.rstrip("/")
        self.base_workflow = base_workflow
        self.custom_instructions = custom_instructions
        self.created_at = time.monotonic()
        self.last_active = self.created_at
        self.tempdir = Path(tempfile.mkdtemp(prefix=f"sasayaku-pty-{sid[:8]}-"))
        self.uploads_dir = self.tempdir / "uploads"
        self.uploads_dir.mkdir(exist_ok=True)
        self.pending_images: list[dict] = []
        self.ws: WebSocket | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.pid: int | None = None
        self.master_fd: int | None = None
        self._win_proc = None
        self._last_size: tuple[int, int] = (int(cols), int(rows))
        self._closed = False
        self.exited = False
        self._reader_started = False
        self._out_queue: asyncio.Queue[bytes | None] | None = None
        self._pump_task: asyncio.Task | None = None
        self._detach_timer: asyncio.TimerHandle | None = None
        self._replay_chunks: list[str] = []
        self._replay_len = 0
        self._start_pty(cols=cols, rows=rows)

    def append_replay(self, text: str) -> None:
        if not text:
            return
        self._replay_chunks.append(text)
        self._replay_len += len(text)
        while self._replay_len > 65536 and len(self._replay_chunks) > 1:
            self._replay_len -= len(self._replay_chunks.pop(0))

    def replay_text(self) -> str:
        return "".join(self._replay_chunks)

    def start_reader(self, loop: asyncio.AbstractEventLoop, on_exit=None) -> None:
        if self._reader_started or self._closed:
            return
        self._reader_started = True
        self.loop = loop
        out_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._out_queue = out_queue

        if IS_WIN and self._win_proc is not None:
            def _win_reader() -> None:
                proc = self._win_proc
                try:
                    while proc is not None and not self._closed:
                        chunk = proc.read(4096)
                        if not chunk:
                            break
                        loop.call_soon_threadsafe(out_queue.put_nowait, chunk.encode("utf-8", errors="replace"))
                except (EOFError, Exception):
                    pass
                finally:
                    try:
                        loop.call_soon_threadsafe(out_queue.put_nowait, None)
                    except Exception:
                        pass

            threading.Thread(target=_win_reader, daemon=True).start()
        elif self.master_fd is not None:
            def _on_pty_readable() -> None:
                if self.master_fd is None:
                    return
                try:
                    data = os.read(self.master_fd, 8192)
                    if not data:
                        out_queue.put_nowait(None)
                    else:
                        out_queue.put_nowait(data)
                except BlockingIOError:
                    pass
                except OSError:
                    out_queue.put_nowait(None)

            loop.add_reader(self.master_fd, _on_pty_readable)

        async def _pump_out() -> None:
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            try:
                while not self._closed:
                    chunk = await out_queue.get()
                    if chunk is None:
                        tail = decoder.decode(b"", final=True)
                        if tail:
                            self.append_replay(tail)
                            await self.send_ws({"type": "out", "data": tail})
                        self.exited = True
                        await self.send_ws({"type": "exit"})
                        if on_exit:
                            on_exit(self.sid)
                        break
                    # Coalesce rapid PTY bursts (~12ms) so complete Textual frames
                    # arrive intact without duplicate ghost lines.
                    buf = bytearray(chunk)
                    eof = False
                    deadline = time.monotonic() + 0.012
                    while len(buf) < 65536:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            break
                        try:
                            nxt = await asyncio.wait_for(out_queue.get(), timeout=rem)
                        except asyncio.TimeoutError:
                            break
                        if nxt is None:
                            eof = True
                            break
                        buf.extend(nxt)
                    text = decoder.decode(bytes(buf))
                    if text:
                        self.append_replay(text)
                        await self.send_ws({"type": "out", "data": text})
                    if eof:
                        tail = decoder.decode(b"", final=True)
                        if tail:
                            self.append_replay(tail)
                            await self.send_ws({"type": "out", "data": tail})
                        self.exited = True
                        await self.send_ws({"type": "exit"})
                        if on_exit:
                            on_exit(self.sid)
                        break
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

        self._pump_task = loop.create_task(_pump_out())

    def _start_pty(self, cols: int, rows: int) -> None:
        wf = _build_runtime_workflow(
            self.base_workflow, self.voice_server, self.tempdir,
            self.custom_instructions,
            env=self.workspace.env if self.workspace else None,
        )
        sandbox = _is_public_sandbox()
        if self.workspace is not None:
            # Kept between visits, so /resume lists this person's own chats.
            work_cwd = self.workspace.folder / "terminal"
            work_cwd.mkdir(exist_ok=True)
        elif sandbox:
            work_cwd = self.tempdir / "workspace"
            work_cwd.mkdir(exist_ok=True)
        else:
            work_cwd = ROOT
        # Strip SARVAM_API_KEY and any sensitive tokens from child environment!
        env = {
            k: v for k, v in os.environ.items()
            if k not in ("COLUMNS", "LINES")
            and not any(s in k.upper() for s in ("SARVAM_API_KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL", "SSH_", "AWS_", "GITHUB_"))
        }
        existing_py = env.get("PYTHONPATH", "")
        py_path = f"{ROOT}{os.pathsep}{existing_py}" if existing_py else str(ROOT)
        env.update({
            "TERM": "xterm-256color",
            "COLORTERM": "truecolor",
            "LANG": "en_US.UTF-8",
            "LC_ALL": "en_US.UTF-8",
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONPATH": py_path,
            "SARVAM_VOICE_SERVER": self.voice_server,
            "OVAT_WEB_AUDIO_URL": f"{self.bridge_base_url}/_bridge/{self.sid}",
            "OVAT_WEB_AUDIO_TOKEN": self.token,
            "PATH": f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}",
        })
        if self.workspace is not None:
            env.update(self.workspace.env)
        if sandbox:
            env["DESKTOP_CONTROL"] = "0"
            env["PUBLIC_SANDBOX"] = "1"
        if IS_WIN:
            from winpty import PtyProcess
            self._win_proc = PtyProcess.spawn(
                [sys.executable, "-X", "utf8", "-m", "sarvam_voice.tui", str(wf)],
                cwd=str(work_cwd),
                env=env,
                dimensions=(max(10, int(rows)), max(20, int(cols))),
            )
            self.pid = self._win_proc.pid
            return
        pid, master_fd = pty.fork()
        if pid == 0:
            try:
                # Set slave PTY size BEFORE exec so Textual reads exact dimensions immediately
                _set_winsize(0, rows, cols)
                os.chdir(work_cwd)
                os.execvpe(
                    sys.executable,
                    [sys.executable, "-m", "sarvam_voice.tui", str(wf)],
                    env,
                )
            except Exception as exc:
                os.write(2, f"Failed to launch OVAT TUI: {exc}\n".encode())
                os._exit(1)
        self.pid = pid
        self.master_fd = master_fd
        _set_winsize(master_fd, rows, cols)
        os.set_blocking(master_fd, False)

    def write(self, data: bytes) -> None:
        self.last_active = time.monotonic()
        if self._closed:
            return
        if self._win_proc is not None:
            try:
                self._win_proc.write(data.decode("utf-8", errors="ignore"))
            except Exception:
                pass
            return
        if self.master_fd is not None:
            try:
                os.write(self.master_fd, data)
            except OSError:
                pass

    async def inject_spoken_line(self, text: str) -> None:
        """Type transcribed speech into the live OVAT TUI prompt and submit."""
        cleaned = " ".join(text.splitlines()).strip()
        if not cleaned:
            return
        # Send as UTF-8 text (bracketed paste works cleanly in Textual Input/TextArea
        # AND handles multi-word Hindi/Tamil/English strings without key-combo misfires).
        self.write(b"\x1b[200~" + cleaned.encode("utf-8") + b"\x1b[201~")
        await asyncio.sleep(0.08)
        self.write(b"\r")

    def resize(self, cols: int, rows: int) -> None:
        self.last_active = time.monotonic()
        size = (max(20, min(300, int(cols))), max(10, min(200, int(rows))))
        if size == self._last_size or self._closed:
            return
        self._last_size = size
        if self._win_proc is not None:
            try:
                self._win_proc.setwinsize(size[1], size[0])
            except Exception:
                pass
            return
        if self.master_fd is not None:
            _set_winsize(self.master_fd, size[1], size[0])
            if self.pid:
                try:
                    os.killpg(os.getpgid(self.pid), signal.SIGWINCH)
                except OSError:
                    try:
                        os.kill(self.pid, signal.SIGWINCH)
                    except OSError:
                        pass

    async def send_ws(self, payload: dict) -> None:
        ws = self.ws
        if ws is None:
            return
        try:
            await ws.send_json(payload)
        except Exception:
            pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._detach_timer is not None:
            try:
                self._detach_timer.cancel()
            except Exception:
                pass
            self._detach_timer = None
        if self._pump_task is not None:
            try:
                self._pump_task.cancel()
            except Exception:
                pass
            self._pump_task = None
        if self._win_proc is not None:
            try:
                self._win_proc.terminate()
            except Exception:
                pass
            self._win_proc = None
            self.pid = None
        if self.loop and self.master_fd is not None:
            try:
                self.loop.remove_reader(self.master_fd)
            except Exception:
                pass
        if self.master_fd is not None:
            try:
                os.close(self.master_fd)
            except OSError:
                pass
            self.master_fd = None
        if self.pid is not None and not IS_WIN:
            try:
                os.kill(self.pid, signal.SIGTERM)
            except OSError:
                pass
            try:
                os.waitpid(self.pid, os.WNOHANG)
            except OSError:
                pass
            self.pid = None
        shutil.rmtree(self.tempdir, ignore_errors=True)


class SessionManager:
    def __init__(self, voice_server: str, bridge_base_url: str,
                 base_workflow: Path, max_sessions: int = MAX_SESSIONS):
        self.voice_server = voice_server
        self.bridge_base_url = bridge_base_url
        self.base_workflow = base_workflow
        self.max_sessions = max_sessions
        self._sessions: dict[str, PtySession] = {}

    def create(self, custom_instructions: str = "", cols: int = 100,
               rows: int = 32, workspace: Workspace | None = None) -> PtySession:
        self.prune_idle()
        if workspace is not None:       # one terminal for each person
            for sid in [k for k, v in self._sessions.items() if v.workspace is workspace]:
                self.remove(sid)
        while len(self._sessions) >= self.max_sessions:
            # Leave the terminals people are looking at for last.
            oldest_id = min(self._sessions, key=lambda k: (
                self._sessions[k].ws is not None, self._sessions[k].last_active))
            self.remove(oldest_id)
        sid = secrets.token_hex(12)
        sess = PtySession(
            sid, workspace.url if workspace else self.voice_server,
            self.bridge_base_url,
            self.base_workflow, custom_instructions=custom_instructions,
            cols=cols, rows=rows, workspace=workspace,
        )
        if workspace is not None:
            workspace.busy += 1
        self._sessions[sid] = sess
        return sess

    def get(self, sid: str) -> PtySession | None:
        return self._sessions.get(sid)

    def remove(self, sid: str) -> None:
        sess = self._sessions.pop(sid, None)
        if sess is not None:
            if sess.workspace is not None:
                sess.workspace.busy -= 1
                sess.workspace.touch()
            sess.close()

    def prune_idle(self) -> None:
        now_t = time.monotonic()
        stale = [sid for sid, s in self._sessions.items()
                 if s.ws is None and (now_t - s.last_active) > IDLE_TIMEOUT_S]
        for sid in stale:
            self.remove(sid)

    def close_all(self) -> None:
        for sid in list(self._sessions):
            self.remove(sid)


def _start_embedded_voice_server(port: int, forced_offline: bool = False,
                                 remind: bool = True) -> tuple[ThreadingHTTPServer, Ledger, ModeState, ReminderWatcher]:
    """Start the internal sarvam_voice.server on 127.0.0.1:<port>."""
    from sarvam_voice.agent import VoiceAgent
    from sarvam_voice.gateway import Gateway

    key = os.environ.get("SARVAM_API_KEY", "").strip()
    if not key and not forced_offline:
        sys.exit("No SARVAM_API_KEY set in environment.")
    ledger_path = os.environ.get("SARVAM_LEDGER_PATH", "").strip()
    ledger = Ledger(Path(ledger_path)) if ledger_path else Ledger()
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

    # Allow internal requests targeting this embedded port
    server_mod.LOCAL_HOSTS.add(f"127.0.0.1:{port}")
    server_mod.LOCAL_HOSTS.add(f"localhost:{port}")

    os.environ["SARVAM_VOICE_SERVER"] = f"http://127.0.0.1:{port}"
    wf_path = ROOT / "workflow-pro.yml"
    runtime_wf = _build_runtime_workflow(
        wf_path, f"http://127.0.0.1:{port}",
        Path(tempfile.mkdtemp(prefix="sasayaku-classic-")),
    )
    voice = VoiceAgent(
        speech, ledger, workflow=runtime_wf,
        mode=mode, get_local_llm=get_local_llm,
        extra_env={"SARVAM_VOICE_SERVER": f"http://127.0.0.1:{port}"},
    )
    bus = VoiceEventBus(speech)
    swarm = server_mod._build_swarm(voice, books, bus)
    watcher = ReminderWatcher(voice.store, bus, interval_s=5.0)
    if remind:
        watcher.start()

    handler = server_mod.make_handler(
        voice, gate, mode=mode,
        bill_extractor=bill_extractor, translator=translator,
        books=books, vision=vision, bus=bus, swarm=swarm, prism=prism,
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, ledger, mode, watcher


def _ours(headers) -> bool:
    """Whether a page of this site asks. A sandboxed page or a local file says
    its origin is "null", which has no host and is nobody's."""
    origin = headers.get("Origin")
    if origin is None:
        return True                     # not a browser
    hosts = {headers.get("Host") or "",
             headers.get("X-Forwarded-Host", "").split(",")[0].strip()} - {""}
    asking = urlparse(origin)
    return asking.scheme in ("http", "https") and asking.netloc in hosts


class NoWorkspace(Exception):
    """The request has no visitor cookie."""


def create_app(voice_server: str, bridge_base_url: str,
               base_workflow: Path, ledger: Ledger,
               daily_cap_inr: float = DEFAULT_DAILY_CAP,
               visitor_turns: int = 0,
               trust_proxy: bool = False,
               local_available: bool = False,
               workspaces: Workspaces | None = None) -> tuple[Starlette, SessionManager]:
    sessions = SessionManager(voice_server, bridge_base_url, base_workflow)
    http_client = httpx.AsyncClient(
        base_url=voice_server.rstrip("/"),
        headers={"X-Voice-Agent": "1"},
        timeout=300.0,
    )
    salt = secrets.token_hex(12)
    visitor_counts: dict[tuple[str, str], int] = defaultdict(int)
    # Out-of-band audio clip ring buffer + short-poll async job store:
    # Keeps EVERY HTTP request over reverse tunnels (Serveo / Cloudflare) tiny
    # and short-lived (<3s, fixed Content-Length) so free tunnel proxies NEVER
    # truncate chunked streams or throw Chrome `TypeError: network error`!
    audio_clips: OrderedDict[str, tuple[float, bytes]] = OrderedDict()
    async_jobs: OrderedDict[str, dict] = OrderedDict()
    event_ring: list[tuple[int, dict]] = []
    event_seq = 0
    sse_pump_task: asyncio.Task | None = None

    def _set_cookie(req: Request, resp: Response, token: str) -> None:
        host = (req.headers.get("Host") or "").split(":")[0]
        secure = (req.headers.get("X-Forwarded-Proto", req.url.scheme) == "https"
                  or host not in ("localhost", "127.0.0.1", "testserver"))
        # A Hugging Face Space is shown inside another site's page.
        framed = os.environ.get("HF_SPACE") == "1"
        resp.set_cookie(COOKIE, token, max_age=180 * 86400, httponly=True, path="/",
                        secure=secure or framed, samesite="none" if framed else "lax")

    def _page(req: Request, path: Path) -> Response:
        resp = _sec_headers(FileResponse(path, media_type="text/html; charset=utf-8"))
        if workspaces is not None and not TOKEN.fullmatch(req.cookies.get(COOKIE, "")):
            _set_cookie(req, resp, workspaces.new_token())
        return resp

    async def _workspace(req: Request | WebSocket) -> Workspace | None:
        """The visitor's own workspace. None when there is only one for all."""
        if workspaces is None:
            return None
        token = req.cookies.get(COOKIE, "")
        if not TOKEN.fullmatch(token):
            raise NoWorkspace
        return await asyncio.to_thread(workspaces.of, token)

    async def _no_workspace(req: Request, exc: Exception) -> Response:
        """A page from before the last update, or a browser without cookies."""
        if isinstance(exc, TooManyVisitors):
            return JSONResponse({"message": str(exc)}, status_code=503)
        resp = JSONResponse({"message": "Please reload the page to continue."},
                            status_code=401)
        if workspaces is not None:
            _set_cookie(req, resp, workspaces.new_token())
        return resp

    def _new_job(owner: Workspace | None, path: str) -> tuple[str, dict]:
        now_t = time.monotonic()
        for old_id in [k for k, j in async_jobs.items() if j["done"] and now_t - j["at"] > 300]:
            del async_jobs[old_id]
        while len(async_jobs) >= MAX_JOBS:
            _, old = async_jobs.popitem(last=False)
            if old["task"] and not old["task"].done():
                old["task"].cancel()
        jid = secrets.token_urlsafe(12)
        job = {"at": now_t, "events": [], "done": False, "notify": asyncio.Event(),
               "task": None, "owner": owner, "path": path}
        async_jobs[jid] = job
        return jid, job

    async def _pump_voice_events():
        nonlocal event_seq
        while True:
            try:
                async with httpx.AsyncClient(timeout=None) as sc:
                    async with sc.stream(
                        "GET", f"{voice_server.rstrip('/')}/api/events",
                        headers={"X-Voice-Agent": "1"},
                    ) as resp:
                        async for line in resp.aiter_lines():
                            if not line.startswith("data:"):
                                continue
                            raw_j = line[5:].strip()
                            if not raw_j:
                                continue
                            try:
                                ev = _compact_event_dict(json.loads(raw_j))
                                event_seq += 1
                                event_ring.append((event_seq, ev))
                                if len(event_ring) > 40:
                                    del event_ring[:-40]
                            except Exception:
                                continue
            except asyncio.CancelledError:
                return
            except Exception:
                await asyncio.sleep(2.5)

    async def api_events_poll(req: Request) -> Response:
        try:
            after = int(req.query_params.get("after", "-1"))
        except ValueError:
            after = -1
        if ws := await _workspace(req):
            ws.polled = time.monotonic()
            if after < 0:
                return _sec_headers(JSONResponse({"events": [], "seq": ws.bus.pos}))
            batch = ws.bus.after(after)
            seq = max([e["pos"] for e in batch], default=min(after, ws.bus.pos))
            return _sec_headers(JSONResponse(
                {"events": [_compact_event_dict(e) for e in batch], "seq": seq}))
        if after < 0:
            return _sec_headers(JSONResponse({"events": [], "seq": event_seq}))
        batch = [ev for seq_id, ev in event_ring if seq_id > after]
        return _sec_headers(JSONResponse({"events": batch, "seq": event_seq}))

    def _stash_audio_clip(b64_wav: str) -> str | None:
        try:
            raw = base64.b64decode(b64_wav)
        except Exception:
            return None
        if not raw:
            return None
        now_t = time.monotonic()
        while audio_clips and (len(audio_clips) >= 300 or (now_t - next(iter(audio_clips.values()))[0]) > 300.0):
            audio_clips.popitem(last=False)
        cid = secrets.token_urlsafe(12)
        audio_clips[cid] = (now_t, raw)
        return f"/api/audio/{cid}"

    def _compact_event_dict(ev: dict) -> dict:
        b64 = ev.get("wav")
        if isinstance(b64, str) and len(b64) > 16_000:
            clip_url = _stash_audio_clip(b64)
            if clip_url:
                ev = dict(ev)
                ev.pop("wav", None)
                ev["audio_url"] = clip_url
        return ev

    async def api_audio_clip(req: Request) -> Response:
        cid = req.path_params["cid"]
        entry = audio_clips.get(cid)
        if not entry:
            return JSONResponse({"message": "Audio clip expired."}, status_code=404)
        _, raw = entry
        return _sec_headers(Response(
            content=raw,
            status_code=200,
            media_type="audio/wav",
            headers={"Content-Length": str(len(raw))},
        ))

    async def api_job_poll(req: Request) -> Response:
        jid = req.path_params["jid"]
        job = async_jobs.get(jid)
        if not job:
            return _sec_headers(JSONResponse({"events": [], "cursor": 0, "done": True, "missing": True}, status_code=404))
        try:
            after = max(0, int(req.query_params.get("after", "0")))
        except ValueError:
            after = 0
        # Short long-poll (max 2.2s) so response always completes well under tunnel timeouts
        deadline = time.monotonic() + 2.2
        while len(job["events"]) <= after and not job["done"]:
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            job["notify"].clear()
            try:
                await asyncio.wait_for(job["notify"].wait(), timeout=min(rem, 0.5))
            except asyncio.TimeoutError:
                pass
        batch = job["events"][after:]
        new_cursor = after + len(batch)
        return _sec_headers(JSONResponse({
            "events": batch,
            "cursor": new_cursor,
            "done": bool(job["done"] and new_cursor >= len(job["events"])),
        }))

    async def api_job_cancel(req: Request) -> Response:
        if not _same_origin(req):
            return JSONResponse({"message": "Not allowed"}, status_code=403)
        jid = req.path_params["jid"]
        job = async_jobs.get(jid)
        if job:
            t = job.get("task")
            if t and not t.done():
                t.cancel()
            job["done"] = True
            job["notify"].set()
            if job["path"] == "/api/turn":
                # Closing the connection is noticed only when the agent next
                # says something; this stops the model now.
                base = job["owner"].url if job["owner"] else ""
                try:
                    await http_client.post(base + "/api/turn/cancel", json={"turn": jid}, timeout=5)
                except httpx.HTTPError:
                    pass
        return _sec_headers(JSONResponse({"ok": True}))

    def _visitor_id(req: Request) -> str:
        ip = req.client.host if req.client else "unknown"
        if trust_proxy:
            xff = req.headers.get("X-Forwarded-For", "")
            if xff:
                ip = xff.split(",")[0].strip()
        return hashlib.sha256(f"{salt}:{ip}".encode()).hexdigest()[:16]

    def _spent_today() -> float:
        prefix = datetime.now(IST).strftime("%Y-%m-%d")
        return sum(e["inr"] for e in ledger.entries()
                   if str(e.get("at", "")).startswith(prefix))

    def _check_daily_cap(reserve: float = 0.5, req: Request | None = None) -> str | None:
        try:
            ledger.check(reserve)
        except Exception as exc:
            return str(exc)
        if daily_cap_inr > 0 and (_spent_today() + reserve > daily_cap_inr):
            return "Today's demo budget has been reached. Please try again tomorrow."
        if visitor_turns > 0 and req is not None:
            today = datetime.now(IST).strftime("%Y-%m-%d")
            key = (today, _visitor_id(req))
            if visitor_counts[key] >= visitor_turns:
                return f"Visitor daily limit reached ({visitor_turns} turns/day)."
            visitor_counts[key] += 1
        return None

    def _same_origin(req: Request) -> bool:
        if req.headers.get("X-Voice-Agent") != "1":
            return False
        return _ours(req.headers)

    def _sec_headers(resp: Response) -> Response:
        resp.headers["X-Content-Type-Options"] = "nosniff"
        if os.environ.get("HF_SPACE") == "1":
            resp.headers["Content-Security-Policy"] = (
                "frame-ancestors 'self' https://huggingface.co https://*.hf.space"
            )
        else:
            resp.headers["X-Frame-Options"] = "SAMEORIGIN"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Cache-Control"] = "no-store"
        return resp

    async def index_page(req: Request) -> Response:
        return _page(req, APP_PAGE if APP_PAGE.is_file() else TERMINAL_PAGE)

    async def terminal_page(req: Request) -> Response:
        return _page(req, TERMINAL_PAGE)

    async def classic_page(req: Request) -> Response:
        return _page(req, CLASSIC_PAGE)

    async def duplex_asset(req: Request) -> Response:
        return FileResponse(STATIC_DIR / "duplex.js", media_type="application/javascript; charset=utf-8")

    async def orb_asset(req: Request) -> Response:
        return FileResponse(STATIC_DIR / "neural-orb.js", media_type="application/javascript; charset=utf-8")

    async def i18n_asset(req: Request) -> Response:
        return FileResponse(STATIC_DIR / "i18n.js", media_type="application/javascript; charset=utf-8")

    async def logo_asset(req: Request) -> Response:
        return FileResponse(STATIC_DIR / "logo.png", media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})

    async def icon192_asset(req: Request) -> Response:
        return FileResponse(STATIC_DIR / "icon-192.png", media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})

    async def favicon_asset(req: Request) -> Response:
        return FileResponse(STATIC_DIR / "favicon.png", media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})

    async def manifest_asset(req: Request) -> Response:
        return FileResponse(STATIC_DIR / "manifest.webmanifest", media_type="application/manifest+json; charset=utf-8")

    async def vendor_asset(req: Request) -> Response:
        name = req.path_params["name"]
        if name not in ("xterm.js", "xterm.css", "addon-fit.js", "addon-unicode11.js"):
            return JSONResponse({"message": "Not found"}, status_code=404)
        ctype = "text/css; charset=utf-8" if name.endswith(".css") else "application/javascript; charset=utf-8"
        return FileResponse(VENDOR_DIR / name, media_type=ctype)

    async def ws_terminal(ws: WebSocket) -> None:
        # Browsers let any site open a WebSocket here, with this site's cookies.
        if not _ours(ws.headers):
            return await ws.close(code=4403)
        await ws.accept()
        try:
            own = await _workspace(ws)
        except (NoWorkspace, TooManyVisitors) as exc:
            await ws.send_json({"type": "out", "data":
                                (str(exc) or "Please reload the page to continue.") + "\r\n"})
            return await ws.close(code=4401)

        def number(name: str, usual: int) -> int:
            try:
                return max(10, min(400, int(ws.query_params.get(name, usual))))
            except ValueError:
                return usual

        cols, rows = number("cols", 100), number("rows", 32)
        custom = ws.query_params.get("custom", "")[:4000]
        req_sid = ws.query_params.get("sid", "").strip()
        loop = asyncio.get_running_loop()

        reattached = False
        sess = sessions.get(req_sid) if req_sid else None
        if (sess is not None and not sess._closed and not sess.exited
                and sess.workspace is own):
            reattached = True
            if sess._detach_timer is not None:
                sess._detach_timer.cancel()
                sess._detach_timer = None
            sess.ws = ws
            sess.last_active = time.monotonic()
        else:
            sess = sessions.create(custom_instructions=custom, cols=cols, rows=rows,
                                   workspace=own)
            sess.ws = ws
            sess.start_reader(loop, on_exit=lambda sid: sessions.remove(sid))

        await ws.send_json({"type": "session", "sid": sess.sid, "reattached": reattached})

        if reattached:
            replay = sess.replay_text()
            if replay:
                await ws.send_json({"type": "out", "data": replay})
            # Force a clean SIGWINCH repaint after re-attach on mobile/desktop
            sess._last_size = (0, 0)
            sess.resize(cols, rows)

        try:
            while True:
                msg = await ws.receive_json()
                sess.last_active = time.monotonic()
                kind = msg.get("type")
                if kind == "in":
                    sess.write(str(msg.get("data", "")).encode("utf-8"))
                elif kind == "resize":
                    sess.resize(msg.get("cols", 100), msg.get("rows", 32))
                elif kind == "ping":
                    await ws.send_json({"type": "pong"})
        except (WebSocketDisconnect, Exception):
            pass
        finally:
            if sess.ws is ws:
                sess.ws = None
            if sess.exited:
                sessions.remove(sess.sid)
            elif not sess._closed:
                # Keep PTY alive for 90s so mobile app-switch / screen-lock /
                # Wi-Fi handoff seamlessly re-attaches without losing the session!
                def _reap(sid=sess.sid):
                    s = sessions.get(sid)
                    if s is not None and s.ws is None:
                        sessions.remove(sid)
                sess._detach_timer = loop.call_later(90.0, _reap)

    # --- Internal Audio Bridge (called only by localhost sarvam_voice.tui) ---
    async def _verify_bridge(req: Request) -> PtySession | None:
        client_host = req.client.host if req.client else ""
        if client_host not in ("127.0.0.1", "::1", "localhost"):
            return None
        sess = sessions.get(req.path_params["sid"])
        if sess is None or req.headers.get("X-Bridge-Token") != sess.token:
            return None
        return sess

    async def bridge_speak(req: Request) -> Response:
        sess = await _verify_bridge(req)
        if sess is None:
            return JSONResponse({"message": "Forbidden"}, status_code=403)
        wav = await req.body()
        spoken_text = ""
        raw_b64 = req.headers.get("X-Spoken-Text-B64", "").strip()
        if raw_b64:
            try:
                spoken_text = base64.b64decode(raw_b64).decode("utf-8", errors="ignore")
            except Exception:
                spoken_text = ""
        if wav:
            await sess.send_ws({
                "type": "audio_wav",
                "wav": base64.b64encode(wav).decode("ascii"),
                "text": spoken_text,
            })
        return JSONResponse({"ok": True})

    async def bridge_speak_local(req: Request) -> Response:
        sess = await _verify_bridge(req)
        if sess is None:
            return JSONResponse({"message": "Forbidden"}, status_code=403)
        body = await req.json()
        await sess.send_ws({
            "type": "audio_local",
            "text": body.get("text", ""),
            "language": body.get("language", "en-IN"),
        })
        return JSONResponse({"ok": True})

    async def bridge_stop(req: Request) -> Response:
        sess = await _verify_bridge(req)
        if sess is None:
            return JSONResponse({"message": "Forbidden"}, status_code=403)
        await sess.send_ws({"type": "audio_stop"})
        return JSONResponse({"ok": True})

    async def bridge_mic_toggle(req: Request) -> Response:
        sess = await _verify_bridge(req)
        if sess is None:
            return JSONResponse({"message": "Forbidden"}, status_code=403)
        body = await req.json()
        await sess.send_ws({"type": "mic_toggle", "action": body.get("action", "toggle")})
        return JSONResponse({"ok": True})

    # --- Browser Voice & Upload Endpoints for the OVAT Terminal ---
    def _terminal(req: Request, own: Workspace | None) -> PtySession | None:
        sess = sessions.get(req.headers.get("X-Session-Id", "").strip())
        return sess if sess is not None and sess.workspace is own else None

    async def api_tui_listen(req: Request) -> Response:
        if not _same_origin(req):
            return JSONResponse({"message": "Not allowed"}, status_code=403)
        own = await _workspace(req)
        sess = _terminal(req, own)
        if sess is None:
            return JSONResponse({"message": "Terminal session not connected."}, status_code=400)
        err = _check_daily_cap(0.5, req=req)
        if err:
            return JSONResponse({"message": err}, status_code=429)
        wav = await req.body()
        if not 0 < len(wav) <= MAX_AUDIO_BYTES:
            return JSONResponse({"message": "Recording too long or empty."}, status_code=413)
        try:
            r = await http_client.post((own.url if own else "") + "/api/listen", content=wav)
        except httpx.HTTPError:
            return JSONResponse({"message": "Voice server unreachable."}, status_code=503)
        if r.status_code != 200:
            return JSONResponse(r.json() if r.content else {"message": "STT failed."}, status_code=r.status_code)
        heard = r.json()
        text = (heard.get("text") or "").strip()
        if not text:
            return JSONResponse({"text": "", "language": heard.get("language"), "injected": False})
        # If 1+ images were uploaded right before speaking, instruct OVAT to inspect all of them!
        prompt = text
        attached_names: list[str] = []
        if sess.pending_images:
            imgs = list(sess.pending_images)
            sess.pending_images.clear()
            attached_names = [im["name"] for im in imgs]
            if len(imgs) == 1:
                prompt = (
                    f"{text} [Attached image file: {imgs[0]['path']} — call "
                    f"explain_image_file on this path to answer, or read_bill if it is a bill]"
                )
            else:
                paths_str = ", ".join(im["path"] for im in imgs)
                prompt = (
                    f"{text} [Attached {len(imgs)} images: {paths_str} — call "
                    f"explain_multiple_images with these paths to inspect and compare them]"
                )
        await sess.inject_spoken_line(prompt)
        return JSONResponse({
            "text": text,
            "language": heard.get("language"),
            "engine": heard.get("engine", "saaras"),
            "attached": ", ".join(attached_names) if attached_names else None,
            "injected": True,
        })

    async def api_tui_upload(req: Request) -> Response:
        if not _same_origin(req):
            return JSONResponse({"message": "Not allowed"}, status_code=403)
        own = await _workspace(req)
        sess = _terminal(req, own)
        data = await req.body()
        if not 0 < len(data) <= MAX_UPLOAD_BYTES:
            return JSONResponse({"message": "File must be under 250 MB."}, status_code=413)
        filename = req.headers.get("X-Upload-Filename", "upload")
        mime = (req.headers.get("Content-Type") or "application/octet-stream").split(";")[0].strip()

        # Always route through the voice server's unified /api/upload so BookLibrary
        # records every PDF, text book, and image in books.db for OVAT's MCP tools.
        # Works even if mobile backgrounded the WebSocket while picking a file!
        try:
            r = await http_client.post(
                (own.url if own else "") + "/api/upload",
                content=data,
                headers={"X-Upload-Filename": filename, "Content-Type": mime},
            )
        except httpx.HTTPError:
            return JSONResponse({"message": "Voice server unreachable."}, status_code=503)
        if r.status_code != 200:
            try:
                err_body = r.json()
            except Exception:
                err_body = {"message": r.text[:200] or "Upload failed."}
            return JSONResponse(err_body, status_code=r.status_code)
        info = r.json()
        if sess is not None and info.get("kind") == "image" and info.get("path"):
            sess.pending_images.append({
                "path": info["path"],
                "name": info.get("filename", filename),
                "mime": info.get("mime", "image/jpeg"),
            })
            if len(sess.pending_images) > 6:
                del sess.pending_images[:-6]
            info["queued"] = len(sess.pending_images)
        return JSONResponse(info)

    async def api_tui_inject(req: Request) -> Response:
        if not _same_origin(req):
            return JSONResponse({"message": "Not allowed"}, status_code=403)
        own = await _workspace(req)
        sess = _terminal(req, own)
        if sess is None:
            return JSONResponse({"message": "Terminal session not connected."}, status_code=400)
        body = await req.json()
        text = (body.get("text") or "").strip()[:1000]
        if not text:
            return JSONResponse({"message": "Empty prompt."}, status_code=400)
        if sess.pending_images and body.get("use_pending", True):
            imgs = list(sess.pending_images)
            sess.pending_images.clear()
            if len(imgs) == 1:
                text = (
                    f"{text} [Attached image file: {imgs[0]['path']} — call "
                    f"explain_image_file on this path to answer, or read_bill if it is a bill]"
                )
            else:
                paths_str = ", ".join(im["path"] for im in imgs)
                text = (
                    f"{text} [Attached {len(imgs)} images: {paths_str} — call "
                    f"explain_multiple_images with these paths to inspect and compare them]"
                )
        await sess.inject_spoken_line(text)
        return JSONResponse({"ok": True})

    async def api_tui_upload_clear(req: Request) -> Response:
        if not _same_origin(req):
            return JSONResponse({"message": "Not allowed"}, status_code=403)
        sess = _terminal(req, await _workspace(req))
        if sess:
            sess.pending_images.clear()
        return JSONResponse({"ok": True})

    async def api_status(req: Request) -> Response:
        try:
            token = req.cookies.get(COOKIE, "")
            own = (await _workspace(req) if TOKEN.fullmatch(token)
                   and req.headers.get("X-Voice-Agent") == "1" else None)
            r = await http_client.get((own.url if own else "") + "/api/status")
            data = r.json()
        except Exception:
            data = {"model": "sarvam-105b", "mode": "online"}
        data["spent"] = round(ledger.spent(), 2)
        data["cap"] = daily_cap_inr if daily_cap_inr > 0 else ledger.cap
        data["local_available"] = local_available
        data["web_tui"] = True
        return _sec_headers(JSONResponse(data))

    async def api_events(req: Request) -> Response:
        """Proxy SSE stream from internal voice server so proactive reminders speak live."""
        own = await _workspace(req)
        base = own.url if own else voice_server.rstrip("/")

        async def _gen():
            try:
                async with httpx.AsyncClient(timeout=None) as stream_client:
                    async with stream_client.stream(
                        "GET", f"{base}/api/events",
                        headers={"X-Voice-Agent": "1"},
                    ) as resp:
                        async for chunk in resp.aiter_bytes():
                            if own:
                                own.polled = time.monotonic()
                            yield chunk
            except Exception:
                return
        return StreamingResponse(_gen(), media_type="text/event-stream", headers={
            "Cache-Control": "no-store",
        })

    async def _ask(own: Workspace | None, method: str, url: str, body: bytes,
                   headers: dict) -> httpx.Response:
        if own is None:
            return await http_client.request(method, url, content=body, headers=headers)
        own.busy += 1                   # not closed while it works
        try:
            return await http_client.request(method, url, content=body, headers=headers)
        finally:
            own.busy -= 1
            own.touch()

    async def api_proxy(req: Request) -> Response:
        """Proxy safe endpoints for Scan Bill and the backup /classic UI."""
        path = req.url.path
        if req.method != "GET" and not _same_origin(req):
            return JSONResponse({"message": "Not allowed"}, status_code=403)
        if path in ("/api/bill", "/api/turn", "/api/vision", "/api/vault/chat", "/api/vault/chat/stream", "/api/tasks/ai",
                    "/api/voice-note"):
            # A voice note: up to 1,000 characters, translated and then spoken.
            err = _check_daily_cap({"/api/bill": 1.0, "/api/voice-note": 4.0}.get(path, 0.5), req=req)
            if err:
                return JSONResponse({"message": err}, status_code=429)
        fwd_headers = {"X-Voice-Agent": "1"}
        for h in ("Content-Type", "X-Bill-Filename", "X-Bill-Language",
                  "X-Upload-Filename", "X-Book-Filename", "X-Vision-Question",
                  "X-Custom-Instructions-B64", "X-Dictate-Language", "X-Auto-Type",
                  "X-Thinking-Mode", "X-Language"):
            if h in req.headers:
                fwd_headers[h] = req.headers[h]
        own = await _workspace(req)
        base = own.url if own else voice_server.rstrip("/")
        body = await req.body()
        qs = f"?{req.url.query}" if req.url.query else ""

        # Tunnel-proof Async Job mode (`X-Async-Job: 1`) for slow AI calls
        # (/api/vault/chat, /api/tasks/ai, /api/bill, /api/translate, /api/vision):
        # returns {job_id} in <15ms so Serveo NEVER 502-kills calls taking >5s!
        if req.headers.get("X-Async-Job") == "1":
            jid, job = _new_job(own, path)

            async def _run_proxy_job():
                try:
                    r = await _ask(own, req.method, base + path + qs, body, fwd_headers)
                    try:
                        data = r.json()
                    except Exception:
                        data = {"message": r.text[:400] or f"HTTP {r.status_code}"}
                    job["events"].append({"type": "result", "status": r.status_code, "data": data})
                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    job["events"].append({"type": "result", "status": 502, "data": {"message": str(exc)}})
                finally:
                    job["done"] = True
                    job["notify"].set()

            job["task"] = asyncio.create_task(_run_proxy_job())
            return _sec_headers(JSONResponse({"job_id": jid}))

        r = await _ask(own, req.method, base + path + qs, body, fwd_headers)
        resp_headers = {}
        if "content-disposition" in r.headers:
            resp_headers["Content-Disposition"] = r.headers["content-disposition"]
        return _sec_headers(Response(
            content=r.content,
            status_code=r.status_code,
            media_type=r.headers.get("content-type", "application/json"),
            headers=resp_headers,
        ))

    async def api_stream_proxy(req: Request) -> Response:
        """True real-time NDJSON streaming proxy for /api/turn and /api/desktop/skydive.
        Rewrites large inline base64 WAV blobs into out-of-band `/api/audio/<cid>` URLs
        and emits lightweight heartbeats so reverse tunnels (Serveo / Cloudflare) never
        truncate or idle-drop long-running streams."""
        path = req.url.path
        if not _same_origin(req):
            return JSONResponse({"message": "Not allowed"}, status_code=403)
        err = _check_daily_cap(0.5, req=req)
        if err:
            return JSONResponse({"message": err}, status_code=429)
        fwd_headers = {"X-Voice-Agent": "1"}
        for h in ("Content-Type", "X-Custom-Instructions-B64", "X-Mute-TTS", "X-Language", "X-Skydive-Target", "X-Thinking-Mode"):
            if h in req.headers:
                fwd_headers[h] = req.headers[h]
        own = await _workspace(req)
        base = own.url if own else voice_server.rstrip("/")
        body = await req.body()
        qs = f"?{req.url.query}" if req.url.query else ""

        # Tunnel-proof Async Job mode (`X-Async-Job: 1`):
        # Starts the localhost voice/Skydive stream in-process and returns a job_id in <20ms
        # so the browser polls tiny fixed-length JSON batches via `/api/jobs/<jid>?after=N`
        # — 100% immune to Serveo/proxy chunked-stream drops and timeouts!
        if req.headers.get("X-Async-Job") == "1":
            jid, job = _new_job(own, path)

            fwd_headers["X-Turn-Id"] = jid

            async def _run_job():
                if own:
                    own.busy += 1
                try:
                    async with httpx.AsyncClient(timeout=None) as sc:
                        async with sc.stream(
                            req.method, f"{base}{path}{qs}",
                            content=body, headers=fwd_headers,
                        ) as resp:
                            if resp.status_code >= 400:
                                txt = (await resp.aread()).decode("utf-8", errors="ignore")
                                msg = txt[:240] or f"Server error ({resp.status_code})"
                                try:
                                    msg = json.loads(txt).get("message", msg)
                                except Exception:
                                    pass
                                job["events"].append({"type": "error", "message": msg})
                                job["notify"].set()
                                return
                            async for line in resp.aiter_lines():
                                s = line.strip()
                                if not s:
                                    continue
                                try:
                                    ev = _compact_event_dict(json.loads(s))
                                    job["events"].append(ev)
                                    job["notify"].set()
                                except Exception:
                                    continue
                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    job["events"].append({"type": "error", "message": str(exc)})
                finally:
                    if own:
                        own.busy -= 1
                        own.touch()
                    job["done"] = True
                    job["notify"].set()

            job["task"] = asyncio.create_task(_run_job())
            return _sec_headers(JSONResponse({"job_id": jid}))

        def _compact_event_line(raw_line: str) -> bytes:
            s = raw_line.strip()
            if not s:
                return b""
            if len(s) > 20_000 and '"wav"' in s:
                try:
                    ev = _compact_event_dict(json.loads(s))
                    return (json.dumps(ev, ensure_ascii=False) + "\n").encode("utf-8")
                except Exception:
                    pass
            return (s + "\n").encode("utf-8")

        async def _stream():
            q: asyncio.Queue[bytes | None] = asyncio.Queue()

            async def _pump():
                try:
                    async with httpx.AsyncClient(timeout=None) as sc:
                        async with sc.stream(
                            req.method, f"{base}{path}{qs}",
                            content=body, headers=fwd_headers,
                        ) as resp:
                            async for line in resp.aiter_lines():
                                payload = _compact_event_line(line)
                                if payload:
                                    await q.put(payload)
                except Exception as exc:
                    await q.put((json.dumps({"type": "error", "message": str(exc)}) + "\n").encode("utf-8"))
                finally:
                    await q.put(None)

            task = asyncio.create_task(_pump())
            try:
                while True:
                    try:
                        item = await asyncio.wait_for(q.get(), timeout=7.0)
                    except asyncio.TimeoutError:
                        yield b'{"type":"ping"}\n'
                        continue
                    if item is None:
                        break
                    yield item
            finally:
                if not task.done():
                    task.cancel()

        return _sec_headers(StreamingResponse(_stream(), media_type="application/x-ndjson", headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
        }))

    routes = [
        Route("/", index_page),
        Route("/tui", terminal_page),
        Route("/classic", classic_page),
        Route("/static/duplex.js", duplex_asset),
        Route("/static/neural-orb.js", orb_asset),
        Route("/static/i18n.js", i18n_asset),
        Route("/static/logo.png", logo_asset),
        Route("/static/icon-192.png", icon192_asset),
        Route("/static/favicon.png", favicon_asset),
        Route("/static/manifest.webmanifest", manifest_asset),
        Route("/favicon.ico", favicon_asset),
        Route("/static/vendor/{name:str}", vendor_asset),
        WebSocketRoute("/ws/term", ws_terminal),
        Route("/_bridge/{sid:str}/speak", bridge_speak, methods=["POST"]),
        Route("/_bridge/{sid:str}/speak_local", bridge_speak_local, methods=["POST"]),
        Route("/_bridge/{sid:str}/stop", bridge_stop, methods=["POST"]),
        Route("/_bridge/{sid:str}/mic_toggle", bridge_mic_toggle, methods=["POST"]),
        Route("/api/tui/listen", api_tui_listen, methods=["POST"]),
        Route("/api/tui/upload", api_tui_upload, methods=["POST"]),
        Route("/api/tui/upload/clear", api_tui_upload_clear, methods=["POST"]),
        Route("/api/tui/inject", api_tui_inject, methods=["POST"]),
        Route("/api/status", api_status, methods=["GET"]),
        Route("/api/audio/{cid:str}", api_audio_clip, methods=["GET"]),
        Route("/api/jobs/{jid:str}", api_job_poll, methods=["GET"]),
        Route("/api/jobs/{jid:str}/cancel", api_job_cancel, methods=["POST"]),
        Route("/api/events/poll", api_events_poll, methods=["GET"]),
        Route("/api/events", api_events, methods=["GET"]),
        Route("/api/mode", api_proxy, methods=["POST"]),
        Route("/api/prefs", api_proxy, methods=["GET", "POST"]),
        Route("/api/audit", api_proxy, methods=["GET"]),
        Route("/api/audit/export", api_proxy, methods=["GET"]),
        Route("/api/policy", api_proxy, methods=["GET", "POST"]),
        Route("/api/prism/check", api_proxy, methods=["POST"]),
        Route("/api/desktop/status", api_proxy, methods=["GET"]),
        Route("/api/desktop/tabs", api_proxy, methods=["GET"]),
        Route("/api/desktop/screen", api_proxy, methods=["GET"]),
        Route("/api/desktop/annotations", api_proxy, methods=["GET", "POST"]),
        Route("/api/desktop/annotations/clear", api_proxy, methods=["POST"]),
        Route("/api/desktop/action", api_proxy, methods=["POST"]),
        Route("/api/desktop/stop", api_proxy, methods=["POST"]),
        Route("/api/desktop/speed", api_proxy, methods=["POST"]),
        Route("/api/desktop/skydive", api_stream_proxy, methods=["POST"]),
        Route("/api/android/status", api_proxy, methods=["GET"]),
        Route("/api/android/screen", api_proxy, methods=["GET"]),
        Route("/api/android/connect", api_proxy, methods=["POST"]),
        Route("/api/android/action", api_proxy, methods=["POST"]),
        Route("/api/dictate", api_proxy, methods=["POST"]),
        Route("/api/shell", api_proxy, methods=["POST"]),
        Route("/api/listen", api_proxy, methods=["POST"]),
        Route("/api/bill", api_proxy, methods=["POST"]),
        Route("/api/bill/confirm", api_proxy, methods=["POST"]),
        Route("/api/tasks", api_proxy, methods=["GET"]),
        Route("/api/tasks/pending", api_proxy, methods=["GET"]),
        Route("/api/tasks/pending/{aid:int}/confirm", api_proxy, methods=["POST"]),
        Route("/api/tasks/pending/{aid:int}/cancel", api_proxy, methods=["POST"]),
        Route("/api/tasks/ai", api_proxy, methods=["POST"]),
        Route("/api/export", api_proxy, methods=["POST"]),
        Route("/api/vault/chat", api_proxy, methods=["POST"]),
        Route("/api/vault/chat/stream", api_stream_proxy, methods=["POST"]),
        Route("/api/memories", api_proxy, methods=["GET", "POST"]),
        Route("/api/memories/{mid:str}/delete", api_proxy, methods=["POST"]),
        Route("/api/books", api_proxy, methods=["GET", "POST"]),
        Route("/api/books/{bid:int}/delete", api_proxy, methods=["POST"]),
        Route("/api/uploads", api_proxy, methods=["GET"]),
        Route("/api/uploads/{uid:int}/delete", api_proxy, methods=["POST"]),
        Route("/api/vision/multi", api_proxy, methods=["POST"]),
        Route("/api/todos", api_proxy, methods=["POST"]),
        Route("/api/todos/{tid:int}/edit", api_proxy, methods=["POST"]),
        Route("/api/todos/{tid:int}/move", api_proxy, methods=["POST"]),
        Route("/api/todos/{tid:int}/delete", api_proxy, methods=["POST"]),
        Route("/api/reminders", api_proxy, methods=["POST"]),
        Route("/api/reminders/{rid:int}/edit", api_proxy, methods=["POST"]),
        Route("/api/reminders/{rid:int}/done", api_proxy, methods=["POST"]),
        Route("/api/reminders/{rid:int}/delete", api_proxy, methods=["POST"]),
        Route("/api/translate", api_proxy, methods=["POST"]),
        Route("/api/voice-note", api_proxy, methods=["POST"]),
        Route("/api/drafts", api_proxy, methods=["POST"]),
        Route("/api/drafts/{did:int}/edit", api_proxy, methods=["POST"]),
        Route("/api/drafts/{did:int}/delete", api_proxy, methods=["POST"]),
        Route("/api/done/{tid:int}", api_proxy, methods=["POST"]),
        Route("/api/remind/{rid:int}", api_proxy, methods=["POST"]),
        Route("/api/turn", api_stream_proxy, methods=["POST"]),
        Route("/api/reset", api_proxy, methods=["POST"]),
        Route("/api/context", api_proxy, methods=["POST"]),
        Route("/api/upload", api_proxy, methods=["POST"]),
        Route("/api/upload/clear", api_proxy, methods=["POST"]),
    ]

    @asynccontextmanager
    async def _lifespan(_app):
        nonlocal sse_pump_task
        if workspaces is None:
            sse_pump_task = asyncio.create_task(_pump_voice_events())
        try:
            yield
        finally:
            if sse_pump_task and not sse_pump_task.done():
                sse_pump_task.cancel()
            sessions.close_all()
            await http_client.aclose()

    app = Starlette(routes=routes, lifespan=_lifespan, exception_handlers={
        NoWorkspace: _no_workspace, TooManyVisitors: _no_workspace})
    return app, sessions


def main() -> None:
    load_dotenv(ROOT / ".env")
    host = os.environ.get("WEB_TUI_HOST", "127.0.0.1")
    port = int(os.environ.get("WEB_TUI_PORT") or os.environ.get("PORT") or os.environ.get("DEMO_PORT") or DEFAULT_PORT)
    daily_cap = float(os.environ.get("DEMO_DAILY_CAP_INR", DEFAULT_DAILY_CAP))
    visitor_turns = int(os.environ.get("DEMO_VISITOR_TURNS", "0"))
    trust_proxy = os.environ.get("DEMO_TRUST_PROXY", "0") == "1"
    external_server = os.environ.get("SARVAM_VOICE_SERVER", "").strip()
    wf_env = os.environ.get("WEB_TUI_WORKFLOW", "").strip()
    base_workflow = Path(wf_env) if wf_env else (ROOT / "workflow-pro.yml")

    # Optional clean data dir (used in Docker / Hugging Face Spaces so no host DB leaks)
    data_dir = os.environ.get("SASAYAKU_DATA_DIR", "").strip()
    if data_dir:
        dp = Path(data_dir)
        dp.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("VOICE_TASKS_DB", str(dp / "tasks.db"))
        os.environ.setdefault("VOICE_BOOKS_DB", str(dp / "books.db"))
        os.environ.setdefault("VOICE_BOOKS_DIR", str(dp / "books_data"))
        os.environ.setdefault("SARVAM_LEDGER_PATH", str(dp / "credits.jsonl"))
        os.environ.setdefault("CHROME_PROFILE_DIR", str(dp / "chrome_profile"))

    embedded_httpd = None
    watcher = None
    workspaces = None
    if external_server:
        voice_server = external_server
        ledger_path = os.environ.get("SARVAM_LEDGER_PATH", "").strip()
        ledger = Ledger(Path(ledger_path)) if ledger_path else Ledger()
        local_available = True
    else:
        voice_port = int(os.environ.get("WEB_TUI_VOICE_PORT", DEFAULT_INTERNAL_VOICE_PORT))
        embedded_httpd, ledger, _, watcher = _start_embedded_voice_server(
            voice_port, forced_offline=is_offline_forced(sys.argv[1:]),
            remind=not _is_public_sandbox(),
        )
        voice_server = f"http://127.0.0.1:{voice_port}"
        local_available = (ROOT / "models" / "sarvam-30b-int4-ov").is_dir()

        if _is_public_sandbox():        # strangers: a workspace for each
            key, shared = os.environ["SARVAM_API_KEY"].strip(), Shared()
            workspaces = Workspaces(
                Path(data_dir or ROOT / "work" / "public-data") / "workspaces",
                lambda wid, folder: start_workspace(
                    wid, folder, key, ledger, shared, base_workflow,
                    _build_runtime_workflow))

    bridge_base = f"http://127.0.0.1:{port}"
    app, sessions = create_app(
        voice_server=voice_server,
        bridge_base_url=bridge_base,
        base_workflow=base_workflow,
        ledger=ledger,
        daily_cap_inr=daily_cap,
        visitor_turns=visitor_turns,
        trust_proxy=trust_proxy,
        local_available=local_available,
        workspaces=workspaces,
    )
    cap_label = f"daily cap Rs {daily_cap:.0f}" if daily_cap > 0 else f"ledger cap Rs {ledger.cap:.0f}"
    print(
        f"Sasayaku OVAT Browser Terminal ready on http://{host}:{port} "
        f"(voice server: {voice_server}, {cap_label})",
        flush=True,
    )
    _minimize_windows_consoles()
    try:
        uvicorn.run(app, host=host, port=port, log_level="warning")
    finally:
        sessions.close_all()
        if workspaces is not None:
            workspaces.close()
        if watcher is not None:
            watcher.stop()
        if embedded_httpd is not None:
            embedded_httpd.shutdown()


def _minimize_windows_consoles() -> None:
    """Keep the Windows desktop spotless for Skydive by minimizing background
    cmd.exe / PowerShell / Windows Terminal windows into the taskbar (never kills them)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        user32 = ctypes.windll.user32
        WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        buf = ctypes.create_unicode_buffer(256)
        SW_MINIMIZE = 6
        CONSOLE_CLASSES = {"ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS"}

        def _cb(hwnd, _lparam):
            if user32.IsWindowVisible(hwnd) and not user32.IsIconic(hwnd):
                user32.GetClassNameW(hwnd, buf, 256)
                if buf.value in CONSOLE_CLASSES:
                    user32.ShowWindow(hwnd, SW_MINIMIZE)
            return True

        user32.EnumWindows(WNDENUMPROC(_cb), 0)
    except Exception:
        pass


if __name__ == "__main__":
    main()
