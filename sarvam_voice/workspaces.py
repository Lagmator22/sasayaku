"""One private Sasayaku for each person who opens the public link.

Until now everybody shared one: the same chat, the same memory, to-dos and
Vault, and one turn at a time for all. Now a cookie leads each browser to its
own workspace: its own folder of files, its own agent and its own voice server
on a local port. Only the spending cap and the local models are shared.

A workspace costs a few seconds to start, so some are kept ready for the next
visitor. One that nobody used for a while is closed; its files stay, and it is
started again when its owner comes back.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

COOKIE = "sasayaku_ws"
TOKEN = re.compile(r"[A-Za-z0-9_-]{32,64}")
MAX_OPEN = int(os.environ.get("WORKSPACES_MAX", "14"))
SPARES = int(os.environ.get("WORKSPACES_SPARE", "2"))
IDLE_S = 20 * 60
NEW_PER_MINUTE = 30


class TooManyVisitors(RuntimeError):
    pass


@dataclass
class Workspace:
    """A running voice server and what belongs to it."""
    id: str
    folder: Path
    url: str
    bus: object
    env: dict[str, str]
    stop: Callable[[], None]
    used: float = field(default_factory=time.monotonic)
    polled: float = float("-inf")       # when a page last asked for events
    busy: int = 0                       # requests and terminals in progress

    def touch(self) -> None:
        self.used = time.monotonic()


def folder_env(folder: Path) -> dict[str, str]:
    """Where the tools of one workspace keep their files."""
    return {
        "VOICE_TASKS_DB": str(folder / "tasks.db"),
        "VOICE_BOOKS_DB": str(folder / "books.db"),
        "VOICE_BOOKS_DIR": str(folder / "books_data"),
        "CHROME_PROFILE_DIR": str(folder / "chrome_profile"),
        "SASAYAKU_DATA_DIR": str(folder),
    }


class Workspaces:
    def __init__(self, root: Path, start: Callable[[str, Path], Workspace],
                 most: int = MAX_OPEN, spares: int = SPARES):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._start, self._most, self._spares = start, most, spares
        self._book = self.root / "visitors.json"
        self._lock = threading.Lock()
        self._opening: dict[str, threading.Lock] = {}
        self._open: dict[str, Workspace] = {}
        self._new: list[float] = []
        self._closed = False
        self._wake = threading.Event()
        # Only a hash of each cookie is kept: this file opens nobody's data.
        self._owner: dict[str, str] = {}
        if self._book.is_file():
            try:
                self._owner = json.loads(self._book.read_text(encoding="utf-8"))
            except ValueError:
                print("visitors.json is damaged: visitors start fresh", file=sys.stderr)
        owned = set(self._owner.values())
        self._ready = [p.name for p in sorted(self.root.glob("w_*"))
                       if p.is_dir() and p.name not in owned][:spares]
        threading.Thread(target=self._tend, daemon=True, name="workspaces").start()

    # -- visitors ------------------------------------------------------------

    @staticmethod
    def new_token() -> str:
        return secrets.token_urlsafe(32)

    def of(self, token: str) -> Workspace:
        """This visitor's workspace, started if need be. May take seconds."""
        if not TOKEN.fullmatch(token or ""):
            raise ValueError("not a workspace token")
        key = hashlib.sha256(token.encode()).hexdigest()
        with self._lock:
            wid = self._owner.get(key)
            if wid is None:
                now = time.monotonic()
                self._new = [t for t in self._new if now - t < 60]
                if len(self._new) >= NEW_PER_MINUTE:
                    raise TooManyVisitors("Many people are joining right now. "
                                          "Please try again in a minute.")
                self._new.append(now)
                wid = self._ready.pop(0) if self._ready else f"w_{secrets.token_hex(8)}"
                self._owner[key] = wid
                part = self._book.with_suffix(".tmp")
                part.write_text(json.dumps(self._owner), encoding="utf-8")
                part.replace(self._book)
                self._wake.set()                # another spare, please
        ws = self._get(wid)
        ws.touch()
        return ws

    def _get(self, wid: str) -> Workspace:
        with self._lock:
            if ws := self._open.get(wid):
                return ws
            opening = self._opening.setdefault(wid, threading.Lock())
        with opening:                           # a page asks ten things at once
            with self._lock:
                if ws := self._open.get(wid):
                    return ws
            folder = self.root / wid
            folder.mkdir(parents=True, exist_ok=True)
            ws = self._start(wid, folder)
            with self._lock:
                self._open[wid] = ws
                self._opening.pop(wid, None)
        return ws

    # -- housekeeping --------------------------------------------------------

    def _tend(self) -> None:
        while not self._closed:
            try:
                self._make_room()
                with self._lock:
                    missing = self._spares - len(self._ready)
                    cold = [w for w in self._ready if w not in self._open]
                if cold:
                    self._get(cold[0])
                    continue
                if missing > 0:
                    wid = f"w_{secrets.token_hex(8)}"
                    self._get(wid)
                    with self._lock:
                        self._ready.append(wid)
                    continue
            except Exception as exc:
                print(f"workspace: {type(exc).__name__}: {exc}", file=sys.stderr)
            self._wake.wait(30)
            self._wake.clear()

    def _make_room(self) -> None:
        now = time.monotonic()
        with self._lock:
            idle = sorted((w for w in self._open.values()
                           if not w.busy and w.id not in self._ready
                           and now - w.polled > 60),
                          key=lambda w: w.used)
            extra = len(self._open) - self._most
            leaving = [w for i, w in enumerate(idle)
                       if i < extra or now - w.used > IDLE_S]
            for w in leaving:
                del self._open[w.id]
        for w in leaving:
            w.stop()

    def close(self) -> None:
        self._closed = True
        self._wake.set()
        with self._lock:
            leaving, self._open = list(self._open.values()), {}
        for w in leaving:
            w.stop()


class Shared:
    """The parts all workspaces use together: the models on this machine."""

    def __init__(self):
        from sarvam_voice.local_speech import LocalWhisper
        self.whisper = LocalWhisper()
        # Kept open between turns. By default a connection is dropped after five
        # quiet seconds, and every spoken turn then paid for three new ones.
        self.http = httpx.Client(
            timeout=httpx.Timeout(300, connect=15, pool=30),
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=30,
                                keepalive_expiry=240))
        self._model = None
        self._lock = threading.Lock()

    def local_llm(self) -> "Shared":
        return self

    def chat(self, messages, tools=None, **kwargs):
        """Sarvam-30B, one answer at a time: there is one GPU."""
        from sarvam_voice.gateway import Gateway
        with self._lock:
            if self._model is None:
                self._model = Gateway._load()
            return self._model.chat(messages, tools)


def start_workspace(wid: str, folder: Path, key: str, ledger, shared: Shared,
                    base_workflow: Path, build_workflow) -> Workspace:
    """A voice server of its own for `folder`, on a free local port."""
    from sarvam_voice import server
    from sarvam_voice.agent import VoiceAgent
    from sarvam_voice.audit import EnterpriseAuditLog
    from sarvam_voice.books import BookLibrary, VisionExplainer, shelf
    from sarvam_voice.doc_ai import BillExtractor
    from sarvam_voice.gateway import Gateway
    from sarvam_voice.local_speech import ModeState, OfflineAwareSpeech
    from sarvam_voice.own_voice import OwnVoice
    from sarvam_voice.prism import PrismClient
    from sarvam_voice.speech import SarvamSpeech, early_voice
    from sarvam_voice.swarm_voice import ReminderWatcher, VoiceEventBus
    from sarvam_voice.tasks import TaskStore
    from sarvam_voice.translate import Translator

    http = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    http.daemon_threads = True
    port = http.server_address[1]
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    url = f"http://127.0.0.1:{port}"
    env = folder_env(folder)
    server.LOCAL_HOSTS.update(hosts)
    try:
        mode = ModeState()
        online = SarvamSpeech(key, ledger, client=shared.http)
        speech = OfflineAwareSpeech(online, mode, local_stt=shared.whisper)
        store = TaskStore(env["VOICE_TASKS_DB"])
        books = BookLibrary(env["VOICE_BOOKS_DB"], env["VOICE_BOOKS_DIR"])
        vault = lambda: shelf(books.list_books())  # noqa: E731
        gate = Gateway(key, ledger, mode=mode, store=store, client=shared.http,
                       vault=vault,
                       load_local=shared.local_llm,
                       script=speech.script if early_voice() else None)
        voice = VoiceAgent(speech, ledger, store=store, mode=mode, vault=vault,
                           workflow=build_workflow(base_workflow, url, folder, env=env),
                           get_local_llm=shared.local_llm,
                           extra_env={**env, "SARVAM_VOICE_SERVER": url})
    except BaseException:
        server.LOCAL_HOSTS.difference_update(hosts)
        http.server_close()
        raise
    bus = VoiceEventBus(speech)
    swarm = server._build_swarm(voice, books, bus,
                                chrome_profile=folder / "chrome_profile_agents")

    def stop() -> None:
        watcher.stop()
        swarm.close()
        http.shutdown()
        http.server_close()
        voice.close()
        server.LOCAL_HOSTS.difference_update(hosts)

    ws = Workspace(wid, folder, url, bus, env, stop)
    watcher = ReminderWatcher(store, bus, interval_s=5.0,
                              someone_there=lambda: time.monotonic() - ws.polled < 25)
    http.RequestHandlerClass = server.make_handler(
        voice, gate, mode=mode, books=books, bus=bus, swarm=swarm,
        bill_extractor=BillExtractor(key, ledger), translator=Translator(key, ledger),
        vision=VisionExplainer(key, ledger), prism=PrismClient(key, ledger),
        audit=EnterpriseAuditLog(folder / "enterprise_audit.jsonl"),
        own_voice=OwnVoice(key, ledger, client=shared.http),
        data_dir=folder, shared=True)
    threading.Thread(target=http.serve_forever, daemon=True, name=wid).start()
    watcher.start()
    return ws
