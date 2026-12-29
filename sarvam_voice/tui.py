"""OVAT's terminal app with Sarvam speech: Ctrl+R listens with Saaras, and
Bulbul reads the replies out.

OVAT dictates with a local Whisper model and has an unused place for a voice.
This fills both, and starts the ordinary `ovat agent`. Speech goes through the
voice server, which holds the API key.

    python -m sarvam_voice.tui [workflow.yml]
"""
from __future__ import annotations

import io
import os
import subprocess
import sys
import threading
import wave
from pathlib import Path
from queue import Queue

import httpx
import numpy as np

from sarvam_voice.local_speech import (has_mac_say, is_offline_forced,
                                       mac_say_command)
from sarvam_voice.sandbox import is_public
from sarvam_voice.speech import STREAM_RATE

SERVER = os.environ.get("SARVAM_VOICE_SERVER", "http://localhost:8791")
WEB_AUDIO_URL = os.environ.get("OVAT_WEB_AUDIO_URL", "").strip().rstrip("/")
WEB_AUDIO_TOKEN = os.environ.get("OVAT_WEB_AUDIO_TOKEN", "").strip()
RATE = 16000
client = httpx.Client(base_url=SERVER, headers={"X-Voice-Agent": "1"}, timeout=60)
_state = {"offline": is_offline_forced(), "heard": None}


def _web_audio_post(path: str, *, content: bytes | None = None,
                    json_body: dict | None = None,
                    extra_headers: dict | None = None) -> None:
    if not WEB_AUDIO_URL:
        return
    headers = {"X-Bridge-Token": WEB_AUDIO_TOKEN}
    if extra_headers:
        headers.update(extra_headers)
    try:
        httpx.post(f"{WEB_AUDIO_URL}{path}", content=content, json=json_body,
                   headers=headers, timeout=15)
    except httpx.HTTPError:
        pass


def refresh_mode() -> bool:
    """Sync local mode flag from the voice server's /api/status (bidirectional)."""
    try:
        r = client.get("/api/status", timeout=5)
        if r.status_code == 200:
            _state["offline"] = (r.json().get("mode") == "offline")
    except httpx.HTTPError:
        pass
    return _state["offline"]


def to_wav(audio: np.ndarray) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1), wav.setsampwidth(2), wav.setframerate(RATE)
        wav.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return out.getvalue()


def use_saaras() -> None:
    """Ctrl+R: Saaras in place of Whisper."""
    from ovat.agentic import voice
    from ovat.tui.vibe.cli.voice_manager.voice_manager_port import TranscribeState
    start = voice.VoiceManager.__init__

    def init(self, settings, **options):
        # The pipeline is only a marker: OVAT then does not look for Whisper.
        start(self, settings, **{"pipeline": lambda *_: "saaras",
                                 "interval": 0.3, **options})

    def decode(self, pipe, audio, cancel):
        """OVAT asks again and again while you talk, which is free with a local
        model. Saaras is asked once per phrase: at a pause, or at the end."""
        phrase_over = (self._state == TranscribeState.FLUSHING
                       or self._silent >= RATE * voice.PAUSE_SECONDS
                       or (audio is not None
                           and audio.size >= RATE * voice.HARD_CUT_SECONDS))
        if (audio is None or audio.size < RATE // 4 or not phrase_over
                or float(np.max(np.abs(audio))) < voice.SILENCE_PEAK
                or cancel.is_set()):
            return "", []
        reply = client.post("/api/listen", content=to_wav(audio[:RATE * 29]))
        reply.raise_for_status()
        body = reply.json()
        _state["offline"] = (body.get("mode") == "offline")
        if body.get("language"):
            _state["heard"] = body["language"]
        return body["text"], []

    voice.VoiceManager.__init__ = init
    voice.VoiceManager._decode = decode
    if WEB_AUDIO_URL:
        # In browser-hosted mode, Ctrl+R triggers the user's browser microphone
        # instead of opening the server's local sounddevice input.
        def _web_start(self, *args, **kwargs):
            _web_audio_post("/mic_toggle", json_body={"action": "toggle"})

        def _web_stop(self, *args, **kwargs):
            _web_audio_post("/mic_toggle", json_body={"action": "stop"})

        voice.VoiceManager.start_recording = _web_start
        voice.VoiceManager.stop_recording = _web_stop


def say_where_the_model_runs() -> None:
    """OVAT shows the workflow's device, which is wrong for a remote model,
    and also shows clearly whether online or offline mode is active."""
    from ovat.agentic import session
    describe = session.describe_agent

    def labelled(*args, **kwargs):
        info = describe(*args, **kwargs)
        if refresh_mode():
            info["device"] = "OFFLINE · AI PC GPU (Whisper + Sarvam-30B + Mac say)"
            info["model"] = "sarvam-30b"
        else:
            info["device"] = {
                "sarvam-105b": "Online · Sarvam cloud (Saaras + Bulbul)",
                "sarvam-30b": "Hybrid · AI PC GPU + Sarvam speech",
            }.get(info["model"], info["device"])
        return info

    session.describe_agent = labelled


# Plays raw sound from its input, in a process of its own. Inside OVAT the
# screen and the sound share one Python, and every redraw tore a hole in the
# voice. A third of a second is collected first, to ride out a slow network.
PLAYER = """
import sys
import sounddevice as sd
rate = int(sys.argv[1])
sound = sys.stdin.buffer
with sd.RawOutputStream(samplerate=rate, channels=1, dtype="int16",
                        latency=0.2) as out:
    piece = sound.read(rate * 2 // 3 // 2 * 2)
    while piece:
        out.write(piece[:len(piece) // 2 * 2])
        piece = sound.read(4096)
"""


class BulbulNarrator:
    """OVAT's narrator: collects the reply of a turn and says it."""

    def __init__(self):
        from ovat.tui.vibe.cli.narrator_manager.narrator_manager_port import (
            NarratorState)
        self._states = NarratorState
        self.state = NarratorState.IDLE
        self._listeners: list = []
        self._text = ""
        self._player: subprocess.Popen | None = None

    @property
    def is_playing(self) -> bool:
        return self.state == self._states.SPEAKING

    def _set(self, state) -> None:
        self.state = state
        for listener in tuple(self._listeners):
            try:
                listener.on_narrator_state_change(state)
            except Exception:
                pass                # the screen is closing

    def on_turn_start(self, user_message: str) -> None:
        self.cancel()
        if WEB_AUDIO_URL:
            _web_audio_post("/stop")
            return
        if not _state["offline"]:
            # Started while the model thinks, so it is ready when the reply is.
            self._player = subprocess.Popen(
                [sys.executable, "-c", PLAYER, str(STREAM_RATE)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL)

    def on_user_message(self, message_id: str) -> None:
        pass

    def on_assistant_text(self, content: str) -> None:
        self._text += content

    def on_turn_error(self, message: str) -> None:
        self.cancel()

    def on_turn_cancel(self) -> None:
        self.cancel()

    def on_turn_end(self) -> None:
        text, self._text = self._text.strip(), ""
        if not text:
            self.cancel()
            return
        if WEB_AUDIO_URL:
            threading.Thread(target=self._say_web, args=(text,),
                             daemon=True).start()
            return
        if _state["offline"] or self._player is None:
            self.cancel()
            threading.Thread(target=self._say_local, args=(text,),
                             daemon=True).start()
        else:
            threading.Thread(target=self._say, args=(text, self._player),
                             daemon=True).start()

    def _say_web(self, text: str) -> None:
        """Stream spoken reply sentence-by-sentence to the browser audio bridge so
        playback begins quickly and subsequent chunks are prefetched in parallel."""
        import base64 as _b64
        from concurrent.futures import ThreadPoolExecutor
        import re as _re

        # Fast mode sync so switching 105B <-> Private takes effect immediately
        try:
            r = client.get("/api/status", timeout=1.5)
            if r.status_code == 200:
                _state["offline"] = (r.json().get("mode") == "offline")
        except httpx.HTTPError:
            pass
        if _state["offline"]:
            _web_audio_post("/speak_local", json_body={
                "text": text, "language": _state.get("heard") or "en-IN",
            })
            return
        self._set(self._states.SPEAKING)
        # Split into fast first sentence + remaining chunks for instant TTFA
        parts = [p.strip() for p in _re.split(r"(?<=[.!?।])\s+", text.strip()) if p.strip()]
        if len(parts) <= 1 or len(text) <= 130:
            chunks = [text.strip()]
        else:
            chunks = [parts[0]]
            buf = ""
            for p in parts[1:]:
                if buf and len(buf) + len(p) + 1 > 260:
                    chunks.append(buf)
                    buf = p
                else:
                    buf = f"{buf} {p}".strip() if buf else p
            if buf:
                chunks.append(buf)

        heard = _state.get("heard")

        def _synth_chunk(chunk_text: str) -> tuple[bytes | None, bool]:
            pcm = bytearray()
            try:
                with client.stream("POST", "/api/speak", json={
                        "text": chunk_text, "heard": heard}) as reply:
                    if reply.status_code == 204 or reply.headers.get("X-Voice-Mode") == "offline":
                        _state["offline"] = True
                        return None, True
                    if reply.status_code == 200:
                        for piece in reply.iter_bytes():
                            pcm.extend(piece)
                        return bytes(pcm), False
                    return None, True
            except httpx.HTTPError:
                _state["offline"] = True
                return None, True

        sent_any = False
        fallback = False
        try:
            workers = min(3, len(chunks))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_synth_chunk, c) for c in chunks]
                for idx, fut in enumerate(futures):
                    pcm, failed = fut.result()
                    if failed:
                        fallback = True
                        break
                    if pcm:
                        out = io.BytesIO()
                        with wave.open(out, "wb") as wav:
                            wav.setnchannels(1)
                            wav.setsampwidth(2)
                            wav.setframerate(STREAM_RATE)
                            wav.writeframes(pcm[:len(pcm) // 2 * 2])
                        hdrs = {"Content-Type": "audio/wav"}
                        if idx == 0:
                            hdrs["X-Spoken-Text-B64"] = _b64.b64encode(
                                text.encode("utf-8")
                            ).decode("ascii")
                        _web_audio_post("/speak", content=out.getvalue(), extra_headers=hdrs)
                        sent_any = True
        finally:
            self._set(self._states.IDLE)
        if fallback and not sent_any:
            _web_audio_post("/speak_local", json_body={
                "text": text, "language": heard or "en-IN",
            })

    def _say_local(self, text: str) -> None:
        """Speak offline using macOS built-in `say` (Lekha for Hindi, Vani for Tamil)."""
        cmd = mac_say_command(text, _state.get("heard"))
        if not cmd or not has_mac_say():
            return
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        self._player = proc
        self._set(self._states.SPEAKING)
        try:
            proc.wait()
        finally:
            if proc is self._player:
                self._player = None
                self._set(self._states.IDLE)

    def _fetch(self, text: str, player: subprocess.Popen, sound: Queue,
               fallback: list[bool]) -> None:
        """Takes the sound as fast as it comes. A long reply is ready minutes
        before it has been said, and Sarvam would not wait for the speaker."""
        try:
            with client.stream("POST", "/api/speak", json={
                    "text": text, "heard": _state.get("heard")}) as reply:
                if reply.status_code == 204 or reply.headers.get("X-Voice-Mode") == "offline":
                    _state["offline"] = True
                    fallback.append(True)
                    return
                if reply.status_code == 200:
                    for piece in reply.iter_bytes():
                        if player.poll() is not None:
                            break           # interrupted
                        sound.put(piece)
                else:
                    fallback.append(True)
        except httpx.HTTPError:
            _state["offline"] = True
            fallback.append(True)
        finally:
            sound.put(None)

    def _say(self, text: str, player: subprocess.Popen) -> None:
        sound: Queue = Queue()
        fallback: list[bool] = []
        threading.Thread(target=self._fetch, args=(text, player, sound, fallback),
                         daemon=True).start()
        try:
            while (piece := sound.get()) is not None:
                if not self.is_playing and player is self._player:
                    self._set(self._states.SPEAKING)
                player.stdin.write(piece)
                player.stdin.flush()
            player.stdin.close()
            player.wait()
        except (OSError, ValueError):
            player.kill()                   # interrupted
        finally:
            if player is self._player:
                self._player = None
                self._set(self._states.IDLE)
        if fallback:
            self._say_local(text)

    def cancel(self) -> None:
        self._text = ""
        if WEB_AUDIO_URL:
            _web_audio_post("/stop")
        player, self._player = self._player, None
        if player is not None:
            player.kill()
            player.wait()
        if self.is_playing:
            self._set(self._states.IDLE)

    def sync(self) -> None:
        pass

    def add_listener(self, listener) -> None:
        self._listeners.append(listener)

    def remove_listener(self, listener) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    async def close(self) -> None:
        self.cancel()


# The terminal commands that stay on a shared host: none reads a file of the
# host, starts a program there or edits the workflow.
SAFE_COMMANDS = {"agents", "ask", "branch", "btw", "clear", "compact", "copy", "exit",
                 "find", "help", "mcp", "rename", "resume", "retry", "rewind", "status",
                 "theme", "thinking", "todo", "tools", "trace", "voice", "yolo"}


def keep_visitors_inside() -> None:
    """On a shared host the terminal belongs to a stranger, and OVAT's `!cmd`
    is a real shell. There it runs the voice server's few safe commands
    instead, and commands that load or start host files are gone."""
    from ovat.agentic import session
    from ovat.tui.agent_commands import OvatCommandRegistry
    from ovat.tui.server.methods import host

    # `@name` finds files in the visitor's own folder. Dropped files lie in one
    # folder for the whole machine, so here nothing counts as dropped.
    host._is_dropped = lambda raw: None

    def shell_now(self, command: str) -> None:
        try:
            r = client.post("/api/shell", json={"command": command})
            out = r.json()
        except (httpx.HTTPError, ValueError) as exc:
            out = {"stderr": f"could not run: {type(exc).__name__}", "exit_code": 1}
        text = (out.get("stdout") or "") + (out.get("stderr") or out.get("message") or "")
        for line in text.splitlines():
            self._emit(session.ShellLine(line))
        self._emit(session.ShellDone(command, out.get("exit_code", 1),
                                     (out.get("ms") or 0) / 1000))

    def refused(self, *args, **kwargs):
        self._emit(session.Notice("warn", "This is not available on the shared demo."))

    session.AgentSession._shell_now = shell_now
    session.AgentSession.start_server = refused
    session.AgentSession.switch_workflow = refused
    build = OvatCommandRegistry._build_commands

    def fewer(self):
        return {name: command for name, command in build(self).items()
                if name in SAFE_COMMANDS}

    OvatCommandRegistry._build_commands = fewer


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    args = [a for a in sys.argv[1:] if a != "--offline"]
    forced = is_offline_forced(sys.argv[1:])
    if forced:
        _state["offline"] = True
    try:
        status = client.get("/api/status")
        status.raise_for_status()
        if forced:
            client.post("/api/mode", json={"offline": True}).raise_for_status()
        elif status.json().get("mode") == "offline":
            _state["offline"] = True
    except httpx.HTTPError:
        sys.exit(f"The voice server is not answering at {SERVER}. "
                 f"Start both with scripts/ovat.sh")
    # The workflow says `python`; make that this environment's.
    os.environ["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"
    if is_public():
        keep_visitors_inside()          # stay in the visitor's own folder
    else:
        os.chdir(root)
    use_saaras()
    say_where_the_model_runs()
    from ovat.tui import agent_app
    agent_app._noop_narrator_manager = BulbulNarrator
    if WEB_AUDIO_URL:
        # In browser-hosted xterm.js mode, hide Textual's character-cell scrollbar
        # (whose glyphs zig-zag on Indic/wide Unicode lines); wheel + touch scrolling
        # still scroll the transcript smoothly edge-to-edge.
        agent_app.OvatAgentApp.CSS = (
            (agent_app.OvatAgentApp.CSS or "")
            + "\n* { scrollbar-size: 0 0; }\n"
        )
    from ovat.cli.main import app
    default_wf = "workflow-offline.yml" if _state["offline"] else "workflow-terminal.yml"
    app(["agent", *(args or [default_wf])])


if __name__ == "__main__":
    main()
