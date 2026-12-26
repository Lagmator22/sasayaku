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
import sys
import threading
import wave
from pathlib import Path

import httpx
import numpy as np

SERVER = os.environ.get("SARVAM_VOICE_SERVER", "http://localhost:8791")
RATE = 16000
client = httpx.Client(base_url=SERVER, headers={"X-Voice-Agent": "1"}, timeout=60)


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
        return reply.json()["text"], []

    voice.VoiceManager.__init__ = init
    voice.VoiceManager._decode = decode


def say_where_the_model_runs() -> None:
    """OVAT shows the workflow's device, which is wrong for a remote model."""
    from ovat.agentic import session
    describe = session.describe_agent

    def labelled(*args, **kwargs):
        info = describe(*args, **kwargs)
        info["device"] = {"sarvam-105b": "Sarvam cloud",
                          "sarvam-30b": "AI PC GPU"}.get(info["model"], info["device"])
        return info

    session.describe_agent = labelled


class BulbulNarrator:
    """OVAT's narrator: collects the reply of a turn and says it."""

    def __init__(self):
        from ovat.tui.vibe.cli.narrator_manager.narrator_manager_port import (
            NarratorState)
        self._states = NarratorState
        self.state = NarratorState.IDLE
        self._listeners: list = []
        self._text = ""
        self._turn = 0              # a newer turn silences an older one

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

    def on_user_message(self, message_id: str) -> None:
        pass

    def on_assistant_text(self, content: str) -> None:
        self._text += content

    def on_turn_error(self, message: str) -> None:
        self._text = ""

    def on_turn_cancel(self) -> None:
        self.cancel()

    def on_turn_end(self) -> None:
        text, self._text = self._text.strip(), ""
        if text:
            threading.Thread(target=self._say, args=(text, self._turn),
                             daemon=True).start()

    def _say(self, text: str, turn: int) -> None:
        import sounddevice as sd
        try:
            reply = client.post("/api/speak", json={"text": text})
            if reply.status_code != 200 or turn != self._turn:
                return
            with wave.open(io.BytesIO(reply.content)) as wav:
                rate = wav.getframerate()
                sound = np.frombuffer(wav.readframes(wav.getnframes()), "<i2")
            self._set(self._states.SPEAKING)
            sd.play(sound, rate)
            sd.wait()
        except (httpx.HTTPError, sd.PortAudioError):
            pass                    # the reply is still on the screen
        finally:
            if turn == self._turn:
                self._set(self._states.IDLE)

    def cancel(self) -> None:
        self._turn += 1
        self._text = ""
        if self.is_playing:
            import sounddevice as sd
            sd.stop()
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


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    try:
        client.get("/api/status").raise_for_status()
    except httpx.HTTPError:
        sys.exit(f"The voice server is not answering at {SERVER}. "
                 f"Start both with scripts/ovat.sh")
    # The workflow says `python`; make that this environment's.
    os.environ["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"
    os.chdir(root)
    use_saaras()
    say_where_the_model_runs()
    from ovat.tui import agent_app
    agent_app._noop_narrator_manager = BulbulNarrator
    from ovat.cli.main import app
    app(["agent", *(sys.argv[1:] or ["workflow-terminal.yml"])])


if __name__ == "__main__":
    main()
