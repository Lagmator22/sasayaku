"""Offline speech support: Whisper on the AI PC GPU + Mac `say` voices,
plus shared online/offline mode state with automatic failover."""
from __future__ import annotations

import io
import os
import shutil
import threading
import time
import wave
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import numpy as np

from sarvam_voice.expression import clean
from sarvam_voice.ledger import ROOT
from sarvam_voice.speech import SpeechError, speakable, spoken_language

WHISPER_MODEL = ROOT / "models" / "whisper"
WHISPER_RATE = 16000

# macOS `say` voices for Indian languages (verified via `say -v '?'`).
MAC_VOICES = {
    "hi-IN": "Lekha",
    "mr-IN": "Lekha",
    "ta-IN": "Vani",
    "en-IN": "Rishi",
    "bn-IN": "Piya",
    "te-IN": "Geeta",
    "kn-IN": "Soumya",
}


class OfflineTTSRequired(RuntimeError):
    """Raised when TTS must be spoken locally (e.g. macOS `say`) instead of
    calling Sarvam's Bulbul API."""

    def __init__(self, text: str, language: str):
        super().__init__(f"Offline TTS required ({language})")
        self.text = text
        self.language = language


def is_offline_forced(argv: list[str] | None = None) -> bool:
    if argv and "--offline" in argv:
        return True
    return os.environ.get("SARVAM_OFFLINE", "").strip().lower() in (
        "1", "true", "yes", "on")


RETRY_SECONDS = 30.0


class ModeState:
    """Thread-safe online/offline mode shared across speech, gateway, and HTTP.

    Forced offline stays until it is turned off. Offline because Sarvam did not
    answer lasts RETRY_SECONDS, then the next request tries Sarvam again: one
    slow reply must not leave the app offline for the rest of the day."""

    def __init__(self, forced: bool = False, clock=time.monotonic):
        self._lock = threading.Lock()
        self._forced = bool(forced)
        self._clock = clock
        self._retry_at: float | None = None
        self._reason = "forced offline" if forced else ""

    def _offline(self) -> bool:
        if self._retry_at is not None and self._clock() >= self._retry_at:
            self._retry_at = None
            self._reason = "forced offline" if self._forced else ""
        return self._forced or self._retry_at is not None

    @property
    def offline(self) -> bool:
        with self._lock:
            return self._offline()

    @property
    def forced(self) -> bool:
        with self._lock:
            return self._forced

    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason

    def set_forced(self, forced: bool) -> None:
        with self._lock:
            self._forced = bool(forced)
            if self._forced:
                self._reason = "forced offline"
            else:
                self._retry_at = None
                self._reason = ""

    def mark_offline(self, reason: str) -> None:
        with self._lock:
            self._retry_at = self._clock() + RETRY_SECONDS
            self._reason = reason

    def status(self, cloud_model: str = "sarvam-105b",
               local_model: str = "sarvam-30b") -> dict:
        with self._lock:
            off = self._offline()
            return {
                "mode": "offline" if off else "online",
                "forced_offline": self._forced,
                "reason": self._reason,
                "stt": "whisper" if off else "saaras",
                "tts": "say" if off else "bulbul",
                "llm": local_model if off else cloud_model,
            }


def wav_to_float16k(audio: bytes) -> list[float]:
    """Decode WAV bytes into mono 16 kHz float32 samples in [-1, 1]."""
    try:
        with wave.open(io.BytesIO(audio), "rb") as wav:
            channels = wav.getnchannels()
            width = wav.getsampwidth()
            rate = wav.getframerate()
            raw = wav.readframes(wav.getnframes())
    except (wave.Error, EOFError, ZeroDivisionError) as exc:
        raise SpeechError("That recording is not a readable WAV file.") from exc
    if width != 2:
        raise SpeechError("Only 16-bit PCM WAV recordings are supported.")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if rate != WHISPER_RATE and samples.size > 0:
        target = int(round(samples.size * WHISPER_RATE / rate))
        xs = np.linspace(0, samples.size - 1, num=target, dtype=np.float32)
        samples = np.interp(xs, np.arange(samples.size, dtype=np.float32),
                            samples).astype(np.float32)
    return samples.tolist()


class LocalWhisper:
    """Lazy-loaded OpenVINO GenAI Whisper pipeline on the AI PC GPU."""

    def __init__(self, model_dir: Path | str = WHISPER_MODEL,
                 device: str = "GPU"):
        self.model_dir = Path(model_dir)
        self.device = device
        self._pipe = None
        self._lock = threading.Lock()

    def _ensure_loaded(self):
        if self._pipe is None:
            import openvino_genai as genai
            self._pipe = genai.WhisperPipeline(str(self.model_dir), self.device)
        return self._pipe

    def transcribe(self, audio: bytes) -> dict:
        samples = wav_to_float16k(audio)
        if not samples:
            return {"text": "", "language": "en-IN", "cached": False,
                    "engine": "whisper", "mode": "offline"}
        with self._lock:
            pipe = self._ensure_loaded()
            result = pipe.generate(samples)
        text = str(result).strip()
        return {"text": text, "language": spoken_language(text, None),
                "cached": False, "engine": "whisper", "mode": "offline"}


def mac_say_command(text: str, heard: str | None = None,
                    voices: dict[str, str] | None = None) -> list[str]:
    """Build a macOS `say` command for `text`, choosing Lekha (Hindi),
    Vani (Tamil), Rishi (English), etc. from its script."""
    spoken = speakable(clean(text))
    if not spoken:
        return []
    language = spoken_language(spoken, heard)
    table = MAC_VOICES if voices is None else voices
    voice = table.get(language)
    cmd = ["say"]
    if voice:
        cmd.extend(["-v", voice])
    cmd.append(spoken)
    return cmd


def has_mac_say() -> bool:
    return shutil.which("say") is not None


def _is_unreachable(exc: Exception) -> bool:
    if isinstance(exc, httpx.HTTPError):
        return True
    if isinstance(exc, SpeechError):
        return "Could not reach Sarvam" in str(exc)
    return False


class OfflineAwareSpeech:
    """Routes STT/TTS to Sarvam when online, automatically switching to local
    Whisper + local TTS (`OfflineTTSRequired`) when offline or unreachable.
    Never calls Sarvam in offline mode."""

    def __init__(self, online, mode: ModeState,
                 local_stt: LocalWhisper | Callable[[bytes], dict] | None = None):
        self.online = online
        self.mode = mode
        self._local_stt = local_stt or LocalWhisper()

    @property
    def script(self):
        return self.online.script if self.online is not None else None

    def _transcribe_local(self, audio: bytes) -> dict:
        if callable(self._local_stt):
            res = self._local_stt(audio)
        else:
            res = self._local_stt.transcribe(audio)
        return {**res, "mode": "offline", "engine": res.get("engine", "whisper")}

    def transcribe(self, audio: bytes) -> dict:
        if self.mode.offline or self.online is None:
            return self._transcribe_local(audio)
        try:
            res = self.online.transcribe(audio)
            return {**res, "mode": "online", "engine": "saaras"}
        except (SpeechError, httpx.HTTPError) as exc:
            if not _is_unreachable(exc):
                raise
            self.mode.mark_offline(str(exc))
            return self._transcribe_local(audio)

    def stream(self, text: str, heard: str | None = None) -> Iterator[bytes]:
        clean_text = speakable(clean(text))
        language = spoken_language(clean_text, heard)
        if self.mode.offline or self.online is None:
            raise OfflineTTSRequired(clean_text, language)
        try:
            yield from self.online.stream(text, heard)
        except (SpeechError, httpx.HTTPError) as exc:
            if not _is_unreachable(exc):
                raise
            self.mode.mark_offline(str(exc))
            raise OfflineTTSRequired(clean_text, language) from exc

    def speak(self, text: str, heard: str | None = None) -> dict:
        clean_text = speakable(clean(text))
        language = spoken_language(clean_text, heard)
        if self.mode.offline or self.online is None:
            raise OfflineTTSRequired(clean_text, language)
        try:
            return self.online.speak(text, heard)
        except (SpeechError, httpx.HTTPError) as exc:
            if not _is_unreachable(exc):
                raise
            self.mode.mark_offline(str(exc))
            raise OfflineTTSRequired(clean_text, language) from exc
