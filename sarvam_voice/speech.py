"""Sarvam speech: Saaras (speech to text) and Bulbul (text to speech)."""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import wave
from collections.abc import Iterator
from pathlib import Path

import httpx

from sarvam_voice.expression import Script, clean, sanitize_for_tts, split_marked_pieces
from sarvam_voice.ledger import (ROOT, TTS_PER_1K_CHARS, Ledger, stt_cost,
                                 tts_cost)

API = "https://api.sarvam.ai"
STT_MODEL = "saaras:v4"
# English words stay in English letters. "transcribe" wrote them in Hindi ones,
# and dropped a Hindi sentence said between two English ones.
STT_MODE = "codemix"
MAX_SECONDS = 30.0          # Sarvam's limit for one REST request
MAX_CHARS = 2500            # the same, for Bulbul
STREAM_RATE = 24000         # samples a second of `stream`, 16-bit mono

# Language -> (model, speaker). Bulbul v4 voices are made for one language;
# the rest use v3, whose voices speak all eleven.
VOICES = {"hi-IN": ("bulbul:v4-flash", "aparna_hi_customer"),
          "en-IN": ("bulbul:v4-flash", "aparna_en_companion")}
FALLBACK_VOICE = ("bulbul:v3", "shubh")
# An early-access voice model, if .env names one: "model,hindi voice,english
# voice". Its name is not ours to publish, so nothing here prints or logs it.
EARLY = "SARVAM_EARLY_TTS"
EARLY_LABEL = "latest TTS model"
EARLY_CHARS = 500
EARLY_LANG_SPEAKERS = {
    "pa-IN": "harpreet_pa_narration",
    "ta-IN": "gokul_ta_narration",
    "mr-IN": "mrunal_mr_narration",
    "te-IN": "kavitha_te_narration",
    "kn-IN": "suchitra_kn_narration",
    "bn-IN": "bimal_bn_suspense",
    "gu-IN": "ritu_hi_conversation",
    "ml-IN": "aparna_en_companion",
    "od-IN": "aparna_en_companion",
}
# Consistent speaker per explicit persona across ALL 11 Indian languages
# (Bulbul v4 voices speak every supported language via language_code, so keeping
# one speaker prevents jarring voice switches between Hindi/English/Punjabi!).
VOICE_PRESETS = {
    "companion": ("aparna_en_companion", "aparna_en_companion"),
    "soft": ("simran_hi_latenight", "simran_hi_latenight"),
    "teacher": ("ishita_hi_edtech", "ishita_hi_edtech"),
    "podcast": ("ritu_hi_conversation", "ritu_hi_conversation"),
}
BULBUL_V4_VOICES: list[dict[str, str]] = [
    # Companion & Assistant
    {"id": "aparna_en_companion", "name": "Aparna", "style": "Friendly Companion", "lang": "EN", "group": "Companion"},
    {"id": "roopa_hi_companion", "name": "Roopa", "style": "Friendly Companion", "lang": "HI", "group": "Companion"},
    {"id": "suman_hi_companion", "name": "Suman", "style": "Friendly Companion", "lang": "HI", "group": "Companion"},
    {"id": "shalini_hi_companion", "name": "Shalini", "style": "Friendly Companion", "lang": "HI", "group": "Companion"},
    {"id": "shubh_enhi_companion", "name": "Shubh", "style": "Bilingual Companion", "lang": "EN/HI", "group": "Companion"},
    {"id": "ishita_enhi_companion", "name": "Ishita", "style": "Warm Companion", "lang": "EN/HI", "group": "Companion"},
    {"id": "sanchita_enhi_companion", "name": "Sanchita", "style": "Soft Companion", "lang": "EN/HI", "group": "Companion"},
    {"id": "simran_en_therapist", "name": "Simran", "style": "Calm Therapist", "lang": "EN", "group": "Companion"},
    {"id": "simran_hi_assistant", "name": "Simran", "style": "App Assistant", "lang": "HI", "group": "Companion"},
    {"id": "sanchita_hi_assistant", "name": "Sanchita", "style": "App Assistant", "lang": "HI", "group": "Companion"},
    # Podcast & Conversational
    {"id": "ritu_hi_conversation", "name": "Ritu", "style": "Conversational", "lang": "HI", "group": "Conversational"},
    {"id": "simran_hi_conversation", "name": "Simran", "style": "Conversational", "lang": "HI", "group": "Conversational"},
    {"id": "mohit_hi_conversational", "name": "Mohit", "style": "Conversational", "lang": "HI", "group": "Conversational"},
    {"id": "sarika_hi_conversation", "name": "Sarika", "style": "Conversational", "lang": "HI", "group": "Conversational"},
    {"id": "roopa_hi_conversational", "name": "Roopa", "style": "Conversational", "lang": "HI", "group": "Conversational"},
    {"id": "dev_en_conversational", "name": "Dev", "style": "Conversational", "lang": "EN", "group": "Conversational"},
    {"id": "deven_en_conversation", "name": "Deven", "style": "Podcast Host", "lang": "EN", "group": "Conversational"},
    # Soft & Late-Night Whisper
    {"id": "simran_hi_latenight", "name": "Simran", "style": "Soft Late-Night", "lang": "HI", "group": "Soft & Whisper"},
    {"id": "ratan_hi_latenight_warm", "name": "Ratan", "style": "Warm Whisper", "lang": "HI", "group": "Soft & Whisper"},
    {"id": "ratan_hi_latenight", "name": "Ratan", "style": "Late-Night", "lang": "HI", "group": "Soft & Whisper"},
    {"id": "chandrika_en_stories", "name": "Chandrika", "style": "Soft Stories", "lang": "EN", "group": "Soft & Whisper"},
    {"id": "neha_en_latenight", "name": "Neha", "style": "Soft Late-Night", "lang": "EN", "group": "Soft & Whisper"},
    {"id": "roopa_hi_narration", "name": "Roopa", "style": "Gentle Narration", "lang": "HI", "group": "Soft & Whisper"},
    # Teaching & E-Learning
    {"id": "shruti_hi_edtech", "name": "Shruti", "style": "Tutor", "lang": "HI", "group": "Teaching"},
    {"id": "ishita_hi_edtech", "name": "Ishita", "style": "Tutor", "lang": "HI", "group": "Teaching"},
    {"id": "ritu_hi_edtech", "name": "Ritu", "style": "Tutor", "lang": "HI", "group": "Teaching"},
    {"id": "sanchita_hi_edtech", "name": "Sanchita", "style": "Tutor", "lang": "HI", "group": "Teaching"},
    {"id": "payal_en_edtech", "name": "Payal", "style": "Tutor", "lang": "EN", "group": "Teaching"},
    {"id": "shabana_en_edtech", "name": "Shabana", "style": "Tutor", "lang": "EN", "group": "Teaching"},
    {"id": "kalpit_en_edtech", "name": "Kalpit", "style": "Tutor", "lang": "EN", "group": "Teaching"},
    # Enterprise & Customer Care
    {"id": "aparna_hi_customer", "name": "Aparna", "style": "Customer Care", "lang": "HI", "group": "Enterprise"},
    {"id": "ishita_enhi_customer_expressive", "name": "Ishita", "style": "Expressive Care", "lang": "EN/HI", "group": "Enterprise"},
    {"id": "ratan_hi_customer_expressive", "name": "Ratan", "style": "Expressive Care", "lang": "HI", "group": "Enterprise"},
    {"id": "ritu_hi_customer_warm", "name": "Ritu", "style": "Warm Care", "lang": "HI", "group": "Enterprise"},
    {"id": "neha_en_customer", "name": "Neha", "style": "Customer Care", "lang": "EN", "group": "Enterprise"},
    {"id": "shubh_enhi_banking", "name": "Shubh", "style": "Finance & Banking", "lang": "EN/HI", "group": "Enterprise"},
    {"id": "simran_enhi_banking_expressive", "name": "Simran", "style": "Finance Expressive", "lang": "EN/HI", "group": "Enterprise"},
    # News, Documentary & Sports
    {"id": "anand_hi_documentary", "name": "Anand", "style": "Documentary", "lang": "HI", "group": "News & Docs"},
    {"id": "mahesh_hi_documentary", "name": "Mahesh", "style": "Documentary", "lang": "HI", "group": "News & Docs"},
    {"id": "girish_en_documentary", "name": "Girish", "style": "Documentary", "lang": "EN", "group": "News & Docs"},
    {"id": "shubh_en_narration", "name": "Shubh", "style": "Narration", "lang": "EN", "group": "News & Docs"},
    {"id": "ashok_hi_news", "name": "Ashok", "style": "News Anchor", "lang": "HI", "group": "News & Docs"},
    {"id": "shreya_hi_news", "name": "Shreya", "style": "News Anchor", "lang": "HI", "group": "News & Docs"},
    {"id": "simran_hi_news", "name": "Simran", "style": "News Anchor", "lang": "HI", "group": "News & Docs"},
    {"id": "ashwin_en_sports_energetic", "name": "Ashwin", "style": "Energetic Sports", "lang": "EN", "group": "News & Docs"},
    # Stories, Drama & Social
    {"id": "mukul_hi_suspense", "name": "Mukul", "style": "Suspense Drama", "lang": "HI", "group": "Stories & Social"},
    {"id": "rustom_en_suspense", "name": "Rustom", "style": "Suspense Drama", "lang": "EN", "group": "Stories & Social"},
    {"id": "sanchita_hi_romantic", "name": "Sanchita", "style": "Warm Story", "lang": "HI", "group": "Stories & Social"},
    {"id": "ritu_hi_social_lively", "name": "Ritu", "style": "Lively Social", "lang": "HI", "group": "Stories & Social"},
    {"id": "rehan_hi_social", "name": "Rehan", "style": "Social Host", "lang": "HI", "group": "Stories & Social"},
    {"id": "ojas_en_social", "name": "Ojas", "style": "Social Host", "lang": "EN", "group": "Stories & Social"},
    # Regional Narration
    {"id": "harpreet_pa_narration", "name": "Harpreet", "style": "Punjabi Narration", "lang": "PA", "group": "Regional"},
    {"id": "mrunal_mr_narration", "name": "Mrunal", "style": "Marathi Narration", "lang": "MR", "group": "Regional"},
    {"id": "mukul_mr_stories", "name": "Mukul", "style": "Marathi Stories", "lang": "MR", "group": "Regional"},
    {"id": "gokul_ta_narration", "name": "Gokul", "style": "Tamil Narration", "lang": "TA", "group": "Regional"},
    {"id": "kavitha_te_narration", "name": "Kavitha", "style": "Telugu Narration", "lang": "TE", "group": "Regional"},
    {"id": "tarun_te_narration", "name": "Tarun", "style": "Telugu Narration", "lang": "TE", "group": "Regional"},
    {"id": "suchitra_kn_narration", "name": "Suchitra", "style": "Kannada Narration", "lang": "KN", "group": "Regional"},
    {"id": "bimal_bn_suspense", "name": "Bimal", "style": "Bengali Drama", "lang": "BN", "group": "Regional"},
]
VALID_V4_SPEAKERS = {v["id"] for v in BULBUL_V4_VOICES}
TTS_LANGUAGES = {"bn-IN", "en-IN", "gu-IN", "hi-IN", "kn-IN", "ml-IN",
                 "mr-IN", "od-IN", "pa-IN", "ta-IN", "te-IN"}

# First letter of each script's Unicode block -> language to speak it in.
# Devanagari is also Marathi, so the heard language decides that one.
_SCRIPTS = ((0x0900, 0x097F, "hi-IN"), (0x0980, 0x09FF, "bn-IN"),
            (0x0A00, 0x0A7F, "pa-IN"), (0x0A80, 0x0AFF, "gu-IN"),
            (0x0B00, 0x0B7F, "od-IN"), (0x0B80, 0x0BFF, "ta-IN"),
            (0x0C00, 0x0C7F, "te-IN"), (0x0C80, 0x0CFF, "kn-IN"),
            (0x0D00, 0x0D7F, "ml-IN"))


class SpeechError(RuntimeError):
    pass


def wav_seconds(audio: bytes) -> float:
    try:
        with wave.open(io.BytesIO(audio), "rb") as wav:
            return wav.getnframes() / wav.getframerate()
    except (wave.Error, EOFError, ZeroDivisionError) as exc:
        raise SpeechError("That recording is not a readable WAV file.") from exc


def speakable(text: str) -> str:
    """The reply without markup, which would be read out loud."""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"^\s*(?:[-*#>]+|\d+\.)\s+", "", text, flags=re.M)
    text = re.sub(r"[*_`#\u2600-\u27bf\ufe0f\U0001f000-\U0001faff]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def spoken_language(text: str, heard: str | None) -> str:
    """The language to speak `text` in, from its script."""
    counts: dict[str, int] = {}
    for char in text:
        for low, high, language in _SCRIPTS:
            if low <= ord(char) <= high:
                counts[language] = counts.get(language, 0) + 1
    if not counts:
        return "en-IN"
    language = max(counts, key=counts.get)
    return "mr-IN" if language == "hi-IN" and heard == "mr-IN" else language


def _shorten(text: str, limit: int = MAX_CHARS) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(mark) for mark in ("।", ".", "?", "!"))
    return cut[:end + 1] if end > 0 else cut


def early_voice() -> list[str] | None:
    parts = [x.strip() for x in os.environ.get(EARLY, "").split(",")]
    return parts if len(parts) == 3 else None


def in_pieces(text: str, limit: int = MAX_CHARS) -> list[str]:
    """`text` in parts Bulbul accepts, cut where a sentence ends."""
    pieces = []
    while len(text) > limit:
        piece = _shorten(text, limit)
        pieces.append(piece.strip())
        text = text[len(piece):].strip()
    return [*pieces, text] if text else pieces


class SarvamSpeech:
    def __init__(self, api_key: str, ledger: Ledger,
                 cache_dir: Path | None = ROOT / ".cache",
                 client: httpx.Client | None = None):
        self._headers = {"api-subscription-key": api_key}
        self.ledger = ledger
        self.cache_dir = cache_dir
        self.script = Script()
        self.client = client or httpx.Client(timeout=90)
        # Runtime voice preferences (emotion knob: off | warm | expressive, pace: 0.5..2.0)
        self.emotion_level: str = "expressive"
        self.pace: float = 1.0
        self.pitch: float = 0.0
        self.loudness: float = 1.0
        self.voice_preset: str = "default"
        self.speaker_override: str = "auto"
        self.language_override: str = "auto"

    def _cache_file(self, *parts: bytes | str) -> Path | None:
        if self.cache_dir is None:
            return None
        digest = hashlib.sha256()
        for part in parts:
            digest.update(part if isinstance(part, bytes) else part.encode())
            digest.update(b"\0")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return self.cache_dir / digest.hexdigest()

    def _post(self, path: str, **kwargs) -> dict:
        try:
            response = self.client.post(API + path, headers=self._headers,
                                        **kwargs)
        except httpx.HTTPError as exc:
            raise SpeechError(f"Could not reach Sarvam ({type(exc).__name__}).") from exc
        if response.status_code != 200:
            try:
                error = response.json().get("error") or {}
                detail = error.get("message") if isinstance(error, dict) else str(error)
            except (ValueError, AttributeError):
                detail = None
            raise SpeechError(f"Sarvam {path} returned {response.status_code}: "
                              f"{detail or response.reason_phrase}")
        return response.json()

    def transcribe(self, audio: bytes) -> dict:
        """{"text", "language", "cached"} for one WAV of up to 30 seconds."""
        seconds = wav_seconds(audio)
        if seconds > MAX_SECONDS:
            raise SpeechError("Recordings can be 30 seconds at most.")
        cache = self._cache_file("stt", STT_MODEL, STT_MODE, audio)
        if cache and cache.exists():
            return {**json.loads(cache.read_text(encoding="utf-8")), "cached": True}
        cost = stt_cost(seconds)
        self.ledger.check(cost)
        body = self._post("/speech-to-text",
                          files={"file": ("speech.wav", audio, "audio/wav")},
                          data={"model": STT_MODEL, "mode": STT_MODE,
                                "language_code": "unknown"})
        self.ledger.record(f"Saaras ({STT_MODEL})", f"{seconds:.1f} s", cost)
        result = {"text": (body.get("transcript") or "").strip(),
                  "language": body.get("language_code")}
        if cache:
            cache.write_text(json.dumps(result, ensure_ascii=False),
                             encoding="utf-8")
        return {**result, "cached": False}

    def _voice(self, text: str, heard: str | None) -> tuple[str, str, str, str]:
        """(what to say, language, model, speaker)."""
        raw_clean = sanitize_for_tts(speakable(clean(text)))
        if not raw_clean:
            raise SpeechError("There is nothing to say.")
        marked = sanitize_for_tts(speakable(self.script.acted(text))) if self.emotion_level != "off" else raw_clean
        override = (self.language_override or "auto").strip()
        language = override if override in TTS_LANGUAGES else spoken_language(raw_clean, heard)
        if language not in TTS_LANGUAGES:
            language = "en-IN"
        early = early_voice()
        custom_spk = (self.speaker_override or "auto").strip()
        if custom_spk in VALID_V4_SPEAKERS:
            if early and self.emotion_level != "off":
                return marked, language, early[0], custom_spk
            return raw_clean, language, "bulbul:v4-flash", custom_spk
        if early and self.emotion_level != "off":
            preset = VOICE_PRESETS.get(self.voice_preset)
            # Keep ONE consistent speaker across all 11 languages (never switches people mid-chat!)
            spk = preset[0] if preset else early[1]
            return marked, language, early[0], spk
        preset = VOICE_PRESETS.get(self.voice_preset)
        if preset:
            return raw_clean, language, "bulbul:v4-flash", preset[0]
        return raw_clean, language, *VOICES.get(language, FALLBACK_VOICE)

    def stream(self, text: str, heard: str | None = None) -> Iterator[bytes]:
        """Raw sound (STREAM_RATE), each piece as soon as Bulbul has it.
        Any length: long text is several requests, one after the other."""
        text, language, model, speaker = self._voice(text, heard)
        known = model in TTS_PER_1K_CHARS
        limit = MAX_CHARS if known else EARLY_CHARS
        parts = in_pieces(text, limit) if known else split_marked_pieces(text, limit)
        for part in parts:
            yield from self._stream(part, language, model, speaker)

    def _stream(self, text: str, language: str, model: str,
                speaker: str) -> Iterator[bytes]:
        pace = max(0.5, min(2.0, round(float(self.pace), 2)))
        pitch = max(-0.5, min(0.5, round(float(self.pitch), 2)))
        loudness = max(0.1, min(2.5, round(float(self.loudness), 2)))
        cache = self._cache_file("stream", model, speaker, language,
                                 f"p{pace}:pi{pitch}:l{loudness}", text)
        if cache and cache.exists():
            yield cache.read_bytes()
            return
        cost = tts_cost(model, len(text))
        self.ledger.check(cost)
        sound = bytearray()
        body: dict = {
            "text": text, "language_code": language, "model": model,
            "speaker": speaker, "output_audio_codec": "linear16",
            "speech_sample_rate": STREAM_RATE,
        }
        if pace != 1.0:
            body["pace"] = pace
        if pitch != 0.0:
            body["pitch"] = pitch
        if loudness != 1.0:
            body["loudness"] = loudness
        last_err: Exception | None = None
        for attempt in range(2):
            sound = bytearray()
            try:
                with self.client.stream(
                        "POST", API + "/text-to-speech/stream",
                        headers=self._headers, json=body) as reply:
                    if reply.status_code in (429, 502, 503, 504) and attempt == 0:
                        import time as _t
                        _t.sleep(0.7)
                        continue
                    if reply.status_code != 200:
                        raise SpeechError("Sarvam /text-to-speech/stream returned "
                                          f"{reply.status_code}")
                    known = model in TTS_PER_1K_CHARS
                    self.ledger.record(
                        f"Bulbul ({model if known else EARLY_LABEL})",
                        f"{len(text)} chars", cost,
                        "" if known else "price not published, Rs 5 per 1k assumed")
                    for piece in reply.iter_bytes():
                        sound += piece
                        yield piece
                    last_err = None
                    break
            except httpx.HTTPError as exc:
                last_err = SpeechError(f"Could not reach Sarvam ({type(exc).__name__}).")
                if attempt == 0:
                    import time as _t
                    _t.sleep(0.6)
                    continue
        if last_err is not None:
            raise last_err
        if cache and sound:
            cache.write_bytes(sound)

    def speak(self, text: str, heard: str | None = None) -> dict:
        """{"audio" (one WAV file), "language"}, for a page that plays files."""
        sound = b"".join(self.stream(text, heard))
        out = io.BytesIO()
        with wave.open(out, "wb") as wav:
            wav.setnchannels(1), wav.setsampwidth(2), wav.setframerate(STREAM_RATE)
            wav.writeframes(sound)
        return {"audio": out.getvalue(),
                "language": spoken_language(speakable(text), heard)}
