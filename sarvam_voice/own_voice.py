"""A message, spoken in the sender's own voice (Sarvam Content Studio's instant
voice cloning).

The sample is spoken into the microphone for this one message. It is passed to
Sarvam and forgotten: nothing here stores or logs it, or the sound that comes
back. The person has to say first that the voice is theirs.
"""
from __future__ import annotations

import base64

import httpx

from sarvam_voice.ledger import Ledger
from sarvam_voice.speech import TTS_LANGUAGES, SpeechError, wav_seconds

API = "https://api.sarvam.ai/voices/clone"
INR_PER_1K_CHARS = 2.00         # docs.sarvam.ai pricing page, 2026-12-29
MAX_CHARS = 1000                # Sarvam's limits for one request
MIN_SECONDS, MAX_SECONDS = 4.0, 15.0


class OwnVoice:
    def __init__(self, api_key: str, ledger: Ledger, client: httpx.Client | None = None):
        self._headers = {"api-subscription-key": api_key}
        self.ledger = ledger
        self.client = client or httpx.Client(timeout=90)

    def say(self, text: str, sample: bytes, language: str) -> dict:
        """{"audio" (MP3), "seconds"} for up to 1000 characters."""
        text = " ".join(text.split())
        if not text:
            raise SpeechError("There is nothing to say.")
        if len(text) > MAX_CHARS:
            raise SpeechError(f"A voice note can be {MAX_CHARS} characters at most.")
        if language not in TTS_LANGUAGES:
            raise SpeechError("That language cannot be spoken yet.")
        seconds = wav_seconds(sample)
        if not MIN_SECONDS <= seconds <= MAX_SECONDS:
            raise SpeechError("Please record between 4 and 15 seconds.")
        cost = len(text) / 1000 * INR_PER_1K_CHARS
        self.ledger.check(cost)
        try:
            reply = self.client.post(
                API, headers=self._headers, timeout=90,
                files={"ref_audio": ("voice.wav", sample, "audio/wav")},
                data={"text": text, "language_code": language, "output_audio_codec": "mp3",
                      "remove_background_noise": "true"})
        except httpx.HTTPError as exc:
            raise SpeechError(f"Could not reach Sarvam ({type(exc).__name__}).") from exc
        if reply.status_code != 200:
            try:
                why = (reply.json().get("error") or {}).get("message")
            except (ValueError, AttributeError):
                why = None
            raise SpeechError(why or f"Sarvam returned {reply.status_code}.")
        body = reply.json()
        self.ledger.record("Voice cloning (Content Studio)", f"{len(text)} chars", cost)
        return {"audio": base64.b64decode(body["audio_b64"]),
                "seconds": body.get("audio_duration")}
