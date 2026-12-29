"""Sarvam Translate API (`POST https://api.sarvam.ai/translate`) for drafting
messages in Indian languages. The user still checks and sends drafts themselves.
"""
from __future__ import annotations

import httpx

from sarvam_voice.ledger import Ledger, translate_cost
from sarvam_voice.speech import spoken_language

API = "https://api.sarvam.ai/translate"

MAYURA_LANGUAGES = {
    "bn-IN", "en-IN", "gu-IN", "hi-IN", "kn-IN", "ml-IN",
    "mr-IN", "od-IN", "pa-IN", "ta-IN", "te-IN",
}
ALL_LANGUAGES = MAYURA_LANGUAGES | {
    "as-IN", "brx-IN", "doi-IN", "kok-IN", "ks-IN", "mai-IN",
    "mni-IN", "ne-IN", "sa-IN", "sat-IN", "sd-IN", "ur-IN",
}

LANGUAGE_ALIASES = {
    "english": "en-IN", "अंग्रेजी": "en-IN", "अंग्रेज़ी": "en-IN",
    "hindi": "hi-IN", "हिंदी": "hi-IN", "हिन्दी": "hi-IN",
    "tamil": "ta-IN", "तमिल": "ta-IN", "தமிழ்": "ta-IN",
    "telugu": "te-IN", "तेलुगु": "te-IN", "తెలుగు": "te-IN",
    "kannada": "kn-IN", "कन्नड़": "kn-IN", "ಕನ್ನಡ": "kn-IN",
    "malayalam": "ml-IN", "मलयालम": "ml-IN", "മലയാളം": "ml-IN",
    "bengali": "bn-IN", "bangla": "bn-IN", "बंगाली": "bn-IN", "বাংলা": "bn-IN",
    "marathi": "mr-IN", "मराठी": "mr-IN",
    "gujarati": "gu-IN", "गुजराती": "gu-IN", "ગુજરાતી": "gu-IN",
    "punjabi": "pa-IN", "पंजाबी": "pa-IN", "ਪੰਜਾਬੀ": "pa-IN",
    "odia": "od-IN", "oriya": "od-IN", "उड़िया": "od-IN",
    "assamese": "as-IN", "असमिया": "as-IN",
    "urdu": "ur-IN", "उर्दू": "ur-IN",
    "nepali": "ne-IN", "नेपाली": "ne-IN",
    "sanskrit": "sa-IN", "संस्कृत": "sa-IN",
    "konkani": "kok-IN", "maithili": "mai-IN", "kashmiri": "ks-IN",
    "dogri": "doi-IN", "bodo": "brx-IN", "manipuri": "mni-IN",
    "santali": "sat-IN", "sindhi": "sd-IN",
}


class TranslateError(RuntimeError):
    pass


def normalize_language(name_or_code: str) -> str:
    """Resolve a language name ('Tamil', 'तमिल') or code ('ta-IN', 'ta') to a
    Sarvam Translate language code."""
    raw = (name_or_code or "").strip()
    if raw in ALL_LANGUAGES:
        return raw
    low = raw.lower()
    if low == "or-in":
        return "od-IN"
    for code in ALL_LANGUAGES:
        if low == code.lower() or low == code.split("-")[0].lower():
            return code
    if low in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[low]
    if raw in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[raw]
    raise TranslateError(f"Unsupported language: {name_or_code!r}")


class Translator:
    def __init__(self, api_key: str, ledger: Ledger,
                 client: httpx.Client | None = None):
        self._headers = {"api-subscription-key": api_key}
        self.ledger = ledger
        self.client = client or httpx.Client(timeout=30)

    def translate(self, text: str, target_language: str,
                  source_language: str = "auto") -> dict:
        text = text.strip()
        if not text:
            raise TranslateError("Nothing to translate.")
        target = normalize_language(target_language)
        if target in MAYURA_LANGUAGES:
            model = "mayura:v1"
            mode = "modern-colloquial"
            source = ("auto" if source_language in ("", "auto")
                      else normalize_language(source_language))
        else:
            model = "sarvam-translate:v1"
            mode = "formal"
            source = (spoken_language(text, None)
                      if source_language in ("", "auto")
                      else normalize_language(source_language))

        out = self._ask(text, source, target, model, mode)
        if model == "mayura:v1" and out["translated_text"].casefold() == text.casefold():
            # Everyday Hindi says "good morning" too, but whoever asks for a
            # translation wants to see one.
            out = self._ask(text, source, target, model, "formal")
        return out

    def _ask(self, text: str, source: str, target: str, model: str, mode: str) -> dict:
        cost = translate_cost(len(text))
        self.ledger.check(cost)
        try:
            response = self.client.post(
                API,
                headers=self._headers,
                json={
                    "input": text,
                    "source_language_code": source,
                    "target_language_code": target,
                    "model": model,
                    "mode": mode,
                },
            )
        except httpx.HTTPError as exc:
            raise TranslateError(
                f"Could not reach Sarvam Translate ({type(exc).__name__})."
            ) from exc
        if response.status_code != 200:
            raise TranslateError(
                f"Sarvam /translate returned {response.status_code}: "
                f"{response.text[:200]}"
            )
        body = response.json()
        self.ledger.record(f"Translate ({model})", f"{len(text)} chars -> {target}", cost)
        return {
            "translated_text": (body.get("translated_text") or "").strip(),
            "source_language_code": body.get("source_language_code") or source,
            "target_language_code": target,
            "model": model,
        }
