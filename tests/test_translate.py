"""Tests for Sarvam Translate integration in message drafting."""
from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import httpx

from sarvam_voice import server as web
from sarvam_voice.gateway import Gateway
from sarvam_voice.ledger import Ledger
from sarvam_voice.local_speech import ModeState
from sarvam_voice.tasks import TaskStore, draft_message
from sarvam_voice.translate import Translator, normalize_language


def test_normalize_language_names_and_codes():
    assert normalize_language("Tamil") == "ta-IN"
    assert normalize_language("तमिल") == "ta-IN"
    assert normalize_language("ta-IN") == "ta-IN"
    assert normalize_language("Punjabi") == "pa-IN"
    assert normalize_language("Gujarati") == "gu-IN"
    assert normalize_language("Malayalam") == "ml-IN"
    assert normalize_language("or-IN") == "od-IN"


def test_draft_message_translates_to_tamil_and_does_not_send(tmp_path, monkeypatch):
    seen = []

    def fake_sarvam(request):
        seen.append(json.loads(request.content))
        assert request.url.path == "/translate"
        assert request.headers["api-subscription-key"] == "test-key"
        return httpx.Response(200, json={
            "translated_text": "நான் பத்து நிமிடம் தாமதமாக வருவேன்.",
            "source_language_code": "en-IN",
        })

    ledger = Ledger(tmp_path / "log.jsonl", cap=300)
    store = TaskStore(tmp_path / "tasks.db")
    mode = ModeState(forced=False)
    translator = Translator(
        "test-key", ledger,
        client=httpx.Client(transport=httpx.MockTransport(fake_sarvam)),
    )
    voice = SimpleNamespace(ledger=ledger, store=store, speech=None,
                            config=SimpleNamespace(model=SimpleNamespace(name="sarvam-105b")))
    gate = Gateway("test-key", ledger, mode=mode)
    http = ThreadingHTTPServer(("127.0.0.1", 0), web.make_handler(
        voice, gate, mode=mode, translator=translator))
    monkeypatch.setattr(web, "LOCAL_HOSTS", {f"127.0.0.1:{http.server_port}"})
    monkeypatch.setenv("SARVAM_VOICE_SERVER", f"http://127.0.0.1:{http.server_port}")
    monkeypatch.setenv("VOICE_TASKS_DB", str(tmp_path / "tasks.db"))
    threading.Thread(target=http.serve_forever, daemon=True).start()
    try:
        fn = getattr(draft_message, "fn", draft_message)
        out = fn("Priya", "I will be ten minutes late.", target_language="Tamil")
        assert "not sent" in out
        assert "நான் பத்து நிமிடம் தாமதமாக வருவேன்." in out
        assert seen[0]["target_language_code"] == "ta-IN"
        assert seen[0]["model"] == "mayura:v1"
        drafts = store.drafts()
        assert len(drafts) == 1
        assert drafts[0]["recipient"] == "Priya"
        assert drafts[0]["text"] == "நான் பத்து நிமிடம் தாமதமாக வருவேன்."
        assert ledger.spent() > 0

        # Offline mode refuses /api/translate without calling Sarvam
        mode.set_forced(True)
        seen_before = len(seen)
        r = httpx.post(
            f"http://127.0.0.1:{http.server_port}/api/translate",
            json={"text": "Hello", "target_language": "Tamil"},
            headers={"X-Voice-Agent": "1"},
        )
        assert r.status_code == 503
        assert len(seen) == seen_before
    finally:
        http.shutdown()


def test_a_draft_is_saved_even_when_it_cannot_be_translated(tmp_path, monkeypatch):
    monkeypatch.setenv("SARVAM_VOICE_SERVER", "http://127.0.0.1:9")     # nobody
    monkeypatch.setenv("VOICE_TASKS_DB", str(tmp_path / "tasks.db"))
    fn = getattr(draft_message, "fn", draft_message)
    out = fn("Priya", "I will be late.", target_language="Tamil")
    assert "NOT translated" in out
    # Already in that language: nothing to translate, nothing to pay
    assert "NOT translated" not in fn("Ravi", "मैं देर से आऊँगा।", target_language="Hindi")
    assert [d["text"] for d in TaskStore().drafts()] == ["मैं देर से आऊँगा।", "I will be late."]
