"""Tests for Skydive Desktop MCP, Sarvam Prism Decisions API, to-do priority
reordering, and the voice emotion/pace knob."""
from __future__ import annotations

import httpx

from sarvam_voice import desktop_mcp
from sarvam_voice.ledger import Ledger
from sarvam_voice.prism import PrismClient
from sarvam_voice.speech import SarvamSpeech
from sarvam_voice.tasks import TaskStore


def test_desktop_mcp_safety_guardrail_and_snapshot():
    assert desktop_mcp._is_risky("Delete all files")
    assert desktop_mcp._is_risky("Confirm Payment")
    assert not desktop_mcp._is_risky("Open Notes")
    res = desktop_mcp.desktop_click_element("Delete All", confirmed=False)
    assert "APPROVAL_REQUIRED" in res
    sc = desktop_mcp.desktop_type_and_shortcut(shortcut="cmd+q", confirmed=False)
    assert "APPROVAL_REQUIRED" in sc
    snap = desktop_mcp.get_system_snapshot()
    assert snap["ram_total_gb"] > 0
    assert "os" in snap


def test_prism_client_assess_action_and_ledger(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == httpx.URL("https://api.sarvam.ai/v2/systemone")
        assert request.headers["api-subscription-key"] == "test-key"
        return httpx.Response(200, json={
            "model": "sarvam-prism",
            "answers": {
                "needs_approval": {"type": "noul", "noul": 0.963},
                "domain": {"type": "choice", "choice": "desktop", "confidence": 0.95, "probabilities": {"desktop": 0.96, "chat": 0.04}},
                "urgency": {"type": "score", "score": 1.85, "probabilities": {"0": 0.05, "1": 0.15, "2": 0.80}},
            },
            "usage": {"total_tokens": 120},
        })

    ledger = Ledger(tmp_path / "log.jsonl", cap=600)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    prism = PrismClient("test-key", ledger, client=client)
    out = prism.assess_action("Delete everything in Downloads")
    assert out["needs_approval"] is True
    assert out["risk_probability"] == 0.963
    assert out["domain"] == "desktop"
    assert out["domain_confidence"] == 0.96
    assert out["urgency_level"] == "1.85"
    assert ledger.spent() > 0


def test_todo_priority_reordering(tmp_path):
    store = TaskStore(tmp_path / "tasks.db")
    a = store.add_todo("First task")
    b = store.add_todo("Second task")
    c = store.add_todo("Third task")
    assert [t["id"] for t in store.todos()] == [a, b, c]

    assert store.move_todo(c, "up") is True
    assert [t["id"] for t in store.todos()] == [a, c, b]

    assert store.move_todo(c, "up") is True
    assert [t["id"] for t in store.todos()] == [c, a, b]

    assert store.move_todo(c, "down") is True
    assert [t["id"] for t in store.todos()] == [a, c, b]


def test_speech_emotion_knob_and_native_languages(tmp_path, monkeypatch):
    monkeypatch.setenv("SARVAM_EARLY_TTS", "early-test-model,hi_spk,en_spk")
    ledger = Ledger(tmp_path / "log.jsonl", cap=600)
    sp = SarvamSpeech("test-key", ledger, cache_dir=tmp_path / "cache")

    # Expressive mode routes Punjabi to native speaker when early TTS is configured
    sp.emotion_level = "expressive"
    _, lang, model, speaker = sp._voice("ਸਤ ਸ੍ਰੀ ਅਕਾਲ", "pa-IN")
    assert lang == "pa-IN"
    assert model == "early-test-model"
    assert speaker == "harpreet_pa_narration"

    # Emotion level "off" falls back to fast Flash / standard Bulbul
    sp.emotion_level = "off"
    _, lang2, model2, _ = sp._voice("नमस्ते", "hi-IN")
    assert lang2 == "hi-IN"
    assert model2 == "bulbul:v4-flash"
