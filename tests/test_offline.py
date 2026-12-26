"""Tests for real offline mode:
- Proves Sarvam's API is NEVER called in forced offline mode (STT, LLM, TTS).
- Proves automatic switch to offline when Sarvam's API is unreachable.
- Proves macOS `say` voice selection (Lekha for Hindi, Vani for Tamil, Rishi for English).
- Proves /api/status and /api/mode expose and toggle mode cleanly.
"""
from __future__ import annotations

import io
import json
import threading
import wave
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import httpx
import pytest
from ovat.providers.llm_ovms import (OVMSLLMProvider, _StreamFunction,
                                     _StreamToolCall)

from sarvam_voice import server as web
from sarvam_voice.gateway import Gateway
from sarvam_voice.ledger import Ledger
from sarvam_voice.local_speech import (ModeState, OfflineAwareSpeech,
                                       OfflineTTSRequired, is_offline_forced,
                                       mac_say_command, wav_to_float16k)
from sarvam_voice.speech import SarvamSpeech


def sample_wav(seconds: float = 0.5) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(b"\0\0" * int(16000 * seconds))
    return out.getvalue()


class FakeLocalLLM:
    def __init__(self):
        self.calls = 0

    def chat(self, messages, tools=None, on_token=None):
        self.calls += 1
        return {
            "content": "दूध जोड़ दिया है।",
            "finish_reason": "stop",
            "tool_calls": None,
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }


def test_offline_mode_never_calls_sarvam_api(tmp_path, monkeypatch):
    """Hard guarantee: with forced offline mode, zero HTTP requests reach Sarvam."""
    sarvam_hits = []

    def forbid_sarvam(request):
        sarvam_hits.append(str(request.url))
        raise AssertionError(f"Sarvam API must NEVER be called in offline mode: {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(forbid_sarvam))
    ledger = Ledger(tmp_path / "log.jsonl", cap=300)
    mode = ModeState(forced=True)
    online_speech = SarvamSpeech("test-key", ledger, tmp_path / "cache", client)
    whisper_calls = []

    def fake_whisper(audio: bytes) -> dict:
        whisper_calls.append(len(audio))
        return {"text": "दूध लाना है", "language": "hi-IN", "cached": False}

    speech = OfflineAwareSpeech(online_speech, mode, local_stt=fake_whisper)
    local_llm = FakeLocalLLM()
    gate = Gateway("test-key", ledger, load_local=lambda: local_llm,
                   client=client, mode=mode)

    http = ThreadingHTTPServer(("127.0.0.1", 0), web.make_handler(
        SimpleNamespace(ledger=ledger, speech=speech,
                        config=SimpleNamespace(model=SimpleNamespace(name="sarvam-105b"))),
        gate, mode=mode))
    monkeypatch.setattr(web, "LOCAL_HOSTS", {f"127.0.0.1:{http.server_port}"})
    threading.Thread(target=http.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{http.server_port}"
    try:
        # 1. Status reports offline clearly
        st = httpx.get(f"{url}/api/status").json()
        assert st["mode"] == "offline"
        assert st["forced_offline"] is True
        assert st["stt"] == "whisper"
        assert st["tts"] == "say"
        assert st["llm"] == "sarvam-30b"

        # 2. STT uses local Whisper, zero Sarvam calls
        listen = httpx.post(f"{url}/api/listen", content=sample_wav(),
                            headers={"X-Voice-Agent": "1"}).json()
        assert listen["text"] == "दूध लाना है"
        assert listen["mode"] == "offline"
        assert listen["engine"] == "whisper"
        assert len(whisper_calls) == 1

        # 3. LLM routes even "sarvam-105b" requests to local Sarvam-30B, zero Sarvam calls
        reply = OVMSLLMProvider(f"{url}/v3", "sarvam-105b").chat(
            [{"role": "system", "content": "Help"}, {"role": "user", "content": "दूध लाना है"}],
            on_token=lambda _: None)
        assert reply["content"] == "दूध जोड़ दिया है।"
        assert local_llm.calls == 1

        # 4. TTS signals local `say` via 204 + X-Voice-Mode: offline, zero Sarvam calls
        speak = httpx.post(f"{url}/api/speak", json={"text": "दूध जोड़ दिया है।"},
                           headers={"X-Voice-Agent": "1"})
        assert speak.status_code == 204
        assert speak.headers["X-Voice-Mode"] == "offline"
        assert speak.headers["X-Voice-Language"] == "hi-IN"

        assert sarvam_hits == []
        assert ledger.spent() == 0
    finally:
        http.shutdown()


def test_auto_switches_to_offline_when_sarvam_is_unreachable(tmp_path, monkeypatch):
    def unreachable(request):
        raise httpx.ConnectError("Network is unreachable", request=request)

    client = httpx.Client(transport=httpx.MockTransport(unreachable))
    ledger = Ledger(tmp_path / "log.jsonl", cap=300)
    mode = ModeState(forced=False)
    online_speech = SarvamSpeech("test-key", ledger, tmp_path / "cache", client)
    speech = OfflineAwareSpeech(
        online_speech, mode,
        local_stt=lambda audio: {"text": "வணக்கம்", "language": "ta-IN", "cached": False},
    )
    local_llm = FakeLocalLLM()
    gate = Gateway("test-key", ledger, load_local=lambda: local_llm,
                   client=client, mode=mode)

    assert not mode.offline
    # STT tries Sarvam -> ConnectError -> auto-switches to offline + Whisper succeeds
    heard = speech.transcribe(sample_wav())
    assert heard["text"] == "வணக்கம்"
    assert heard["mode"] == "offline"
    assert mode.offline is True

    # Subsequent TTS does NOT even try Sarvam; immediately asks for local `say`
    with pytest.raises(OfflineTTSRequired) as exc:
        list(speech.stream("வணக்கம்"))
    assert exc.value.language == "ta-IN"

    # Gateway also routes to local model now
    chunks = b"".join(gate.chat({"model": "sarvam-105b", "messages": [
        {"role": "system", "content": "Help"}, {"role": "user", "content": "hi"}]}))
    assert "दूध जोड़ दिया है।" in chunks.decode("utf-8")
    assert local_llm.calls == 1
    assert ledger.spent() == 0


def test_gateway_auto_fails_over_on_connect_error(tmp_path):
    def unreachable(request):
        raise httpx.ConnectError("DNS failure", request=request)

    mode = ModeState(forced=False)
    local_llm = FakeLocalLLM()
    gate = Gateway("test-key", Ledger(tmp_path / "log.jsonl", cap=300),
                   load_local=lambda: local_llm,
                   client=httpx.Client(transport=httpx.MockTransport(unreachable)),
                   mode=mode)
    chunks = b"".join(gate.chat({"model": "sarvam-105b", "messages": [
        {"role": "system", "content": "Help"}, {"role": "user", "content": "hi"}]}))
    assert mode.offline is True
    assert local_llm.calls == 1
    assert "दूध जोड़ दिया है।" in chunks.decode("utf-8")


def test_mac_say_picks_indian_voices():
    assert mac_say_command("नमस्ते, काम हो गया।") == ["say", "-v", "Lekha", "नमस्ते, काम हो गया।"]
    assert mac_say_command("வணக்கம், நினைவூட்டல்.") == ["say", "-v", "Vani", "வணக்கம், நினைவூட்டல்."]
    assert mac_say_command("Reminder set.") == ["say", "-v", "Rishi", "Reminder set."]
    # Expression marks and markdown are stripped before passing to `say`
    assert mac_say_command("<happy>**ठीक है** [LAUGH]</happy>") == ["say", "-v", "Lekha", "ठीक है"]


def test_wav_to_float16k_and_offline_flag(monkeypatch):
    samples = wav_to_float16k(sample_wav(0.25))
    assert len(samples) == 4000
    monkeypatch.delenv("SARVAM_OFFLINE", raising=False)
    assert not is_offline_forced([])
    assert is_offline_forced(["--offline"])
    monkeypatch.setenv("SARVAM_OFFLINE", "1")
    assert is_offline_forced([])


def test_voice_agent_starts_offline_without_api_key(tmp_path, monkeypatch):
    from sarvam_voice.agent import VoiceAgent
    from sarvam_voice.tasks import TaskStore

    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    mode = ModeState(forced=True)
    speech = OfflineAwareSpeech(
        None, mode,
        local_stt=lambda audio: {"text": "दूध लाना है", "language": "hi-IN", "cached": False},
    )
    local_llm = FakeLocalLLM()
    voice = VoiceAgent(speech, Ledger(tmp_path / "log.jsonl", cap=300),
                       store=TaskStore(tmp_path / "tasks.db"),
                       mode=mode, get_local_llm=lambda: local_llm)
    try:
        events = list(voice.turn(sample_wav()))
        assert [e["type"] for e in events] == ["heard", "answer", "audio_local", "done"]
        assert events[0]["engine"] == "whisper" and events[0]["mode"] == "offline"
        assert events[1]["text"] == "दूध जोड़ दिया है।"
        assert events[2]["language"] == "hi-IN"
        assert local_llm.calls == 1
    finally:
        voice.close()


def test_one_failure_does_not_keep_the_app_offline(tmp_path):
    now = [0.0]
    calls = []

    def fails_once(request):
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(200, json={"transcript": "hi", "language_code": "en-IN"})

    mode = ModeState(clock=lambda: now[0])
    speech = OfflineAwareSpeech(
        SarvamSpeech("k", Ledger(tmp_path / "l"), None, httpx.Client(
            transport=httpx.MockTransport(fails_once))), mode,
        local_stt=lambda audio: {"text": "x", "language": "en-IN"})
    assert speech.transcribe(sample_wav())["engine"] == "whisper"
    assert speech.transcribe(sample_wav())["engine"] == "whisper"
    assert len(calls) == 1              # not asked again right away
    now[0] = 31
    assert speech.transcribe(sample_wav())["engine"] == "saaras"
    assert mode.status()["mode"] == "online"

    mode.set_forced(True)
    now[0] = 9999
    assert mode.offline                 # forced offline never expires


def test_the_local_model_is_not_told_to_act(tmp_path):
    from sarvam_voice.expression import Script
    asked = []

    class Local(FakeLocalLLM):
        def chat(self, messages, tools=None, on_token=None):
            asked.append(messages[0]["content"])
            return super().chat(messages, tools)

    def down(request):
        raise httpx.ConnectError("no network", request=request)

    gate = Gateway("k", Ledger(tmp_path / "l"), Local, httpx.Client(
        transport=httpx.MockTransport(down)), Script(), ModeState())
    b"".join(gate.chat({"model": "sarvam-105b", "messages": [
        {"role": "system", "content": "Help"}, {"role": "user", "content": "hi"}]}))
    assert "Your voice can act" not in asked[0]
