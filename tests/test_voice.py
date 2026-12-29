"""The voice loop against a fake Sarvam. No key, no network, no cost."""
import base64
import datetime as dt
import io
import json
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from sarvam_voice.agent import VoiceAgent
from sarvam_voice.ledger import BudgetExceeded, Ledger, render, stt_cost
from sarvam_voice.tasks import TaskStore, now, set_reminder
from sarvam_voice.speech import (SarvamSpeech, SpeechError, in_pieces,
                                 speakable, spoken_language)


def wav(seconds=1.0):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(b"\0\0" * int(16000 * seconds))
    return out.getvalue()


@pytest.fixture
def sarvam(tmp_path, monkeypatch):
    """(speech, ledger, requests seen) talking to a fake speech API."""
    monkeypatch.delenv("SARVAM_EARLY_TTS", raising=False)
    seen = []

    def answer(request):
        seen.append(request)
        assert request.headers["api-subscription-key"] == "test-key"
        if request.url.path == "/speech-to-text":
            return httpx.Response(200, json={"transcript": "नमस्ते",
                                             "language_code": "hi-IN"})
        if request.url.path == "/text-to-speech/stream":
            return httpx.Response(200, content=b"\1\0" * 500)
        return httpx.Response(200, json={
            "audios": [base64.b64encode(wav()).decode()]})

    ledger = Ledger(tmp_path / "log.jsonl", cap=300)
    client = httpx.Client(transport=httpx.MockTransport(answer))
    return (SarvamSpeech("test-key", ledger, tmp_path / "cache", client),
            ledger, seen)


@pytest.fixture
def make_voice(tmp_path, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    made = []

    def make(speech, ledger, path):
        made.append(VoiceAgent(speech, ledger, path,
                               TaskStore(tmp_path / "tasks.db")))
        return made[-1]
    yield make
    for voice in made:
        voice.close()


@pytest.fixture
def llm(tmp_path):
    """A fake OpenAI-compatible server, and a workflow pointing at it."""
    asked = []
    replies = [["\nनमस्ते, ", "कैसे मदद करूँ?"]]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            asked.append((self.path, self.headers.get("Authorization"),
                          json.loads(self.rfile.read(
                              int(self.headers["Content-Length"])))))
            def chunk(choices, usage=None):
                return b"data: " + json.dumps({
                    "id": "x", "object": "chat.completion.chunk", "created": 0,
                    "model": "sarvam-105b", "choices": choices,
                    "usage": usage}).encode() + b"\n\n"
            assert asked[-1][2]["stream"] is True
            reply = replies.pop(0) if len(replies) > 1 else replies[0]
            pieces = [chunk([{"index": 0, "finish_reason": None,
                              "delta": {"content": piece}
                              if isinstance(piece, str) else
                              {"tool_calls": [{"index": 0, "id": "c1",
                               "type": "function", "function": {
                                   "name": piece[0],
                                   "arguments": json.dumps(piece[1])}}]}}])
                      for piece in reply]
            body = b"".join([*pieces,
                             chunk([{"index": 0, "finish_reason": "stop",
                                     "delta": {}}]),
                             chunk([], {"prompt_tokens": 100,
                                        "completion_tokens": 20,
                                        "total_tokens": 120}),
                             b"data: [DONE]\n\n"])
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    text = (Path(__file__).parent.parent / "workflow.yml").read_text(encoding="utf-8")
    path = tmp_path / "workflow.yml"
    path.write_text(text.replace("https://api.sarvam.ai/v2",
                                 f"http://127.0.0.1:{server.server_port}/v2"),
                    encoding="utf-8")
    yield path, asked, replies
    server.shutdown()


def test_a_spoken_turn_goes_through_ovat(sarvam, llm, make_voice):
    speech, ledger, seen = sarvam
    path, asked, _ = llm
    voice = make_voice(speech, ledger, path)
    events = list(voice.turn(wav()))
    assert [e["type"] for e in events] == ["heard", "answer", "audio", "done"]
    assert events[1]["text"] == "नमस्ते, कैसे मदद करूँ?"
    url, auth, body = asked[0]
    assert url == "/v2/chat/completions" and auth == "Bearer test-key"
    assert body["model"] == "sarvam-105b" and body["max_tokens"] == 8192
    assert body["messages"][-1]["content"] == "नमस्ते"
    assert "Current time in India: " in body["messages"][0]["content"]
    assert {t["function"]["name"] for t in body["tools"]} == {
        "add_todos", "list_tasks", "complete_todo", "edit_todo", "delete_todo",
        "set_todo_priority", "set_reminder", "edit_reminder", "delete_reminder",
        "save_memory", "list_memories", "delete_memory",
        "draft_message", "read_bill", "complete_reminder"}
    assert b"codemix" in seen[0].content
    spoken = json.loads(seen[1].content)
    assert spoken["language_code"] == "hi-IN"
    assert spoken["speaker"] == "aparna_hi_customer"
    assert len(ledger.entries()) == 3

    voice.reset()
    assert [m["role"] for m in voice.agent.session.snapshot()] == ["system"]


def test_a_failed_answer_is_not_spoken_or_remembered(sarvam, llm, make_voice):
    speech, ledger, seen = sarvam
    path, _, replies = llm
    replies[0] = []
    voice = make_voice(speech, ledger, path)
    with pytest.raises(SpeechError):
        list(voice.turn(wav()))
    assert [r.url.path for r in seen] == ["/speech-to-text"]
    assert [m["role"] for m in voice.agent.session.snapshot()] == ["system"]


def soon(minutes=5):
    return (now() + dt.timedelta(minutes=minutes)).strftime("%Y-%m-%d %H:%M")


@pytest.mark.parametrize("tool, arguments, kind, expected", [
    ("add_todos", {"items": ["दूध लाना", "बिल भरना"]}, "todos",
     ["दूध लाना", "बिल भरना"]),
    ("set_reminder", {"text": "माँ को फ़ोन करना", "when": soon()}, "reminders",
     ["माँ को फ़ोन करना"]),
    ("draft_message", {"recipient": "रवि", "text": "मैं दस मिनट में पहुँचूँगा।"},
     "drafts", ["मैं दस मिनट में पहुँचूँगा।"]),
])
def test_a_spoken_task_gets_done(sarvam, llm, make_voice, tool, arguments,
                                 kind, expected):
    """Speech in, OVAT calls the MCP tool, the task is saved, speech out."""
    speech, ledger, _ = sarvam
    path, asked, replies = llm
    replies[:] = [[(tool, arguments)], ["हो गया।"]]
    voice = make_voice(speech, ledger, path)
    events = list(voice.turn(wav()))
    assert events[1]["tools"] == [tool] and events[2]["type"] == "audio"
    assert [x["text"] for x in voice.store.snapshot()[kind]] == expected
    assert asked[1][2]["messages"][-1]["role"] == "tool"


def test_a_due_reminder_is_spoken_once(sarvam, llm, make_voice):
    speech, ledger, _ = sarvam
    voice = make_voice(speech, ledger, llm[0])
    number = voice.store.add_reminder("दवा लेना", now())
    assert voice.store.snapshot()["due"] == [number]
    given = voice.remind(number)
    assert given["text"] == "दवा लेना" and given["wav"]
    assert voice.remind(number) is None


def test_a_reminder_needs_a_real_future_time(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_TASKS_DB", str(tmp_path / "t.db"))
    call = getattr(set_reminder, "fn", set_reminder)
    assert call("x", "tomorrow").startswith("Error")
    assert call("x", soon(-5)).startswith("Error")
    assert TaskStore().reminders() == []
    call("x", soon()), call("x", soon())        # asked twice, saved once
    assert len(TaskStore().reminders()) == 1


def test_the_same_audio_is_paid_for_once(sarvam):
    speech, ledger, seen = sarvam
    assert not speech.transcribe(wav())["cached"]
    assert speech.transcribe(wav())["cached"]
    assert len(seen) == len(ledger.entries()) == 1


def test_streamed_speech_is_paid_for_once(sarvam):
    speech, ledger, seen = sarvam
    first = b"".join(speech.stream("नमस्ते"))
    assert first == b"\1\0" * 500 == b"".join(speech.stream("नमस्ते"))
    assert len(seen) == len(ledger.entries()) == 1
    assert json.loads(seen[0].content)["output_audio_codec"] == "linear16"


def test_long_text_is_all_said_in_parts_that_end_at_sentences(sarvam):
    speech, _, seen = sarvam
    text = " ".join(f"यह वाक्य नंबर {n} है।" for n in range(400))
    parts = in_pieces(text)
    assert " ".join(parts) == text and max(map(len, parts)) <= 2500
    assert all(part.endswith("।") for part in parts)
    b"".join(speech.stream(text))
    assert [json.loads(r.content)["text"] for r in seen] == parts


def test_an_early_access_voice_is_used_but_never_named(sarvam, monkeypatch):
    speech, ledger, seen = sarvam
    monkeypatch.setenv("SARVAM_EARLY_TTS", "secret:model,voice_hi,voice_en")
    b"".join(speech.stream("यह एक वाक्य है। " * 60))
    sent = [json.loads(r.content) for r in seen]
    assert {(x["model"], x["speaker"]) for x in sent} == {("secret:model", "voice_hi")}
    assert max(len(x["text"]) for x in sent) <= 500
    assert "secret" not in ledger.path.read_text(encoding="utf-8")


def test_nothing_is_sent_past_the_cap(sarvam):
    speech, ledger, seen = sarvam
    ledger.record("test", "", 299.9999)
    with pytest.raises(BudgetExceeded):
        speech.transcribe(wav())
    assert seen == []


def test_long_or_broken_audio_is_refused_before_paying(sarvam):
    speech, _, seen = sarvam
    for bad in (wav(31), b"not audio"):
        with pytest.raises(SpeechError):
            speech.transcribe(bad)
    assert seen == []


def test_an_api_error_does_not_leak_the_key(tmp_path):
    client = httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(403, json={"error": {"message": "bad key"}})))
    speech = SarvamSpeech("secret-key", Ledger(tmp_path / "l"), None, client)
    with pytest.raises(SpeechError) as error:
        speech.transcribe(wav())
    assert "403" in str(error.value) and "secret-key" not in str(error.value)


def test_replies_are_cleaned_and_spoken_in_their_script():
    assert speakable("**ठीक है**\n- [दूध](http://x.y) लाना") == "ठीक है दूध लाना"
    assert speakable("वाह! 😍✨ मज़ा आया ❤️") == "वाह! मज़ा आया"
    assert spoken_language("कल मिलते हैं", None) == "hi-IN"
    assert spoken_language("उद्या भेटू", "mr-IN") == "mr-IN"
    assert spoken_language("நாளை", None) == "ta-IN"
    assert spoken_language("See you", "hi-IN") == "en-IN"


def test_the_log_adds_up():
    assert stt_cost(60) == 0.49
    text = render([{"at": "t", "product": "p", "units": "u", "inr": 1.25}], 300)
    assert "Rs 1.25" in text
