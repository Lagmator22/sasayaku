"""Each visitor has a workspace of their own; a turn can be stopped; the role
and the language a person picked reach the model."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import httpx
import pytest
from starlette.testclient import TestClient

from sarvam_voice import sandbox
from sarvam_voice.agent import SpokenReply, first_sentences, with_clock
from sarvam_voice.gateway import Gateway, effort
from sarvam_voice.ledger import ROOT, Ledger
from sarvam_voice.swarm_voice import ReminderWatcher, VoiceEventBus
from sarvam_voice.tasks import TaskStore, now
from sarvam_voice.web_tui import create_app
from sarvam_voice.workspaces import (Shared, TooManyVisitors, Workspace,
                                     Workspaces, start_workspace)


def plain(base, url, folder, env=None):
    """A workflow without tools: nothing here talks to a model."""
    out = Path(folder) / "wf.yml"
    out.write_text(f"model:\n  name: sarvam-105b\n  ovms_url: {url}/v3\n"
                   "agent:\n  type: native\n  system_prompt: Hello\n")
    return out


@pytest.fixture
def site(tmp_path):
    ledger = Ledger(tmp_path / "log.jsonl", cap=300)
    shared = Shared()
    ws = Workspaces(tmp_path / "ws", lambda wid, folder: start_workspace(
        wid, folder, "test-key", ledger, shared, ROOT / "workflow-pro.yml", plain), spares=1)
    app, _ = create_app("http://127.0.0.1:1", "http://127.0.0.1:1",
                        ROOT / "workflow-pro.yml", ledger, workspaces=ws)
    yield app, ws
    ws.close()


def visitor(app):
    client = TestClient(app, headers={"X-Voice-Agent": "1"})
    client.get("/")
    return client


def test_people_do_not_see_each_other(site):
    app, _ = site
    a, b = visitor(app), visitor(app)
    a.post("/api/todos", json={"text": "only mine"})
    a.post("/api/memories", json={"key": "name", "content": "Asha"})
    a.post("/api/prefs", json={"pace": 1.4})
    assert [t["text"] for t in a.get("/api/tasks").json()["todos"]] == ["only mine"]
    assert b.get("/api/tasks").json()["todos"] == []
    assert b.get("/api/memories").json()["memories"] == []
    assert b.get("/api/prefs").json()["pace"] == 1.0
    assert b.get("/api/audit").json()["entries"] == []


def test_a_page_without_a_cookie_gets_one_and_no_data(site):
    app, ws = site
    bare = TestClient(app, headers={"X-Voice-Agent": "1"})
    assert bare.get("/api/tasks").status_code == 401
    assert bare.get("/api/tasks").status_code == 200        # it has one now


def test_files_and_voice_outlive_a_restart(site):
    app, ws = site
    a = visitor(app)
    a.post("/api/todos", json={"text": "still here"})
    a.post("/api/prefs", json={"pace": 1.4})
    for w in list(ws._open.values()):
        ws._open.pop(w.id)
        w.stop()
    assert [t["text"] for t in a.get("/api/tasks").json()["todos"]] == ["still here"]
    assert a.get("/api/prefs").json()["pace"] == 1.4


def test_only_a_hash_of_the_cookie_is_kept(site, tmp_path):
    app, _ = site
    a = visitor(app)
    a.get("/api/tasks")
    assert a.cookies["sasayaku_ws"] not in (tmp_path / "ws" / "visitors.json").read_text()


def test_new_visitors_are_limited(tmp_path):
    ws = Workspaces(tmp_path, lambda wid, f: Workspace(wid, f, "", None, {}, lambda: None), spares=0)
    with pytest.raises(TooManyVisitors):
        for _ in range(31):
            ws.of(ws.new_token())
    ws.close()


def test_another_site_cannot_open_the_terminal(site):
    app, _ = site
    a = visitor(app)
    with pytest.raises(Exception):
        with a.websocket_connect("/ws/term", headers={"Origin": "https://evil.example"}):
            pass


def test_only_our_own_pages_may_ask():
    from sarvam_voice.web_tui import _ours
    host = {"Host": "app.example"}
    assert _ours(host) and _ours({**host, "Origin": "https://app.example"})
    for origin in ("null", "", "file://", "https://evil.example"):
        assert not _ours({**host, "Origin": origin})


def test_role_and_language_reach_the_model(tmp_path):
    sent = {}

    def answer(request):
        sent.update(json.loads(request.content))
        return httpx.Response(200, text="data: [DONE]\n\n")

    gate = Gateway("k", Ledger(tmp_path / "l.jsonl", cap=9),
                   client=httpx.Client(transport=httpx.MockTransport(answer)))
    prompt = with_clock("BASE", "You are a pirate.", memory_block="", emotion_level="warm",
                        reply_language="ta-IN", explicit_language=True)
    list(gate.chat({"model": "sarvam-105b", "messages": [
        {"role": "system", "content": prompt}, {"role": "user", "content": "hi"}]}))
    got = sent["messages"][0]["content"]
    assert "You are a pirate." in got and "WARM" in got and "Tamil" in got
    assert got.count("Current time in India") == 1
    assert sent["reasoning_effort"] == "none"


def test_deep_mode_thinks():
    deep = [{"role": "system", "content": with_clock("B", memory_block="", thinking_mode="deep")},
            {"role": "user", "content": "hi"}]
    assert effort(deep) == "medium"


def test_the_first_sentence_is_ready_before_the_rest():
    assert first_sentences("Hello! I am here. And", 12) == "Hello! I am here. "
    assert first_sentences("Dr. Rao is", 1) == ""
    assert first_sentences("मैं यहाँ हूँ। और", 5) == "मैं यहाँ हूँ। "


class Slow:
    """The first part takes longest: order must not depend on speed."""
    def __init__(self): self.said = []
    def speak(self, text, language=None):
        time.sleep(0.2 if not self.said else 0)
        self.said.append(text)
        return {"audio": text.encode(), "language": "en-IN"}


def test_a_reply_is_spoken_once_and_in_order():
    voice = SpokenReply(Slow(), "en-IN")
    for piece in ("Hello there, ", "friend. ", "This is the second one. "):
        voice.write(piece)
    voice.finish("Hello there, friend. This is the second one. Third.")
    out = []
    while voice.waiting:
        out += list(voice.ready_now(wait=0.05))
    voice.close()
    import base64
    text = " ".join(base64.b64decode(e["wav"]).decode().strip() for e in out)
    assert text == "Hello there, friend. This is the second one. Third."


def test_a_reminder_waits_for_someone_and_is_not_done_by_being_said(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    rid = store.add_reminder("Go to gym", now())
    here = []
    watcher = ReminderWatcher(store, VoiceEventBus(), someone_there=lambda: bool(here))
    assert watcher.check_once() == []
    here.append(1)
    assert len(watcher.check_once()) == 1 and watcher.check_once() == []
    [r] = store.reminders(include_done=True)
    assert r["fired"] == 1 and r["done"] == 0
    store.set_reminder_done(rid)
    assert store.reminders(include_done=True)[0]["done"] == 1


def test_a_ticked_reminder_is_never_said(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    store.set_reminder_done(store.add_reminder("Go to gym", now()))
    assert store.due() == []


def test_moving_keeps_the_priority(tmp_path):
    store = TaskStore(tmp_path / "t.db")
    a, b = store.add_todo("a", "urgent"), store.add_todo("b", "low")
    store.move_todo(b, "up")
    assert [(t["id"], t["priority"]) for t in store.todos()] == [(b, 0), (a, 30)]


def test_a_slow_event_is_not_missed():
    bus = VoiceEventBus()
    first = bus.publish("x", "main", "one", speak=False)
    assert [e["text"] for e in bus.after(0)] == ["one"]
    bus.publish("x", "main", "two", speak=False)
    assert [e["text"] for e in bus.after(first["pos"])] == ["two"]
    assert len(bus.after(99)) == 2          # from before a restart


def test_visitors_cannot_reach_the_host(tmp_path, monkeypatch):
    monkeypatch.setenv("PUBLIC_SANDBOX", "1")
    monkeypatch.setenv("VOICE_BOOKS_DIR", str(tmp_path / "mine"))
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "ok.txt").write_text("x")
    (tmp_path / ".env").write_text("KEY=1")
    assert sandbox.may_read(tmp_path / "mine" / "ok.txt")
    assert not sandbox.may_read(tmp_path / ".env")
    assert not sandbox.may_read(tmp_path / "mine" / ".." / ".env")
    for url in ("http://127.0.0.1:8793/", "file:///etc/passwd", "http://[::1]/", "http://169.254.169.254/"):
        assert sandbox.why_not_url(url)


def test_the_way_out_leads_only_to_the_internet(monkeypatch):
    monkeypatch.setenv("PUBLIC_SANDBOX", "1")
    way = sandbox.way_out()
    assert httpx.get("http://127.0.0.1:80/", proxy=way).status_code == 403
    with pytest.raises(httpx.ProxyError):
        httpx.get("https://localhost/", proxy=way)
    # A name that looked fine and then points here (DNS rebinding).
    monkeypatch.setattr(sandbox.socket, "getaddrinfo",
                        lambda *a, **k: [(2, 1, 6, "", ("10.0.0.5", 80))])
    with pytest.raises(PermissionError):
        sandbox._connect("innocent.example", 80)


def test_one_person_drives_the_desktop():
    from sarvam_voice.server import Lease
    desk, a, b = Lease(), object(), object()
    assert desk.take(a) and desk.take(a) and not desk.take(b)
    assert desk.held_by_other(b) and not desk.held_by_other(a)
    desk.drop(b)
    assert not desk.take(b)
    desk.drop(a)
    assert desk.take(b)


def test_a_voice_note_needs_consent_and_a_fitting_sample(tmp_path):
    import base64
    import io
    import wave

    from sarvam_voice.own_voice import OwnVoice
    from sarvam_voice.speech import SpeechError

    def sample(seconds):
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(8000)
            w.writeframes(b"\1\0" * 8000 * seconds)
        return out.getvalue()

    asked = []

    def answer(request):
        asked.append(request.content)
        return httpx.Response(200, json={"audio_b64": base64.b64encode(b"mp3").decode(), "audio_duration": 1.5})

    mine = OwnVoice("k", Ledger(tmp_path / "l.jsonl", cap=9),
                    client=httpx.Client(transport=httpx.MockTransport(answer)))
    assert mine.say("Hello", sample(6), "hi-IN")["audio"] == b"mp3"
    assert b"hi-IN" in asked[0]
    for bad in (sample(2), sample(20)):
        with pytest.raises(SpeechError):
            mine.say("Hello", bad, "hi-IN")
    assert len(asked) == 1


def test_no_voice_note_without_consent(site):
    app, _ = site
    r = visitor(app).post("/api/voice-note", json={"text": "hi", "language": "hi-IN", "sample": ""})
    assert r.status_code == 400 and "own voice" in r.json()["message"]


def test_unknown_tags_are_never_spoken():
    from sarvam_voice.expression import clean, sanitize_for_tts
    assert clean("<neutral>Hello</neutral>") == "Hello"
    assert sanitize_for_tts("<weird>Hello <happy>there</happy>") == "Hello <happy>there</happy>"


def test_live_questions_are_looked_up():
    from sarvam_voice.agent import LIVE
    for q in ("What are today's top headlines?", "Gold price in India", "आज का मौसम कैसा है", "Who won the match?"):
        assert LIVE.search(q), q
    for q in ("Remind me to call mom", "Who are you?", "Explain why the sky is blue"):
        assert not LIVE.search(q), q
