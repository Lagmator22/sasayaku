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

    # Expressive mode keeps ONE consistent speaker across Punjabi/Hindi/English unless user picks a specific voice
    sp.emotion_level = "expressive"
    _, lang, model, speaker = sp._voice("ਸਤ ਸ੍ਰੀ ਅਕਾਲ", "pa-IN")
    assert lang == "pa-IN"
    assert model == "early-test-model"
    assert speaker == "hi_spk"
    sp.speaker_override = "harpreet_pa_narration"
    _, lang2, model2, speaker2 = sp._voice("ਸਤ ਸ੍ਰੀ ਅਕਾਲ", "pa-IN")
    assert lang2 == "pa-IN" and model2 == "early-test-model" and speaker2 == "harpreet_pa_narration"
    sp.speaker_override = "auto"

    # Emotion level "off" falls back to fast Flash / standard Bulbul
    sp.emotion_level = "off"
    _, lang2, model2, _ = sp._voice("नमस्ते", "hi-IN")
    assert lang2 == "hi-IN"
    assert model2 == "bulbul:v4-flash"

    # Voice preset & Malayalam/Odia expressive support
    sp.emotion_level = "expressive"
    sp.voice_preset = "soft"
    _, _, _, spk_hi = sp._voice("नमस्ते", "hi-IN")
    assert spk_hi == "simran_hi_latenight"
    _, lang_ml, model_ml, spk_ml = sp._voice("നമസ്കാരം", "ml-IN")
    assert lang_ml == "ml-IN" and model_ml == "early-test-model" and spk_ml == "simran_hi_latenight"


def test_expression_sanitize_and_marked_chunk_splitting():
    from sarvam_voice.expression import sanitize_for_tts, split_marked_pieces

    cleaned = sanitize_for_tts("<happy>Hello! (whispering) [LAUGH][/LAUGH] <lust>Stay.</lust></happy>")
    assert "(whispering)" not in cleaned
    assert "[/LAUGH]" not in cleaned
    assert "<happy>" in cleaned and "[LAUGH]" in cleaned and "<lust>" in cleaned

    # Spoken-number, year, date, currency & Markdown calibration for expressive TTS
    spoken = sanitize_for_tts("<happy>**Welcome** to 2026! Budget is ₹750 on 28/12/2026 at 2:15 PM (95% ready). [LAUGH]</happy>")
    assert "**" not in spoken
    assert "twenty twenty-six" in spoken
    assert "2026" not in spoken
    assert "seven hundred fifty rupees" in spoken
    assert "twenty-eighth December twenty twenty-six" in spoken
    assert "two fifteen PM" in spoken
    assert "ninety-five percent" in spoken
    assert spoken.startswith("<happy>") and "[LAUGH]</happy>" in spoken

    # Long text > 500 chars repeats active emotion tag in each continuation chunk
    long_txt = "<happy>" + ("This is an expressive sentence for testing. " * 20) + "</happy>"
    parts = split_marked_pieces(long_txt, limit=260)
    assert len(parts) >= 3
    assert all(p.startswith("<happy>") for p in parts)
    assert all(len(p) <= 270 for p in parts)


def test_skydive_annotations_speed_and_stop():
    desktop_mcp.clear_annotations()
    ann = desktop_mcp.add_annotation(1200, -50, label="Search Button", shape="circle", color="#38bdf8")
    assert ann["x"] == 1000.0 and ann["y"] == 0.0
    assert len(desktop_mcp.get_annotations()) == 1
    assert desktop_mcp.set_mouse_speed("slow") == "slow"
    assert desktop_mcp.get_mouse_speed() == "slow"
    desktop_mcp.set_mouse_speed("normal")
    desktop_mcp.request_stop()
    assert desktop_mcp.is_stopped() is True
    desktop_mcp.clear_stop()
    assert desktop_mcp.is_stopped() is False
    desktop_mcp.clear_annotations()
    assert desktop_mcp.get_annotations() == []
    assert "APPROVAL_REQUIRED" in desktop_mcp.desktop_mouse("click", 500, 500, target_label="Delete All", confirmed=False)


def test_enterprise_audit_sha256_chain_and_tamper_detection(tmp_path):
    from sarvam_voice.audit import EnterpriseAuditLog

    log = EnterpriseAuditLog(tmp_path / "audit.jsonl")
    log.update_policy({"role": "Finance & Ops", "prism_threshold": 0.6})
    e1 = log.record(event_type="prism_check", action="Wire transfer", decision="FLAGGED", risk_probability=0.92)
    e2 = log.record(event_type="desktop_action", action="click: Approve", decision="MAKER_CHECKER_APPROVED")
    assert e2["prev_hash"] == e1["entry_hash"]
    check = log.verify_chain()
    assert check["valid"] is True and check["count"] == 2
    csv_out = log.export_csv()
    assert "Wire transfer" in csv_out and "Finance & Ops" in csv_out

    # Tamper with file and prove SHA-256 chain catches it!
    raw = (tmp_path / "audit.jsonl").read_text(encoding="utf-8").replace("Wire transfer", "Safe transfer")
    (tmp_path / "audit.jsonl").write_text(raw, encoding="utf-8")
    tampered = log.verify_chain()
    assert tampered["valid"] is False and tampered["broken_at"] == 1


def test_prism_check_skydive_done_and_dictate(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url == httpx.URL("https://api.sarvam.ai/v2/systemone"):
            return httpx.Response(200, json={
                "model": "sarvam-prism",
                "answers": {"goal_completed": {"type": "noul", "noul": 0.91}},
            })
        if request.url == httpx.URL("https://api.sarvam.ai/v2/dictate"):
            return httpx.Response(200, json={"text": "Meet me at 5 PM tomorrow."})
        return httpx.Response(404)

    ledger = Ledger(tmp_path / "log.jsonl", cap=750)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    prism = PrismClient("test-key", ledger, client=client)
    assert prism.check_skydive_done("open a tab", ["shortcut(cmd+t) -> Opened"], "Google Chrome") is True
    assert prism.check_skydive_done("open a tab", [], "Google Chrome") is False
    assert prism.dictate(b"RIFF....WAVE", language_code="en-IN") == "Meet me at 5 PM tomorrow."


def test_android_uiautomator_xml_som_parser_and_find():
    from sarvam_voice import android_mcp

    sample_xml = """<?xml version='1.0' encoding='UTF-8' standalone='yes' ?>
    <hierarchy rotation="0">
      <node index="0" text="" resource-id="" class="android.widget.FrameLayout" clickable="false" enabled="true" bounds="[0,0][1080,2400]">
        <node index="1" text="Search chats" resource-id="com.whatsapp:id/search_bar" class="android.widget.EditText" clickable="true" enabled="true" bounds="[40,120][1040,240]" />
        <node index="2" text="" content-desc="New chat" resource-id="com.whatsapp:id/fab" class="android.widget.ImageButton" clickable="true" enabled="true" bounds="[860,2040][1020,2200]" />
        <node index="3" text="Disabled" class="android.widget.Button" clickable="true" enabled="false" bounds="[40,300][240,380]" />
      </node>
    </hierarchy>"""

    els = android_mcp.parse_uiautomator_xml(sample_xml, screen_w=1080, screen_h=2400)
    assert len(els) == 2
    assert els[0]["id"] == 1 and els[0]["text"] == "Search chats"
    assert els[0]["x"] == 500 and els[0]["y"] == 75
    hit = android_mcp.android_find_element(els, "new chat")
    assert hit is not None and hit["x"] == 870 and hit["y"] == 884


def test_overlay_style_and_tap_dedup():
    st = desktop_mcp.set_overlay_style(bg_color="#4ade80", text_color="#0b1220")
    assert st["bg_color"] == "#4ade80" and st["text_color"] == "#0b1220"
    desktop_mcp.clear_annotations()
    desktop_mcp.add_annotation(100, 100, label="First", shape="tap")
    desktop_mcp.add_annotation(200, 200, label="Second", shape="tap")
    taps = [a for a in desktop_mcp.get_annotations() if a["shape"] == "tap"]
    # New tap replaces stale tap so multiple tap circles never pile up
    assert len(taps) == 1 and taps[0]["x"] == 200.0
    box = desktop_mcp.add_annotation(500, 820, label="Ask ChatGPT", shape="box", w=340, h=48)
    assert box["w"] == 340.0 and box["h"] == 48.0 and box["shape"] == "box"
    desktop_mcp.set_overlay_style(bg_color="#ffffff", text_color="#0b1220")
    desktop_mcp.clear_annotations()


def test_frame_diff_score_and_web_destinations():
    import io
    from PIL import Image

    buf1, buf2 = io.BytesIO(), io.BytesIO()
    Image.new("RGB", (64, 64), (10, 10, 10)).save(buf1, format="JPEG")
    Image.new("RGB", (64, 64), (240, 240, 240)).save(buf2, format="JPEG")
    b1, b2 = buf1.getvalue(), buf2.getvalue()
    assert desktop_mcp.frame_diff_score(b1, b1) == 0.0
    assert desktop_mcp.frame_diff_score(b1, b2) > 0.75
    assert desktop_mcp.KNOWN_WEB_DESTINATIONS["chatgpt"] == "https://chatgpt.com"


def test_persistent_user_memory_and_task_priority_crud(tmp_path):
    from datetime import timedelta
    from sarvam_voice.agent import with_clock
    from sarvam_voice.tasks import now

    store = TaskStore(tmp_path / "tasks.db")
    # Priority todo creation & updates
    lo = store.add_todo("Low item", priority="low")
    hi = store.add_todo("Urgent item", priority="urgent")
    ordered = store.todos()
    assert ordered[0]["id"] == hi and ordered[1]["id"] == lo
    assert store.set_todo_priority(lo, "urgent") is True
    assert store.delete_todo(hi) is True
    assert [t["id"] for t in store.todos()] == [lo]

    # Reminder creation & deletion
    rid = store.add_reminder("Call doctor", now() + timedelta(hours=2))
    assert any(r["id"] == rid for r in store.reminders())
    assert store.delete_reminder(rid) is True
    assert store.reminders() == []

    # Persistent memory: upsert without duplicate errors & automatic prompt injection
    m1 = store.save_memory("user_role", "MBBS medical student in Delhi", category="profile")
    assert m1["status"] == "saved"
    m_dup = store.save_memory("user_role", "MBBS medical student in Delhi", category="profile")
    assert m_dup["status"] == "unchanged"
    m_same_content = store.save_memory("other_key", "MBBS medical student in Delhi", category="profile")
    assert m_same_content["status"] == "already_saved"
    assert len(store.memories()) == 1

    m_upd = store.save_memory("user_role", "Final-year MBBS student building Sasayaku", category="profile")
    assert m_upd["status"] == "saved" and len(store.memories()) == 1
    prompt_out = with_clock("Base system prompt.", memory_block=store.memory_prompt_block())
    assert "Persistent user memory" in prompt_out
    assert "Final-year MBBS student building Sasayaku" in prompt_out
    assert store.delete_memory("user_role") is True
    assert store.memories() == []


def test_focus_hazard_detection_for_ide_sidebar_and_rename(monkeypatch):
    import json
    def fake_run(payload):
        return lambda cmd, timeout=1.5: (0, json.dumps(payload), "")

    monkeypatch.setattr(desktop_mcp, "IS_MAC", True)
    monkeypatch.setattr(desktop_mcp, "_ensure_mac_win_binary", lambda: "/tmp/fake_skydive_win")

    # 1. VS Code Explorer tree -> sidebar_tree hazard
    monkeypatch.setattr(desktop_mcp, "_run", fake_run({
        "ok": True, "app": "Code", "role": "AXOutline", "desc": "Files Explorer",
        "title": "", "placeholder": "", "dom_classes": "monaco-list explorer-folders-view",
        "editable": False, "x": 90, "y": 210, "w": 180, "h": 500,
    }))
    f_tree = desktop_mcp.get_focused_element()
    assert f_tree["hazard"] == "sidebar_tree"

    # 2. VS Code inline rename box -> file_rename_input hazard
    monkeypatch.setattr(desktop_mcp, "_run", fake_run({
        "ok": True, "app": "Code", "role": "AXTextField", "desc": "Type file name",
        "title": "", "placeholder": "Type file name", "dom_classes": "input",
        "editable": True, "x": 110, "y": 190, "w": 160, "h": 22,
    }))
    f_ren = desktop_mcp.get_focused_element()
    assert f_ren["hazard"] == "file_rename_input"

    # 3. VS Code main editor textarea -> NO hazard!
    monkeypatch.setattr(desktop_mcp, "_run", fake_run({
        "ok": True, "app": "Code", "role": "AXTextArea", "desc": "Editor content",
        "title": "", "placeholder": "", "dom_classes": "inputarea monaco-mouse-cursor-text",
        "editable": True, "x": 540, "y": 380, "w": 680, "h": 520,
    }))
    f_ed = desktop_mcp.get_focused_element()
    assert f_ed["hazard"] == "" and f_ed["editable"] is True


def test_skydive_enforces_single_action_per_screenshot_and_focus_guard(tmp_path, monkeypatch):
    import io
    import json
    import threading
    from http.server import ThreadingHTTPServer
    from PIL import Image
    from sarvam_voice import server as web
    from sarvam_voice.local_speech import ModeState
    from sarvam_voice.tasks import TaskStore

    # Ensure offline/mock vision path is used (no real network calls)
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    monkeypatch.setattr(desktop_mcp, "_enabled", lambda: True)
    monkeypatch.setattr(desktop_mcp, "list_browser_tabs", lambda: [])
    monkeypatch.setattr(desktop_mcp, "get_system_snapshot", lambda fast=True: {"os": "macOS", "front_app": "Code", "front_window": "Untitled-1"})
    monkeypatch.setattr(desktop_mcp, "extract_screen_elements", lambda jpg: [{"id": 1, "role": "text", "text": "Editor", "x": 520, "y": 360, "w": 400, "h": 300}])
    monkeypatch.setattr(desktop_mcp, "annotate_som_jpeg", lambda jpg, els, quality=74: jpg)
    monkeypatch.setattr(desktop_mcp, "add_annotation", lambda **kw: kw)
    monkeypatch.setattr(desktop_mcp, "desktop_open_app", lambda app: f"Opened {app}.")

    captures = []
    def fake_capture(**kw):
        captures.append(len(captures) + 1)
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (20 * len(captures) % 255, 30, 40)).save(buf, format="JPEG")
        return buf.getvalue()
    monkeypatch.setattr(desktop_mcp, "capture_screen_jpeg", fake_capture)

    # Step 1: Explorer sidebar is focused (hazard!). Step 2+: Editor is focused!
    focus_seq = [
        {"ok": True, "app": "Code", "role": "AXOutline", "desc": "Files Explorer", "title": "", "editable": False, "x": 90, "y": 200, "hazard": "sidebar_tree"},
        {"ok": True, "app": "Code", "role": "AXTextArea", "desc": "Editor content", "title": "", "editable": True, "x": 520, "y": 360, "hazard": ""},
        {"ok": True, "app": "Code", "role": "AXTextArea", "desc": "Editor content", "title": "", "editable": True, "x": 520, "y": 360, "hazard": ""},
        {"ok": True, "app": "Code", "role": "AXTextArea", "desc": "Editor content", "title": "", "editable": True, "x": 520, "y": 360, "hazard": ""},
    ]
    focus_idx = [0]
    def fake_focus():
        i = min(focus_idx[0], len(focus_seq) - 1)
        return focus_seq[i]
    monkeypatch.setattr(desktop_mcp, "get_focused_element", fake_focus)

    executed_ops = []
    def fake_mouse(action, x, y, **kw):
        executed_ops.append((action, x, y))
        focus_idx[0] += 1  # Clicking editor moves focus to AXTextArea!
        return f"Clicked ({x},{y})"
    def fake_type(text="", shortcut="", press_enter=False, confirmed=False):
        executed_ops.append(("type" if text else "shortcut", text or shortcut))
        return "Done"
    monkeypatch.setattr(desktop_mcp, "native_mouse", fake_mouse)
    monkeypatch.setattr(desktop_mcp, "desktop_type_and_shortcut", fake_type)

    # Fake VLM:
    # Call 1: tries to type multiline code while Explorer sidebar is focused -> MUST BE BLOCKED!
    # Call 2: returns a multi-action batch [click editor, type code] + done_after=True -> MUST ONLY CLICK (1 action!)
    # Call 3: after fresh screenshot verifying editor focus, emits type code -> executes paste!
    # Call 4: after fresh screenshot verifying code is visible, emits done!
    vlm_calls = [0]
    class FakeVision:
        def explain(self, img_jpg, question="", mime="image/jpeg", citation=""):
            vlm_calls[0] += 1
            if vlm_calls[0] == 1:
                return json.dumps({"action": "type", "text": "def binary_search(a, x):\n    return 0"})
            if vlm_calls[0] == 2:
                assert "BLOCKED typing into sidebar_tree" in question
                return json.dumps({
                    "actions": [
                        {"action": "click", "x": 520, "y": 360, "label": "Editor canvas"},
                        {"action": "type", "text": "SHOULD_NOT_BATCH"},
                    ],
                    "done_after": True,
                })
            if vlm_calls[0] == 3:
                return json.dumps({"action": "type", "text": "def binary_search(a, x):\n    return 0"})
            return json.dumps({"action": "done", "summary": "Verified binary search code in editor."})

    class FakeVoice:
        store = TaskStore(tmp_path / "t.db")
        ledger = Ledger(tmp_path / "l.jsonl", cap=750)
        speech = None

    class FakeGate:
        def models(self):
            return []

    handler = web.make_handler(FakeVoice(), FakeGate(), mode=ModeState(forced=True), vision=FakeVision())
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    monkeypatch.setattr(web, "LOCAL_HOSTS", web.LOCAL_HOSTS | {f"127.0.0.1:{port}"})
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        r = httpx.post(
            f"http://127.0.0.1:{port}/api/desktop/skydive",
            headers={"Host": f"127.0.0.1:{port}", "X-Voice-Agent": "1", "X-Mute-TTS": "1"},
            json={"goal": "write binary search code in vs code", "max_steps": 6},
            timeout=15.0,
        )
        assert r.status_code == 200
        events = [json.loads(line) for line in r.text.splitlines() if line.strip()]
    finally:
        srv.shutdown()

    # Proves: 4 fresh screenshots taken (1 per step), sidebar type was BLOCKED, batch was split to 1 click per screenshot!
    assert len(captures) == 4
    assert ("type", "SHOULD_NOT_BATCH") not in executed_ops
    assert executed_ops == [("click", 520.0, 360.0), ("type", "def binary_search(a, x):\n    return 0")]
    assert any(e.get("action") == "focus_guard" for e in events)
    assert events[-1]["type"] == "done" and "binary search" in events[-1]["summary"].lower()


def test_locate_question_never_opens_tab_and_replaces_old_boxes(tmp_path, monkeypatch):
    import io
    import json
    import threading
    from http.server import ThreadingHTTPServer
    from PIL import Image
    from sarvam_voice import server as web
    from sarvam_voice.local_speech import ModeState
    from sarvam_voice.tasks import TaskStore

    # 1. Verify adding a second box annotation replaces the previous box (no overlapping clutter!)
    desktop_mcp.clear_annotations()
    desktop_mcp.add_annotation(120, 80, label="First box", shape="box", w=80, h=30)
    desktop_mcp.add_annotation(180, 140, label="Second box", shape="box", w=80, h=30)
    boxes = [a for a in desktop_mcp.get_annotations() if a["shape"] != "tap"]
    assert len(boxes) == 1 and boxes[0]["label"] == "Second box"
    desktop_mcp.clear_annotations()

    # 2. Verify "where is gpt written" NEVER calls switch_browser_tab / open_url before seeing screen!
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    monkeypatch.setattr(desktop_mcp, "_enabled", lambda: True)
    monkeypatch.setattr(desktop_mcp, "list_browser_tabs", lambda: [])
    monkeypatch.setattr(desktop_mcp, "get_system_snapshot", lambda fast=True: {"os": "macOS", "front_app": "Google Chrome", "front_window": "ChatGPT"})
    monkeypatch.setattr(desktop_mcp, "extract_screen_elements", lambda jpg: [{"id": 3, "role": "text", "text": "ChatGPT", "x": 85, "y": 145, "w": 68, "h": 24}])
    monkeypatch.setattr(desktop_mcp, "annotate_som_jpeg", lambda jpg, els, quality=74: jpg)
    monkeypatch.setattr(desktop_mcp, "get_focused_element", lambda: {"ok": False})
    tab_switches = []
    monkeypatch.setattr(desktop_mcp, "switch_browser_tab", lambda *a, **kw: tab_switches.append((a, kw)) or {"ok": True})
    monkeypatch.setattr(desktop_mcp, "open_url_in_browser", lambda *a, **kw: tab_switches.append(("open_url", a)) or "Opened")
    def fake_capture(**kw):
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (240, 240, 240)).save(buf, format="JPEG")
        return buf.getvalue()
    monkeypatch.setattr(desktop_mcp, "capture_screen_jpeg", fake_capture)

    class FakeVision:
        def explain(self, img_jpg, question="", mime="image/jpeg", citation=""):
            return json.dumps({"thought": "ChatGPT is badge 3", "action": "annotate", "id": 3, "shape": "box", "label": "ChatGPT — top-left sidebar", "summary": "ChatGPT is in the top-left sidebar."})

    class FakeVoice:
        store = TaskStore(tmp_path / "t2.db")
        ledger = Ledger(tmp_path / "l2.jsonl", cap=750)
        speech = None

    class FakeGate:
        def models(self):
            return []

    handler = web.make_handler(FakeVoice(), FakeGate(), mode=ModeState(forced=True), vision=FakeVision())
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    monkeypatch.setattr(web, "LOCAL_HOSTS", web.LOCAL_HOSTS | {f"127.0.0.1:{port}"})
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        r = httpx.post(
            f"http://127.0.0.1:{port}/api/desktop/skydive",
            headers={"Host": f"127.0.0.1:{port}", "X-Voice-Agent": "1", "X-Mute-TTS": "1"},
            json={"goal": "where is gpt written", "max_steps": 4},
            timeout=15.0,
        )
        assert r.status_code == 200
        events = [json.loads(line) for line in r.text.splitlines() if line.strip()]
    finally:
        srv.shutdown()

    assert tab_switches == [], f"Should NEVER switch or open a tab for 'where is gpt written'! Got: {tab_switches}"
    assert events[-1]["type"] == "done" and events[-1]["annotation"]["x"] == 85.0
    desktop_mcp.clear_annotations()


def test_native_language_mirroring_budget_850_and_public_sandbox(tmp_path, monkeypatch):
    import json
    import threading
    from http.server import ThreadingHTTPServer
    from sarvam_voice import server as web
    from sarvam_voice.agent import with_clock
    from sarvam_voice.ledger import DEFAULT_CAP, ROOT
    from sarvam_voice.local_speech import ModeState
    from sarvam_voice.web_tui import _build_runtime_workflow

    # 1. Default budget cap is Rs 400
    assert DEFAULT_CAP == 450.0

    # 2. Strict per-turn native language mirroring in prompt
    p_en = with_clock("Base.", memory_block="", reply_language="en-IN")
    p_hi = with_clock("Base.", memory_block="", reply_language="hi-IN")
    assert "English (Latin script)" in p_en and "en-IN" in p_en
    assert "Hindi (Devanagari script)" in p_hi and "hi-IN" in p_hi

    # 3. Public sandbox strips desktop MCP tool from OVAT workflow
    monkeypatch.setenv("PUBLIC_SANDBOX", "1")
    monkeypatch.setenv("SASAYAKU_DATA_DIR", str(tmp_path / "pubdata"))
    wf_out = _build_runtime_workflow(ROOT / "workflow-pro.yml", "http://127.0.0.1:8793", tmp_path)
    wf_txt = wf_out.read_text("utf-8")
    assert "sarvam_voice.desktop_mcp" not in wf_txt
    assert "PUBLIC SANDBOX MODE" in wf_txt

    # 4. Public sandbox /api/shell allows safe workspace commands and blocks host escapes / chaining
    class FakeVoice:
        store = TaskStore(tmp_path / "sb.db")
        ledger = Ledger(tmp_path / "sbl.jsonl", cap=850)
        speech = None

    class FakeGate:
        def models(self):
            return []

    handler = web.make_handler(FakeVoice(), FakeGate(), mode=ModeState(forced=True))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    monkeypatch.setattr(web, "LOCAL_HOSTS", web.LOCAL_HOSTS | {f"127.0.0.1:{port}"})
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        hdrs = {"Host": f"127.0.0.1:{port}", "X-Voice-Agent": "1"}
        r_ok = httpx.post(f"http://127.0.0.1:{port}/api/shell", headers=hdrs, json={"command": "echo hello sandbox"}).json()
        assert r_ok["ok"] is True and r_ok["stdout"] == "hello sandbox"
        for bad in ("rm -rf /", "cat /etc/passwd", "ls; whoami", "python3 -c 'print(1)'", "curl https://evil.test"):
            r_bad = httpx.post(f"http://127.0.0.1:{port}/api/shell", headers=hdrs, json={"command": bad}).json()
            assert r_bad["ok"] is False and r_bad["exit_code"] == 126, f"Should have blocked: {bad} -> {r_bad}"
    finally:
        srv.shutdown()


def test_safe_demo_skydive_sandbox_rules(monkeypatch):
    monkeypatch.setenv("DESKTOP_CONTROL", "1")
    monkeypatch.setenv("DESKTOP_SAFE_DEMO", "1")
    assert desktop_mcp._safe_demo() is True

    # Safe URL validator allows public web, blocks file/internal/SSRF
    assert desktop_mcp._safe_demo_url_ok("https://www.google.com/search?q=sarvam")[0] is True
    assert desktop_mcp._safe_demo_url_ok("https://en.wikipedia.org/wiki/Quantum_computing")[0] is True
    for bad_u in ("file:///etc/passwd", "chrome://settings", "http://127.0.0.1:8792", "http://localhost:3000", "http://192.168.1.1"):
        ok, _ = desktop_mcp._safe_demo_url_ok(bad_u)
        assert ok is False, f"Should have blocked URL: {bad_u}"

    # Blocks dangerous apps, shortcuts, system mutations, host files, and taskbar clicks
    assert "Safe Demo" in desktop_mcp.desktop_open_app("powershell")
    assert "Safe Demo" in desktop_mcp.desktop_open_app("cmd")
    assert "Safe Demo" in desktop_mcp.desktop_open_app("settings")
    assert "Safe Demo" in desktop_mcp.desktop_open_app("explorer")
    assert "Safe Demo" in desktop_mcp.desktop_type_and_shortcut(shortcut="alt+f4", confirmed=True)
    assert "Safe Demo" in desktop_mcp.desktop_type_and_shortcut(shortcut="win+r", confirmed=True)
    assert "Safe Demo" in desktop_mcp.run_system_action("dark_mode_on")
    assert "Safe Demo" in desktop_mcp.desktop_files_notes("find_files", query="env")
    assert "Safe Demo" in desktop_mcp.native_mouse("click", 500, 980)
    assert "Safe Demo" in desktop_mcp.window_manage("minimize")


def test_bulbul_v4_multi_voice_and_emotion_prompt_knob(tmp_path, monkeypatch):
    from sarvam_voice.agent import EMO_MARK, with_clock
    from sarvam_voice.ledger import Ledger
    from sarvam_voice.speech import BULBUL_V4_VOICES, VALID_V4_SPEAKERS, SarvamSpeech

    assert len(BULBUL_V4_VOICES) >= 50
    assert "aparna_en_companion" in VALID_V4_SPEAKERS
    assert "harpreet_pa_narration" in VALID_V4_SPEAKERS
    assert "ratan_hi_latenight_warm" in VALID_V4_SPEAKERS

    monkeypatch.setenv("SARVAM_EARLY_TTS", "test-expressive-model,roopa_hi_companion,aparna_en_companion")
    sp = SarvamSpeech("dummy", Ledger(tmp_path / "l.jsonl"), cache_dir=None)
    sp.speaker_override = "harpreet_pa_narration"
    sp.emotion_level = "expressive"
    _, lang, model, speaker = sp._voice("Hello world", "en-IN")
    assert lang == "en-IN"
    assert model == "test-expressive-model"
    assert speaker == "harpreet_pa_narration"

    sp.emotion_level = "off"
    _, _, model_off, speaker_off = sp._voice("Hello world", "en-IN")
    assert model_off == "bulbul:v4-flash"
    assert speaker_off == "harpreet_pa_narration"

    p1 = with_clock("Base.", "Role prompt.", memory_block="", emotion_level="expressive")
    p2 = with_clock(p1, "Role prompt.", memory_block="", emotion_level="off")
    assert p1.count(EMO_MARK) == 1 and "EXPRESSIVE" in p1
    assert p2.count(EMO_MARK) == 1 and "NEUTRAL" in p2 and "EXPRESSIVE" not in p2

    # Explicit language override MUST override language-mirroring instructions
    p_hi_exp = with_clock("Base.", "Mirror user language.", memory_block="", reply_language="hi-IN", explicit_language=True)
    assert "CRITICAL OVERRIDE" in p_hi_exp and "Hindi (Devanagari script)" in p_hi_exp

    # Consistent single speaker across Hindi and English in default persona (no jarring voice switch!)
    sp.speaker_override = "auto"
    sp.voice_preset = "default"
    sp.emotion_level = "expressive"
    _, _, _, spk_en = sp._voice("Hello", "en-IN")
    _, _, _, spk_hi = sp._voice("नमस्ते", "hi-IN")
    assert spk_en == spk_hi









