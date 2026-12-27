"""Tests for the browser-hosted OVAT Terminal (sarvam_voice/web_tui.py)."""
from __future__ import annotations

from pathlib import Path

from starlette.testclient import TestClient

from sarvam_voice.ledger import ROOT, Ledger
from sarvam_voice.web_tui import _build_runtime_workflow, _safe_filename, create_app


def test_build_runtime_workflow_rewrites_url_and_appends_custom(tmp_path):
    wf = _build_runtime_workflow(
        ROOT / "workflow-pro.yml",
        "http://127.0.0.1:18793",
        tmp_path,
        custom_instructions="Answer in Hinglish with page citations",
    )
    text = wf.read_text(encoding="utf-8")
    assert "ovms_url: http://127.0.0.1:18793/v3" in text
    assert "Answer in Hinglish with page citations" in text


def test_safe_filename_strips_traversal():
    assert _safe_filename("../../etc/passwd") == "passwd"
    assert _safe_filename("Harrison's Page 12.png") == "Harrison_s_Page_12.png"


def test_web_tui_serves_terminal_classic_vendor_and_protects_bridge(tmp_path):
    ledger = Ledger(tmp_path / "log.jsonl", cap=300)
    app, sessions = create_app(
        voice_server="http://127.0.0.1:19999",
        bridge_base_url="http://127.0.0.1:18792",
        base_workflow=ROOT / "workflow-pro.yml",
        ledger=ledger,
        daily_cap_inr=25.0,
        local_available=False,
    )
    with TestClient(app) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert "xterm.js" in r_root.text
        assert "Private Local" in r_root.text
        assert r_root.headers["x-frame-options"] == "DENY"

        r_classic = client.get("/classic")
        assert r_classic.status_code == 200
        assert "Sasayaku" in r_classic.text

        r_vendor = client.get("/static/vendor/xterm.js")
        assert r_vendor.status_code == 200
        assert len(r_vendor.content) > 50_000

        r_bad_vendor = client.get("/static/vendor/../../.env")
        assert r_bad_vendor.status_code == 404

        # Audio bridge rejects invalid/missing token
        r_bridge = client.post("/_bridge/nonexistent/speak", content=b"123")
        assert r_bridge.status_code == 403

        # TUI listen requires same-origin header
        r_listen = client.post("/api/tui/listen", content=b"123")
        assert r_listen.status_code == 403
    sessions.close_all()
