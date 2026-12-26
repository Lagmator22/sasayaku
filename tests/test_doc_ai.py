"""Tests for Sarvam Document AI bill reading + confirmation-gated reminder."""
from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import httpx

from sarvam_voice import server as web
from sarvam_voice.doc_ai import (BillExtractor, format_bill_confirmation,
                                 make_sample_bill_png)
from sarvam_voice.gateway import Gateway
from sarvam_voice.ledger import Ledger
from sarvam_voice.local_speech import ModeState
from sarvam_voice.tasks import TaskStore


def test_bill_extract_says_back_and_waits_for_confirmation(tmp_path, monkeypatch):
    seen = []

    def fake_sarvam(request):
        seen.append((request.method, request.url.path))
        assert request.headers["api-subscription-key"] == "test-key"
        if request.url.path == "/doc-ai/v1/job/extract":
            return httpx.Response(200, json={"job_id": "job-1", "status": "pending"})
        if request.url.path == "/doc-ai/v1/job/job-1/status":
            return httpx.Response(200, json={
                "job_id": "job-1", "status": "completed",
                "usage": {"pages_processed": 1, "pages_total": 1},
            })
        if request.url.path == "/doc-ai/v1/job/job-1/results":
            return httpx.Response(200, json={
                "result": {
                    "biller_name": "Kaveri Vidyut Nigam (Sample)",
                    "bill_type": "electricity",
                    "amount_inr": 1485,
                    "due_date": "2026-12-30",
                    "account_number": "SAMPLE-9901",
                }
            })
        raise AssertionError(f"Unexpected path: {request.url.path}")

    ledger = Ledger(tmp_path / "log.jsonl", cap=300)
    store = TaskStore(tmp_path / "tasks.db")
    mode = ModeState(forced=False)
    extractor = BillExtractor(
        "test-key", ledger,
        client=httpx.Client(transport=httpx.MockTransport(fake_sarvam)),
        poll_interval=0.0,
    )
    voice = SimpleNamespace(ledger=ledger, store=store, speech=None,
                            config=SimpleNamespace(model=SimpleNamespace(name="sarvam-105b")))
    gate = Gateway("test-key", ledger, mode=mode)
    http = ThreadingHTTPServer(("127.0.0.1", 0), web.make_handler(
        voice, gate, mode=mode, bill_extractor=extractor))
    monkeypatch.setattr(web, "LOCAL_HOSTS", {f"127.0.0.1:{http.server_port}"})
    threading.Thread(target=http.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{http.server_port}"
    try:
        png = make_sample_bill_png()
        assert png[:8] == b"\x89PNG\r\n\x1a\n"

        # Step 1: Upload sample bill -> extracts fields & returns confirmation text
        r = httpx.post(
            f"{url}/api/bill",
            content=png,
            headers={"X-Voice-Agent": "1", "X-Bill-Filename": "sample_bill.png",
                     "X-Bill-Language": "en-IN"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["bill"]["amount_inr"] == 1485
        assert body["bill"]["due_date"] == "2026-12-30"
        assert "1485" in body["confirmation"] and "2026-12-30" in body["confirmation"]
        assert body["suggested_reminder"]["when"] == "2026-12-30 09:00"
        assert ledger.spent() == 1.00

        # Crucial: NO reminder is created before the user confirms!
        assert store.reminders() == []

        # Step 2: User confirms -> reminder is saved
        c = httpx.post(
            f"{url}/api/bill/confirm",
            json=body["suggested_reminder"],
            headers={"X-Voice-Agent": "1"},
        )
        assert c.status_code == 200 and c.json()["ok"] is True
        reminders = store.reminders()
        assert len(reminders) == 1
        assert "1485" in reminders[0]["text"]
        assert reminders[0]["due"] == "2026-12-30 09:00"

        # Step 3: Offline mode refuses /api/bill without calling Sarvam
        mode.set_forced(True)
        seen_before = len(seen)
        off = httpx.post(f"{url}/api/bill", content=png,
                         headers={"X-Voice-Agent": "1"})
        assert off.status_code == 503
        assert len(seen) == seen_before
    finally:
        http.shutdown()


def test_format_bill_confirmation_hindi():
    text, rem = format_bill_confirmation(
        {"biller_name": "कावेरी विद्युत", "amount_inr": 1485.0, "due_date": "2026-12-30"},
        language="hi-IN",
    )
    assert "1485" in text and "2026-12-30" in text
    assert rem == {"text": "कावेरी विद्युत का 1485 रुपये का बिल भरना", "when": "2026-12-30 09:00"}
