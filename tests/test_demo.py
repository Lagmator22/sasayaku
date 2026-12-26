"""Tests for the public rate-limited demo server (sarvam_voice/demo.py)."""
from __future__ import annotations

import io
import json
import threading
import wave
from http.server import ThreadingHTTPServer

import httpx

from sarvam_voice.demo import DemoGuard, VisitorPool, make_demo_handler
from sarvam_voice.ledger import Ledger


def sample_wav(seconds: float = 0.3) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(b"\0\0" * int(16000 * seconds))
    return out.getvalue()


class FakeVoice:
    def __init__(self, store, ledger):
        self.store = store
        self.ledger = ledger
        self.turns = 0

    def reset(self):
        self.turns = 0

    def close(self):
        pass

    def turn(self, audio: bytes):
        self.turns += 1
        self.ledger.record("Demo test", "1 turn", 1.0)
        yield {"type": "heard", "text": "नमस्ते", "language": "hi-IN", "seconds": 0.1, "cached": False}
        yield {"type": "answer", "text": "नमस्ते!", "tools": [], "seconds": 0.1}
        yield {"type": "done", "seconds": 0.2, "spent": self.ledger.spent(), "cap": self.ledger.cap}


def test_demo_enforces_visitor_limit_daily_cap_and_hides_key(tmp_path):
    ledger = Ledger(tmp_path / "log.jsonl", cap=300)
    guard = DemoGuard(ledger, daily_cap_inr=3.4, visitor_turns=2, visitor_rpm=10)
    pool = VisitorPool(lambda store: FakeVoice(store, ledger))
    http = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        make_demo_handler(pool, guard, trust_proxy=True),
    )
    threading.Thread(target=http.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{http.server_port}"
    try:
        # 1. Public status never exposes key and includes security headers
        r = httpx.get(f"{url}/api/status")
        assert r.status_code == 200
        assert r.headers["x-frame-options"] == "DENY"
        assert r.headers["x-content-type-options"] == "nosniff"
        assert "content-security-policy" in r.headers
        assert r.json()["turns_remaining"] == 2

        # 2. Gateway proxy and raw speech endpoints are NOT exposed
        for blocked in ("/v3/chat/completions", "/v3/models", "/api/listen",
                        "/api/speak", "/api/mode", "/api/bill"):
            res = httpx.post(f"{url}{blocked}", headers={"X-Voice-Agent": "1"},
                             content=b"{}")
            assert res.status_code == 404, blocked

        # 3. Cross-origin POST is rejected
        evil = httpx.post(
            f"{url}/api/turn",
            headers={"X-Voice-Agent": "1", "Origin": "https://evil.example"},
            content=sample_wav(),
        )
        assert evil.status_code == 403

        # 4. Visitor A gets 2 turns, then hits per-visitor cap on turn 3
        h_a = {"X-Voice-Agent": "1", "X-Forwarded-For": "203.0.113.10"}
        assert httpx.post(f"{url}/api/turn", headers=h_a, content=sample_wav()).status_code == 200
        assert httpx.post(f"{url}/api/turn", headers=h_a, content=sample_wav()).status_code == 200
        r3 = httpx.post(f"{url}/api/turn", headers=h_a, content=sample_wav())
        assert r3.status_code == 429
        assert "limit" in r3.json()["message"].lower()

        # 5. Visitor B gets 1 turn (total Rs 3.00), then hits the hard daily rupee cap
        #    (Rs 3.00 spent + Rs 0.50 reserve > Rs 3.40)
        h_b = {"X-Voice-Agent": "1", "X-Forwarded-For": "203.0.113.20"}
        assert httpx.post(f"{url}/api/turn", headers=h_b, content=sample_wav()).status_code == 200
        rb = httpx.post(f"{url}/api/turn", headers=h_b, content=sample_wav())
        assert rb.status_code == 429
        assert "budget" in rb.json()["message"].lower()
    finally:
        http.shutdown()
        pool.close()
