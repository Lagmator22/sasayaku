"""Integration tests for Books RAG HTTP upload, Gemma 4 Vision endpoint,
and parallel voice subagent swarm endpoints in sarvam_voice/server.py."""
from __future__ import annotations

import json
import threading
import time
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import httpx

from sarvam_voice import server as web
from sarvam_voice.books import BookLibrary, VisionExplainer
from sarvam_voice.gateway import Gateway
from sarvam_voice.ledger import Ledger
from sarvam_voice.local_speech import ModeState
from sarvam_voice.swarm_voice import VoiceEventBus
from sarvam_voice.tasks import TaskStore
from tests.test_books import _make_sample_medical_pdf


def test_books_vision_and_parallel_swarm_endpoints(tmp_path, monkeypatch):
    def fake_vision(request):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "On Page 2, nephrotic syndrome causes proteinuria > 3.5g/day."}}],
            "usage": {"prompt_tokens": 300, "completion_tokens": 25},
        })

    ledger = Ledger(tmp_path / "log.jsonl", cap=300)
    store = TaskStore(tmp_path / "tasks.db")
    books = BookLibrary(tmp_path / "books.db", tmp_path / "files")
    vision = VisionExplainer("test-key", ledger, client=httpx.Client(transport=httpx.MockTransport(fake_vision)))
    mode = ModeState(forced=False)
    voice = SimpleNamespace(
        ledger=ledger, store=store, speech=None,
        config=SimpleNamespace(model=SimpleNamespace(name="sarvam-105b")),
    )
    bus = VoiceEventBus(speech=None)
    swarm = web._build_swarm(voice, books, bus)
    gate = Gateway("test-key", ledger, mode=mode)

    http = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        web.make_handler(voice, gate, mode=mode, books=books, vision=vision, bus=bus, swarm=swarm),
    )
    monkeypatch.setattr(web, "LOCAL_HOSTS", {f"127.0.0.1:{http.server_port}"})
    threading.Thread(target=http.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{http.server_port}"
    hdr = {"X-Voice-Agent": "1"}
    try:
        # 1. Upload 3-page medical PDF book
        pdf_path = tmp_path / "Robbins_Sample.pdf"
        _make_sample_medical_pdf(pdf_path)
        up = httpx.post(
            f"{url}/api/books",
            content=pdf_path.read_bytes(),
            headers={**hdr, "X-Book-Filename": "Robbins_Sample.pdf"},
        )
        assert up.status_code == 200
        assert up.json()["pages_total"] == 3

        listed = httpx.get(f"{url}/api/books", headers=hdr).json()["books"]
        assert len(listed) == 1 and listed[0]["title"] == "Robbins_Sample"

        # 2. Ask Gemma 4 Vision about rendered page 2
        png = books.render_page_png("Robbins_Sample", 2, long_side=300)
        vr = httpx.post(
            f"{url}/api/vision",
            content=png,
            headers={**hdr, "Content-Type": "image/png",
                     "X-Vision-Question": "Explain this figure",
                     "X-Vision-Citation": "Robbins_Sample, Page 2"},
        )
        assert vr.status_code == 200
        assert "Page 2" in vr.json()["answer"]

        # 3. Dispatch Scholar + Planner subagents in parallel
        sr = httpx.post(
            f"{url}/api/swarm/run",
            json={"tasks": [
                {"agent": "scholar", "task": "nephrotic syndrome"},
                {"agent": "planner", "task": "Revise Robbins Page 2 tonight"},
            ]},
            headers=hdr,
        )
        assert sr.status_code == 200
        job_ids = [j["job_id"] for j in sr.json()["jobs"]]
        assert len(job_ids) == 2

        done = swarm.wait_all(job_ids, timeout=5.0)
        assert all(j["status"] == "done" for j in done)
        scholar_res = next(j["result"] for j in done if j["agent"] == "scholar")
        assert "Page 2" in scholar_res
        assert any("Robbins Page 2" in t["text"] for t in store.todos())

        jobs_view = httpx.get(f"{url}/api/swarm/jobs", headers=hdr).json()
        assert len(jobs_view["jobs"]) == 2
        assert len(jobs_view["recent_events"]) >= 3
    finally:
        swarm.close()
        http.shutdown()
