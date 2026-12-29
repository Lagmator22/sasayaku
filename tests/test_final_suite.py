"""End-to-end tests for final submission features:
- Zero-dependency .md / .docx / .pdf export engine (Unicode/Indic safe)
- Hybrid BM25 FTS5 + Char-NGram RRF book search + adjacent-page expansion
- Manual + Voice-confirmed editing & deletion of To-Dos, Reminders, and Drafts
- Thinking Modes (`fast` / `balanced` / `deep`) in agent prompt & gateway
- Server endpoints: /api/export, /api/reminders, /api/reminders/<id>/edit,
  /api/drafts, /api/drafts/<id>/edit, /api/tasks/pending, /api/tasks/ai, /api/vault/chat
"""
from __future__ import annotations

import io
import json
import threading
import zipfile
from datetime import datetime, timedelta
from http.server import ThreadingHTTPServer

import httpx

from sarvam_voice.agent import with_clock
from sarvam_voice.books import BookLibrary
from sarvam_voice.export_doc import export_document
from sarvam_voice.gateway import PASSED_ON
from sarvam_voice.ledger import Ledger
from sarvam_voice.local_speech import ModeState
from sarvam_voice.server import LOCAL_HOSTS, make_handler
from sarvam_voice.tasks import IST, WHEN, TaskStore


def test_export_md_docx_pdf_unicode():
    sections = [
        {"role": "You", "time": "10:15", "text": "नमस्ते, 2026 की रिपोर्ट का सारांश बताइए।"},
        {"role": "Sasayaku", "time": "10:15", "text": "Here is the summary with Devanagari: वाराणसी रिपोर्ट तैयार है।"},
    ]
    md_bytes, md_mime, md_ext = export_document("md", "Session Report", subtitle="Executive", sections=sections)
    assert md_ext == "md"
    assert "text/markdown" in md_mime
    assert "वाराणसी" in md_bytes.decode("utf-8")

    docx_bytes, docx_mime, docx_ext = export_document("docx", "Session Report", subtitle="Executive", sections=sections)
    assert docx_ext == "docx"
    assert "wordprocessingml" in docx_mime
    with zipfile.ZipFile(io.BytesIO(docx_bytes)) as zf:
        assert "word/document.xml" in zf.namelist()
        xml = zf.read("word/document.xml").decode("utf-8")
        assert "Session Report" in xml
        assert "वाराणसी" in xml

    pdf_bytes, pdf_mime, pdf_ext = export_document("pdf", "Session Report", subtitle="Executive", sections=sections)
    assert pdf_ext == "pdf"
    assert pdf_mime == "application/pdf"
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 800


def test_hybrid_bm25_rrf_and_adjacent_pages(tmp_path):
    lib = BookLibrary(db_path=tmp_path / "books.db", files_dir=tmp_path / "files")
    pages = [
        "Introduction to Clinical Pharmacology and drug dosing basics.",
        "Amoxicillin inhibits bacterial cell wall synthesis by binding PBPs.",
        "Adverse effects of Amoxicillin include hypersensitivity rash and GI upset.",
        "Unrelated chapter on musculoskeletal anatomy and femur fractures.",
    ]
    lib._store_pages("Pharmacology Guide", str(tmp_path / "pharm.txt"), pages, len(pages))

    hits = lib.search("amoxicillin cell wall", top_k=3, expand_neighbors=False)
    assert hits and hits[0]["page"] == 2

    deep_hits = lib.search("amoxicillin cell wall", top_k=2, expand_neighbors=True)
    assert deep_hits and "[Adjacent Page 3]" in deep_hits[0]["snippet"]

    # DOCX ingestion roundtrip via our zero-dep exporter -> BookLibrary
    docx_bytes, _, _ = export_document("docx", "Cardiology Brief", body="Beta blockers slow AV node conduction.")
    docx_path = tmp_path / "cardio.docx"
    docx_path.write_bytes(docx_bytes)
    info = lib.ingest_file(docx_path)
    assert info["pages_total"] >= 1
    doc_hits = lib.search("beta blockers AV node", top_k=2)
    assert doc_hits and "Beta blockers" in doc_hits[0]["snippet"]


def test_task_manual_edits_and_voice_confirmation_queue(tmp_path):
    store = TaskStore(tmp_path / "tasks.db")
    tid = store.add_todo("Prepare slides", priority="normal")
    assert store.edit_todo(tid, text="Prepare Q4 deck", priority="urgent")
    got_t = store.get_todo(tid)
    assert got_t["text"] == "Prepare Q4 deck" and got_t["priority"] == 30

    due1 = datetime.now(IST) + timedelta(hours=2)
    due2 = datetime.now(IST) + timedelta(hours=4)
    rid = store.add_reminder("Call Priya", due1, priority="high")
    assert store.get_reminder(rid)["priority"] == 20
    assert store.edit_reminder(rid, text="Call Priya about launch", due=due2, priority="urgent")
    got_r = store.get_reminder(rid)
    assert got_r["text"] == "Call Priya about launch"
    assert got_r["due"] == due2.strftime(WHEN)
    assert got_r["priority"] == 30

    did = store.add_draft("Raj (WhatsApp)", "Running 5 mins late.")
    assert store.edit_draft(did, recipient="Raj Sharma (WhatsApp)", text="Running 10 mins late, see you soon!")
    got_d = store.get_draft(did)
    assert got_d["recipient"] == "Raj Sharma (WhatsApp)"
    assert "10 mins" in got_d["text"]

    # Queue voice confirmation & confirm it
    act = store.queue_pending_action(
        "edit_reminder", rid, "Move reminder text",
        before={"text": got_r["text"], "due": got_r["due"]},
        after={"text": "Call Priya & Raj", "due": got_r["due"]},
    )
    assert len(store.pending_actions()) == 1
    res = store.confirm_pending_action(act["id"])
    assert res and res["ok"]
    assert store.get_reminder(rid)["text"] == "Call Priya & Raj"
    assert store.pending_actions() == []

    # Queue delete & cancel it (item must stay intact!)
    act2 = store.queue_pending_action(
        "delete_reminder", rid, "Delete reminder",
        before={"text": "Call Priya & Raj", "due": got_r["due"]},
        after={},
    )
    assert store.cancel_pending_action(act2["id"])
    assert store.get_reminder(rid) is not None


def test_thinking_modes_in_prompt_and_gateway():
    assert "reasoning_effort" in PASSED_ON
    p_fast = with_clock("Base prompt", memory_block="", thinking_mode="fast")
    p_deep = with_clock("Base prompt", memory_block="", thinking_mode="deep")
    assert "FAST." in p_fast
    assert "DEEP THINKING." in p_deep


class _DummyVoice:
    def __init__(self, store, ledger):
        self.store = store
        self.ledger = ledger
        self.speech = None
        self.config = None

    def reset(self):
        pass


def test_server_new_endpoints_end_to_end(tmp_path):
    store = TaskStore(tmp_path / "tasks.db")
    ledger = Ledger(tmp_path / "credits.jsonl", cap=350.0)
    books = BookLibrary(db_path=tmp_path / "books.db", files_dir=tmp_path / "files")
    books._store_pages(
        "Surgery Notes", str(tmp_path / "surg.txt"),
        ["Appendicitis classically presents with periumbilical pain migrating to McBurney's point."],
        1,
    )
    voice = _DummyVoice(store, ledger)
    mode = ModeState(forced=True)
    handler = make_handler(voice, gateway=None, mode=mode, books=books)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    LOCAL_HOSTS.add(f"127.0.0.1:{port}")
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    hdr = {"X-Voice-Agent": "1"}
    try:
        # 1. Create & edit reminder
        when1 = (datetime.now(IST) + timedelta(hours=3)).strftime(WHEN)
        when2 = (datetime.now(IST) + timedelta(hours=5)).strftime(WHEN)
        r = httpx.post(f"{base}/api/reminders", headers=hdr, json={"text": "Review PR", "when": when1})
        assert r.status_code == 200
        rid = r.json()["id"]
        r = httpx.post(f"{base}/api/reminders/{rid}/edit", headers=hdr, json={"text": "Review PR #42", "when": when2})
        assert r.status_code == 200
        assert store.get_reminder(rid)["text"] == "Review PR #42"

        # 2. Create & edit draft
        r = httpx.post(f"{base}/api/drafts", headers=hdr, json={"recipient": "Ananya", "channel": "WhatsApp", "text": "Hello!"})
        assert r.status_code == 200
        did = r.json()["id"]
        r = httpx.post(f"{base}/api/drafts/{did}/edit", headers=hdr, json={"recipient": "Ananya (Email)", "text": "Hello team!"})
        assert r.status_code == 200
        assert store.get_draft(did)["text"] == "Hello team!"

        # 3. Export .docx and .pdf
        r_docx = httpx.post(f"{base}/api/export", headers=hdr, json={"format": "docx", "title": "My Chat", "body": "Testing export."})
        assert r_docx.status_code == 200 and r_docx.content[:2] == b"PK"
        r_pdf = httpx.post(f"{base}/api/export", headers=hdr, json={"format": "pdf", "title": "My Chat", "body": "Testing export."})
        assert r_pdf.status_code == 200 and r_pdf.content.startswith(b"%PDF-")

        # 4. Vault chat offline hybrid FTS5 retrieval
        r_vc = httpx.post(f"{base}/api/vault/chat", headers=hdr, json={"message": "McBurney point appendicitis", "thinking_mode": "deep"})
        assert r_vc.status_code == 200
        vc_data = r_vc.json()
        assert "Surgery Notes" in vc_data["answer"]
        assert vc_data["citations"] and vc_data["citations"][0]["page"] == 1

        # 5. Tasks AI offline graceful fallback
        r_ai = httpx.post(f"{base}/api/tasks/ai", headers=hdr, json={"prompt": "Finish hackathon demo"})
        assert r_ai.status_code == 200 and r_ai.json()["ok"]

        # 6. Vault summary query returns ordered ascending page citations (p.1, p.2, ...)
        r_sum = httpx.post(
            f"{base}/api/vault/chat",
            headers=hdr,
            json={"message": 'Summarize "Surgery Notes" with key takeaways and exact page citations.', "thinking_mode": "deep"},
        )
        assert r_sum.status_code == 200
        sum_data = r_sum.json()
        pages = [c["page"] for c in sum_data["citations"]]
        assert pages == sorted(pages) and pages[0] == 1

        # 7. Real-time Vault NDJSON stream endpoint works cleanly offline too
        r_st = httpx.post(
            f"{base}/api/vault/chat/stream",
            headers=hdr,
            json={"message": "McBurney point appendicitis", "thinking_mode": "fast"},
        )
        assert r_st.status_code == 200
        ev_types = [json.loads(ln)["type"] for ln in r_st.text.splitlines() if ln.strip()]
        assert "delta" in ev_types and "done" in ev_types

        # 8. Personal/memory query ('whats my name') does NOT attach bogus PDF citations!
        r_mem = httpx.post(
            f"{base}/api/vault/chat",
            headers=hdr,
            json={"message": "whats my name", "thinking_mode": "fast"},
        )
        assert r_mem.status_code == 503  # Offline with zero unrelated PDF hits (not dumping Surgery Notes!)
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_ledger_conversations_pricing_and_overview(tmp_path):
    from pathlib import Path
    from sarvam_voice.books import BookLibrary
    from sarvam_voice.ledger import llm_cost

    assert llm_cost("sarvam-105b-conversations", 1000, 1000) > 0
    assert llm_cost("unknown-future-model", 1000, 1000) > 0

    lib = BookLibrary(db_path=tmp_path / "b.db", files_dir=tmp_path / "files")
    pages = "\f".join(f"Chapter {i}: Detailed concepts for section {i} covering milestone {i*10}." for i in range(1, 16))
    src = tmp_path / "Assessment_Module_ELC.txt"
    src.write_text(pages, encoding="utf-8")
    lib.ingest_file(src)

    ov = lib.get_ordered_overview(book="Assessment_Module_ELC", max_pages=10, max_chars=12000)
    assert 5 <= len(ov) <= 10
    pnums = [h["page"] for h in ov]
    assert pnums == sorted(pnums)
    assert pnums[0] == 1 and pnums[-1] == 15


def test_ui_smooth_transitions_caret_and_fullscreen():
    from pathlib import Path
    html = (Path(__file__).resolve().parent.parent / "sarvam_voice/static/app.html").read_text(encoding="utf-8")
    assert "@starting-style" in html
    assert "transition-behavior:allow-discrete" in html
    assert "closeDialogSmooth(" in html
    assert "smooth-caret" in html and "smoothCaret" in html
    assert "formatBreakableName(" in html
    assert "formatInlineMd(" in html
    assert "max-height:calc(100dvh - 146px)" in html
    assert "vaultInstDialog" not in html

