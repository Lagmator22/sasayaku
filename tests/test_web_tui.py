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
        assert "Sasayaku" in r_root.text
        assert "Skydive" in r_root.text
        assert r_root.headers["x-frame-options"] == "SAMEORIGIN"

        r_tui = client.get("/tui")
        assert r_tui.status_code == 200
        assert "xterm.js" in r_tui.text
        assert "Private Local" in r_tui.text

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


def test_books_reupload_and_fts_migration(tmp_path):
    import sqlite3
    from sarvam_voice.books import BookLibrary

    db_path = tmp_path / "books.db"
    # Simulate the old broken external-content FTS5 schema that threw 'no such column: T.title'
    con = sqlite3.connect(db_path)
    con.executescript("""
        CREATE TABLE books (id INTEGER PRIMARY KEY, title TEXT UNIQUE, path TEXT, pages_total INT, added_at TEXT);
        CREATE TABLE pages (id INTEGER PRIMARY KEY, book_id INT, page_num INT, text TEXT);
        CREATE VIRTUAL TABLE pages_fts USING fts5(title, text, content='pages', content_rowid='id', tokenize='unicode61');
        INSERT INTO books VALUES (1, 'anatomy', '/tmp/a.txt', 1, '2026-12-27 10:00');
        INSERT INTO pages VALUES (1, 1, 1, 'Brachial plexus roots C5 to T1');
    """)
    con.commit()
    con.close()

    lib = BookLibrary(db_path, tmp_path / "files")
    # Re-uploading the exact same title twice must succeed without 'no such column: T.title'
    info1 = lib.ingest_bytes(b"Brachial plexus roots C5-T1 and trunks", "anatomy.txt")
    info2 = lib.ingest_bytes(b"Brachial plexus roots C5-T1 updated edition", "anatomy.txt")
    assert info1["title"] == "anatomy"
    assert info2["title"] == "anatomy"
    hits = lib.search("brachial plexus")
    assert hits and hits[0]["page"] == 1
    assert lib.latest_upload()["kind"] == "book"
    assert lib.delete_book(info2["id"]) is True
    assert lib.list_books() == []
    assert lib.search("brachial plexus") == []

    # Multi-image save & delete
    u1 = lib.save_image_upload(b"\x89PNG\r\n\x1a\n", "img1.png", "image/png")
    u2 = lib.save_image_upload(b"\x89PNG\r\n\x1a\n", "img2.png", "image/png")
    assert len(lib.recent_uploads(kind="image")) == 2
    assert lib.delete_upload(u1["id"]) is True
    assert len(lib.recent_uploads(kind="image")) == 1
    assert lib.delete_upload(u2["id"]) is True
    assert lib.recent_uploads(kind="image") == []


def test_android_pdf_upload_no_accept_unicode_and_magic_bytes(tmp_path):
    """Android Chrome/Samsung file pickers block PDFs when accept mixes image/* with .pdf,
    and Android content:// URIs may omit .pdf or have Unicode names."""
    from sarvam_voice.books import BookLibrary

    term_html = (ROOT / "sarvam_voice" / "static" / "terminal.html").read_text(encoding="utf-8")
    classic_html = (ROOT / "sarvam_voice" / "static" / "index.html").read_text(encoding="utf-8")
    assert 'accept="image/*' not in term_html
    assert 'accept="image/*' not in classic_html
    assert "encodeURIComponent(file.name" in term_html
    assert "encodeURIComponent(file.name" in classic_html

    # Minimal valid 1-page PDF with no .pdf extension in filename
    minimal_pdf = (
        b"%PDF-1.4\n1 0 obj<< /Type /Catalog /Pages 2 0 R >>endobj\n"
        b"2 0 obj<< /Type /Pages /Kids [3 0 R] /Count 1 >>endobj\n"
        b"3 0 obj<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>endobj\n"
        b"4 0 obj<< /Length 44 >>stream\nBT /F1 12 Tf 10 100 Td (Brachial Plexus) Tj ET\nendstream\nendobj\n"
        b"5 0 obj<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>endobj\n"
        b"xref\n0 6\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n"
        b"0000000115 00000 n \n0000000241 00000 n \n0000000335 00000 n \n"
        b"trailer<< /Size 6 /Root 1 0 R >>\nstartxref\n405\n%%EOF\n"
    )
    lib = BookLibrary(tmp_path / "books.db", tmp_path / "files")
    info = lib.ingest_bytes(minimal_pdf, "BD Chaurasia’s – Anatomy")
    assert info["pages_total"] == 1
    assert lib.search("Brachial Plexus")


def test_expression_script_preserves_emotions_on_sentence_chunks():
    from sarvam_voice.expression import Script

    s = Script()
    full = "<happy>Done! To-do add ho gaya hai.</happy> [LAUGH] <whisper>Kal subah revise kar lena!</whisper>"
    s.remember(full)
    assert s.acted("Done! To-do add ho gaya hai.") == "<happy>Done! To-do add ho gaya hai.</happy> [LAUGH]"
    assert "<whisper>Kal subah revise kar lena!</whisper>" in s.acted("Kal subah revise kar lena!")

    # Enclosing emotion tag across two sentences stays balanced per chunk
    s2 = Script()
    s2.remember("<sad>First line here. Second line here.</sad>")
    assert s2.acted("First line here.") == "<sad>First line here.</sad>"
    assert s2.acted("Second line here.") == "<sad>Second line here.</sad>"




