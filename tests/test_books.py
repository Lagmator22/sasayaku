"""Tests for page-cited BookLibrary (FTS5 search, PDF page rendering, vision Q&A)."""
from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import httpx

from sarvam_voice.books import BookLibrary, VisionExplainer, search_books
from sarvam_voice.ledger import Ledger


def _make_sample_medical_pdf(path: Path) -> None:
    """Create a real 3-page PDF using Pillow (or minimal valid PDF with text)."""
    # Build a tiny valid 3-page PDF with real selectable text on each page so
    # ovat.pdf.pages() AND ovat.pdf.draw() both work cleanly!
    pages_text = [
        "Robbins Basic Pathology Chapter 1: Cellular injury and reversible swelling.",
        "Page 2 Nephrotic Syndrome: proteinuria over 3.5g/day, hypoalbuminemia, edema, hyperlipidemia.",
        "Page 3 Cardiac Cycle: S1 is closure of mitral and tricuspid valves; S2 is aortic and pulmonic.",
    ]
    objects: list[bytes] = []
    objects.append(b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n")
    kids = " ".join(f"{3 + i * 2} 0 R" for i in range(len(pages_text)))
    objects.append(f"2 0 obj << /Type /Pages /Kids [{kids}] /Count {len(pages_text)} >> endobj\n".encode())
    font_obj_num = 3 + len(pages_text) * 2
    for i, txt in enumerate(pages_text):
        page_num = 3 + i * 2
        cont_num = page_num + 1
        esc = txt.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 14 Tf 50 700 Td ({esc}) Tj ET".encode("ascii")
        objects.append(
            f"{page_num} 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_obj_num} 0 R >> >> "
            f"/Contents {cont_num} 0 R >> endobj\n".encode()
        )
        objects.append(
            f"{cont_num} 0 obj << /Length {len(stream)} >> stream\n".encode()
            + stream + b"\nendstream endobj\n"
        )
    objects.append(
        f"{font_obj_num} 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n".encode()
    )
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode())
    out.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    )
    path.write_bytes(bytes(out))


def test_pdf_book_ingestion_page_citations_and_page_image_render(tmp_path, monkeypatch):
    pdf_path = tmp_path / "Robbins_Sample.pdf"
    _make_sample_medical_pdf(pdf_path)

    lib = BookLibrary(tmp_path / "books.db", tmp_path / "files")
    info = lib.ingest_file(pdf_path)
    assert info["title"] == "Robbins_Sample"
    assert info["pages_total"] == 3
    assert info["text_pages"] == 3

    # Exact page-number citation search
    hits = lib.search("nephrotic syndrome hypoalbuminemia")
    assert hits and hits[0]["page"] == 2
    assert "proteinuria" in hits[0]["snippet"].lower()

    hits_s1 = lib.search("mitral tricuspid valves")
    assert hits_s1 and hits_s1[0]["page"] == 3

    # Exact page rendering to PNG via ovat.pdf.draw
    png = lib.render_page_png("Robbins_Sample", 2, long_side=400)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png) > 500

    # MCP tool wrapper cites exact page
    monkeypatch.setenv("VOICE_BOOKS_DB", str(tmp_path / "books.db"))
    fn = getattr(search_books, "fn", search_books)
    out = fn("cardiac cycle mitral")
    assert "[Robbins_Sample — Page 3]" in out


def test_vision_explainer_sends_image_to_gemma4_and_records_cost(tmp_path):
    seen = []

    def fake_api(request):
        body = json.loads(request.content)
        seen.append(body)
        assert request.headers["authorization"] == "Bearer test-key"
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "On Page 2, this shows nephrotic syndrome features."}}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 40},
        })

    ledger = Ledger(tmp_path / "log.jsonl", cap=300)
    vis = VisionExplainer("test-key", ledger, client=httpx.Client(transport=httpx.MockTransport(fake_api)))
    ans = vis.explain(b"\x89PNG\r\n\x1a\nfake", "Explain this diagram", citation="Robbins, Page 2")
    assert "Page 2" in ans
    assert seen[0]["model"] == "gemma4"
    assert seen[0]["messages"][1]["content"][1]["type"] == "image_url"
    assert ledger.spent() > 0
