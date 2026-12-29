"""Page-cited PDF book library & medical diagram vision Q&A.

Indexes PDF/text books page by page into SQLite FTS5 (`books.db`, works 100%
offline) so Sasayaku answers tough textbook questions with exact page numbers.
Can also render any PDF page (figures, anatomy diagrams, ECGs, tables) via
`ovat.pdf.draw` and route it to Gemma 4 Vision on Sarvam Token Factory.

Runs as a local MCP server (`python -m sarvam_voice.books`) that NEVER receives
`SARVAM_API_KEY` — vision calls go through the local voice server `/api/vision`.
"""
from __future__ import annotations

import base64
import io
import os
import re
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import httpx
from fastmcp import FastMCP

from sarvam_voice.ledger import IST, ROOT, Ledger, llm_cost
from sarvam_voice.sandbox import NOT_YOURS, may_read

BOOKS_DB = ROOT / "books.db"
BOOKS_DIR = ROOT / "books_data"
VISION_API = "https://api.sarvam.ai/v2/chat/completions"
VISION_MODEL = "gemma4"
VISION_RESERVE_INR = 0.50

mcp = FastMCP("books")


def _safe_filename(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._")
    return stem or "book.pdf"


def normalize_image_bytes(data: bytes, filename: str = "image.png",
                          max_side: int = 1600) -> tuple[bytes, str, str]:
    """Convert any phone/desktop image (HEIC/BMP/GIF/RGBA/huge JPEG) into a clean
    RGB JPEG or PNG under max_side so Gemma 4 Vision & Document AI always accept it."""
    try:
        from PIL import Image, ImageOps
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)
        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side))
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        buf = io.BytesIO()
        ext = Path(filename).suffix.lower()
        if ext == ".png":
            img.save(buf, format="PNG", optimize=True)
            return buf.getvalue(), "image/png", ".png"
        img.save(buf, format="JPEG", quality=88, optimize=True)
        return buf.getvalue(), "image/jpeg", ".jpg"
    except Exception:
        ext = Path(filename).suffix.lower() or ".png"
        mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(ext, "image/png")
        return data, mime, ext


def _word(token: str) -> str:
    """An FTS5 term that also finds other forms: policies, policy, policy's."""
    stem = token.lower()
    if stem.isascii() and stem.isalpha() and len(stem) > 4:
        for ending in ("ies", "ing", "es", "ed", "s", "y"):
            if stem.endswith(ending) and len(stem) - len(ending) >= 4:
                stem = stem[:-len(ending)]
                break
    return f'"{stem}"*' if len(stem) >= 4 else f'"{token}"'


def shelf(books: list[dict]) -> str:
    """What the agent is told about the Vault, so that it knows to look."""
    if not books:
        return ""
    names = "; ".join(f"{b['title'][:80]} ({b['pages_total']} pages)" for b in books[:12])
    return ("Documents in the user's Vault: " + names + ". When a question may be "
            "about one of them, call `search_books` first, then answer from what it finds.")


class BookLibrary:
    """Page-level SQLite FTS5 store for PDF/text books and recent uploads."""

    def __init__(self, db_path: Path | str | None = None,
                 files_dir: Path | str | None = None):
        self.db_path = str(db_path or os.environ.get("VOICE_BOOKS_DB") or BOOKS_DB)
        self.files_dir = Path(files_dir or os.environ.get("VOICE_BOOKS_DIR") or BOOKS_DIR)
        with closing(self._open()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS books (
                    id INTEGER PRIMARY KEY,
                    title TEXT NOT NULL UNIQUE,
                    path TEXT NOT NULL,
                    pages_total INTEGER NOT NULL,
                    added_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS pages (
                    id INTEGER PRIMARY KEY,
                    book_id INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
                    page_num INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    UNIQUE(book_id, page_num)
                );
                CREATE TABLE IF NOT EXISTS uploads (
                    id INTEGER PRIMARY KEY,
                    kind TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    path TEXT NOT NULL,
                    mime TEXT NOT NULL,
                    book_title TEXT NOT NULL DEFAULT '',
                    added_at TEXT NOT NULL
                );
            """)
            # Migrate old external-content pages_fts (which crashed on DELETE with
            # 'no such column: T.title') to a standalone FTS5 table.
            fts_row = db.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='pages_fts'"
            ).fetchone()
            if fts_row and "content='pages'" in (fts_row["sql"] or ""):
                db.execute("DROP TABLE pages_fts")
                fts_row = None
            if not fts_row:
                db.execute("""
                    CREATE VIRTUAL TABLE pages_fts USING fts5(
                        title, text, tokenize='unicode61'
                    )
                """)
                rows = db.execute(
                    "SELECT p.id, b.title, p.text FROM pages p JOIN books b ON b.id = p.book_id"
                ).fetchall()
                for r in rows:
                    db.execute(
                        "INSERT INTO pages_fts (rowid, title, text) VALUES (?, ?, ?)",
                        (r["id"], r["title"], r["text"]),
                    )

    def _open(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.db_path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            db.execute("PRAGMA journal_mode = WAL")
            db.execute("PRAGMA synchronous = NORMAL")
        except sqlite3.OperationalError:
            pass
        return db

    def list_books(self) -> list[dict]:
        with closing(self._open()) as db:
            rows = db.execute(
                "SELECT id, title, path, pages_total, added_at FROM books ORDER BY id DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_book(self, book_id: int) -> bool:
        """Remove a book, its pages, its FTS5 entries, and its upload record."""
        with closing(self._open()) as db, db:
            row = db.execute("SELECT id, title, path FROM books WHERE id = ?", (book_id,)).fetchone()
            if not row:
                return False
            pids = [r[0] for r in db.execute("SELECT id FROM pages WHERE book_id = ?", (book_id,))]
            for pid in pids:
                db.execute("DELETE FROM pages_fts WHERE rowid = ?", (pid,))
            db.execute("DELETE FROM books WHERE id = ?", (book_id,))
            db.execute("DELETE FROM uploads WHERE book_title = ? OR path = ?", (row["title"], row["path"]))
        try:
            p = Path(row["path"])
            if p.is_file() and str(self.files_dir.resolve()) in str(p.resolve()):
                p.unlink(missing_ok=True)
        except OSError:
            pass
        return True

    def delete_upload(self, upload_id: int) -> bool:
        """Remove an uploaded image/file record (and its book if it is one)."""
        with closing(self._open()) as db, db:
            row = db.execute("SELECT * FROM uploads WHERE id = ?", (upload_id,)).fetchone()
            if not row:
                return False
            if row["kind"] == "book" and row["book_title"]:
                b = db.execute("SELECT id FROM books WHERE title = ?", (row["book_title"],)).fetchone()
                if b:
                    pids = [r[0] for r in db.execute("SELECT id FROM pages WHERE book_id = ?", (b["id"],))]
                    for pid in pids:
                        db.execute("DELETE FROM pages_fts WHERE rowid = ?", (pid,))
                    db.execute("DELETE FROM books WHERE id = ?", (b["id"],))
            db.execute("DELETE FROM uploads WHERE id = ?", (upload_id,))
        try:
            p = Path(row["path"])
            if p.is_file() and str(self.files_dir.resolve()) in str(p.resolve()):
                p.unlink(missing_ok=True)
        except OSError:
            pass
        return True

    def _store_pages(self, title: str, path: str, page_texts: list[str],
                     pages_total: int) -> dict:
        added = datetime.now(IST).strftime("%Y-%m-%d %H:%M")
        with closing(self._open()) as db, db:
            old = db.execute("SELECT id FROM books WHERE title = ?", (title,)).fetchone()
            if old:
                old_ids = [r[0] for r in db.execute(
                    "SELECT id FROM pages WHERE book_id = ?", (old["id"],))]
                for pid in old_ids:
                    db.execute("DELETE FROM pages_fts WHERE rowid = ?", (pid,))
                db.execute("DELETE FROM books WHERE id = ?", (old["id"],))
            cur = db.execute(
                "INSERT INTO books (title, path, pages_total, added_at) VALUES (?, ?, ?, ?)",
                (title, path, pages_total, added),
            )
            book_id = cur.lastrowid
            text_pages = 0
            page_rows = []
            for idx, body in enumerate(page_texts, 1):
                body = (body or "").strip()
                if body:
                    text_pages += 1
                page_rows.append((book_id, idx, body))
            db.executemany(
                "INSERT INTO pages (book_id, page_num, text) VALUES (?, ?, ?)",
                page_rows,
            )
            inserted = db.execute(
                "SELECT id, text FROM pages WHERE book_id = ?", (book_id,)
            ).fetchall()
            db.executemany(
                "INSERT INTO pages_fts (rowid, title, text) VALUES (?, ?, ?)",
                [(r["id"], title, r["text"]) for r in inserted],
            )
        return {
            "id": book_id,
            "title": title,
            "path": path,
            "pages_total": pages_total,
            "text_pages": text_pages,
            "scanned_pages": max(0, pages_total - text_pages),
        }

    def ingest_file(self, path: Path | str, title: str | None = None) -> dict:
        """Index a local PDF, DOCX, HTML, Markdown, CSV, JSON, or plain text file page by page."""
        src = Path(path).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Book file not found: {path}")
        name = (title or src.stem).strip()
        suf = src.suffix.lower()
        if suf == ".pdf":
            from ovat import pdf
            page_texts, total = pdf.pages(src)
            return self._store_pages(name, str(src), page_texts, total)
        if suf == ".docx":
            raw = _extract_docx_text(src)
        else:
            raw = src.read_text(encoding="utf-8", errors="replace")
            if suf in (".html", ".htm"):
                raw = re.sub(r"<(script|style)[^>]*>[\s\S]*?</\1>", " ", raw, flags=re.I)
                raw = re.sub(r"<[^>]+>", " ", raw)
                raw = re.sub(r"[ \t]+", " ", raw)
        # Split text/md/docx books on form-feeds or ~2000-char overlapping page chunks
        if "\f" in raw:
            parts = raw.split("\f")
        else:
            step = 1800
            parts = [raw[i:i + 2000] for i in range(0, max(1, len(raw)), step)]
        return self._store_pages(name, str(src), parts, len(parts))

    def record_upload(self, kind: str, filename: str, path: Path | str,
                      mime: str = "application/octet-stream",
                      book_title: str = "") -> dict:
        added = datetime.now(IST).strftime("%Y-%m-%d %H:%M")
        with closing(self._open()) as db, db:
            cur = db.execute(
                "INSERT INTO uploads (kind, filename, path, mime, book_title, added_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (kind, filename, str(Path(path).resolve()), mime, book_title, added),
            )
            uid = cur.lastrowid
        return {
            "id": uid, "kind": kind, "filename": filename,
            "path": str(Path(path).resolve()), "mime": mime,
            "book_title": book_title, "added_at": added,
        }

    def latest_upload(self, kind: str = "") -> dict | None:
        items = self.recent_uploads(kind=kind, limit=1)
        return items[0] if items else None

    def recent_uploads(self, kind: str = "", limit: int = 10) -> list[dict]:
        with closing(self._open()) as db:
            if kind:
                rows = db.execute(
                    "SELECT * FROM uploads WHERE kind = ? ORDER BY id DESC LIMIT ?",
                    (kind, max(1, min(int(limit), 50))),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM uploads ORDER BY id DESC LIMIT ?",
                    (max(1, min(int(limit), 50)),),
                ).fetchall()
            return [dict(r) for r in rows]

    def save_image_upload(self, data: bytes, filename: str, mime: str = "") -> dict:
        """Normalize and save an uploaded image/photo/bill and record it for OVAT."""
        norm_bytes, norm_mime, norm_ext = normalize_image_bytes(data, filename)
        up_dir = self.files_dir / "uploads"
        up_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(_safe_filename(filename)).stem
        stamp = datetime.now(IST).strftime("%Y%m%d_%H%M%S")
        dest = up_dir / f"{stamp}_{stem}{norm_ext}"
        dest.write_bytes(norm_bytes)
        return self.record_upload("image", filename, dest, norm_mime)

    def ingest_bytes(self, data: bytes, filename: str, title: str | None = None) -> dict:
        """Save an uploaded PDF/text file and index every page."""
        self.files_dir.mkdir(parents=True, exist_ok=True)
        safe = _safe_filename(filename)
        if (data[:5] == b"%PDF-" or data[:16].lstrip().startswith(b"%PDF-")) and Path(safe).suffix.lower() != ".pdf":
            safe = f"{safe}.pdf"
        dest = self.files_dir / safe
        dest.write_bytes(data)
        info = self.ingest_file(dest, title=title or Path(safe).stem)
        mime = "application/pdf" if dest.suffix.lower() == ".pdf" else "text/plain"
        self.record_upload("book", filename, dest, mime, book_title=info["title"])
        return info

    def _find_book(self, book: str) -> dict | None:
        key = book.strip().lower()
        books = self.list_books()
        for b in books:
            if b["title"].lower() == key:
                return b
        for b in books:
            if key in b["title"].lower():
                return b
        return None

    def get_page(self, book: str, page_num: int) -> dict | None:
        meta = self._find_book(book)
        if not meta:
            return None
        with closing(self._open()) as db:
            row = db.execute(
                "SELECT page_num, text FROM pages WHERE book_id = ? AND page_num = ?",
                (meta["id"], int(page_num)),
            ).fetchone()
        if not row:
            return None
        return {
            "book": meta["title"],
            "path": meta["path"],
            "page": row["page_num"],
            "pages_total": meta["pages_total"],
            "text": row["text"],
        }

    def render_page_png(self, book: str, page_num: int, long_side: int = 1400) -> bytes:
        meta = self._find_book(book)
        if not meta:
            raise FileNotFoundError(f"Book not found: {book}")
        src = Path(meta["path"])
        if src.suffix.lower() != ".pdf" or not src.is_file():
            raise ValueError(f"{meta['title']} is not a PDF file on disk.")
        if not (1 <= int(page_num) <= int(meta["pages_total"])):
            raise ValueError(
                f"Page {page_num} is out of range for {meta['title']} "
                f"(1..{meta['pages_total']})."
            )
        from ovat import pdf
        return pdf.draw(src, [int(page_num)], long_side=long_side)[0]

    def find_toc(self, book: str) -> list[dict]:
        """Fast chapter / Table of Contents lookup for large (1,000+ page) books."""
        meta = self._find_book(book)
        if not meta:
            return []
        with closing(self._open()) as db:
            # 1. Check first 20 pages for a Contents / Table of Contents section
            front = db.execute(
                "SELECT page_num, text FROM pages WHERE book_id = ? AND page_num <= 20 ORDER BY page_num",
                (meta["id"],),
            ).fetchall()
            toc_pages = [
                {"book": meta["title"], "page": r["page_num"], "text": r["text"][:2000]}
                for r in front
                if re.search(r"\b(contents|table of contents|chapter\s+1)\b", r["text"], re.I)
            ]
            if toc_pages:
                return toc_pages[:4]
            # 2. Fallback: find pages whose opening lines match Chapter / Unit headings
            rows = db.execute(
                "SELECT page_num, substr(text, 1, 220) AS head FROM pages "
                "WHERE book_id = ? AND (text LIKE '%Chapter %' OR text LIKE '%CHAPTER %' OR text LIKE '%Unit %') "
                "ORDER BY page_num LIMIT 30",
                (meta["id"],),
            ).fetchall()
            return [
                {"book": meta["title"], "page": r["page_num"], "text": r["head"]}
                for r in rows
            ]

    def search(self, query: str, book: str = "", top_k: int = 5,
               expand_neighbors: bool = False) -> list[dict]:
        """Enterprise Hybrid BM25 FTS5 + Hashed Char-NGram Semantic RRF search
        with stop-word filtering, broad overview coverage, and optional adjacent-page context."""
        raw_tokens = re.findall(r"[\w\u0900-\u0D7F]{2,}", query)
        tokens = [t for t in raw_tokens if t.lower() not in _RAG_STOPWORDS]
        book_filter = self._find_book(book) if book.strip() else None
        k_limit = max(1, min(int(top_k), 14))
        bm25_hits: list[dict] = []

        with closing(self._open()) as db:
            if tokens:
                # 1. Phrase + AND boost, then OR broad recall via FTS5 BM25
                cand_k = min(30, k_limit * 4)
                fts_queries = []
                if len(tokens) >= 2:
                    fts_queries.append(" AND ".join(map(_word, tokens[:8])))
                fts_queries.append(" OR ".join(map(_word, tokens[:14])))
                seen_keys: set[tuple[str, int]] = set()
                for fts_expr in fts_queries:
                    sql = (
                        "SELECT b.id AS book_id, b.title AS book, p.page_num AS page, p.text AS text, "
                        "bm25(pages_fts) AS rank "
                        "FROM pages_fts "
                        "JOIN pages p ON p.id = pages_fts.rowid "
                        "JOIN books b ON b.id = p.book_id "
                        "WHERE pages_fts MATCH ?"
                    )
                    params: list = [fts_expr]
                    if book_filter:
                        sql += " AND b.id = ?"
                        params.append(book_filter["id"])
                    sql += " ORDER BY rank LIMIT ?"
                    params.append(cand_k)
                    try:
                        rows = db.execute(sql, params).fetchall()
                    except sqlite3.OperationalError:
                        rows = []
                    for r in rows:
                        key = (r["book"], r["page"])
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                        bm25_hits.append({
                            "book_id": r["book_id"],
                            "book": r["book"],
                            "page": r["page"],
                            "text": r["text"],
                        })
                    if len(bm25_hits) >= cand_k:
                        break

            # 2. Hashed character-ngram vector rerank + Reciprocal Rank Fusion (RRF, k=60)
            if len(bm25_hits) > 1 and query.strip():
                q_vec = _char_ngram_vec(" ".join(tokens) or query)
                sem_scored = [
                    (idx, _cosine_sim(q_vec, _char_ngram_vec(h["text"][:3000])))
                    for idx, h in enumerate(bm25_hits)
                ]
                sem_order = [idx for idx, _ in sorted(sem_scored, key=lambda x: x[1], reverse=True)]
                sem_rank = {idx: r + 1 for r, idx in enumerate(sem_order)}
                rrf_ranked = sorted(
                    range(len(bm25_hits)),
                    key=lambda idx: (1.0 / (60 + idx + 1)) + (1.0 / (60 + sem_rank[idx])),
                    reverse=True,
                )
                bm25_hits = [bm25_hits[i] for i in rrf_ranked[:k_limit]]
            else:
                bm25_hits = bm25_hits[:k_limit]

            # 3. Fallback substring search if FTS returned nothing and user gave real keywords
            if not bm25_hits and tokens:
                like = f"%{tokens[0]}%"
                sql = (
                    "SELECT b.id AS book_id, b.title AS book, p.page_num AS page, p.text AS text "
                    "FROM pages p JOIN books b ON b.id = p.book_id "
                    "WHERE p.text LIKE ?"
                )
                params = [like]
                if book_filter:
                    sql += " AND b.id = ?"
                    params.append(book_filter["id"])
                sql += " LIMIT ?"
                params.append(k_limit)
                for r in db.execute(sql, params).fetchall():
                    bm25_hits.append({
                        "book_id": r["book_id"],
                        "book": r["book"],
                        "page": r["page"],
                        "text": r["text"],
                    })

            results: list[dict] = []
            width = 1050 if expand_neighbors else 720
            for h in bm25_hits:
                snippet = _best_passage(h["text"], tokens or [query.strip()], width=width)
                if expand_neighbors:
                    adj = db.execute(
                        "SELECT page_num, text FROM pages WHERE book_id = ? AND page_num IN (?, ?) ORDER BY page_num",
                        (h["book_id"], h["page"] - 1, h["page"] + 1),
                    ).fetchall()
                    for ar in adj:
                        if ar["text"]:
                            snippet += f"\n[Adjacent Page {ar['page_num']}] {ar['text'][:380].strip()}"
                results.append({
                    "book": h["book"],
                    "page": h["page"],
                    "snippet": snippet,
                })
        return results

    def get_ordered_overview(self, book: str = "", max_pages: int = 12,
                             max_chars: int = 13500) -> list[dict]:
        """Return cleanly deduplicated pages in natural ascending page order for
        whole-document summaries, overviews, and key-takeaway queries.
        - Short docs (<= max_pages): returns every text page 1..N in order.
        - Large books (> max_pages): returns Front/TOC + evenly sampled section pages."""
        all_books = self.list_books()
        if not all_books:
            return []
        if book.strip():
            found = self._find_book(book)
            targets = [found] if found else all_books[:3]
        else:
            targets = all_books[:3]

        pages_out: list[dict] = []
        per_book_pages = max(3, max_pages // max(1, len(targets)))
        per_page_budget = max(650, min(1500, max_chars // max(1, max_pages)))

        with closing(self._open()) as db:
            for meta in targets:
                rows = db.execute(
                    "SELECT page_num, text FROM pages WHERE book_id = ? AND length(trim(text)) > 0 ORDER BY page_num",
                    (meta["id"],),
                ).fetchall()
                if not rows:
                    continue
                if len(rows) <= per_book_pages:
                    chosen = rows
                else:
                    # Always include opening pages (1..3) + evenly spaced representative pages + closing page
                    idxs: list[int] = [0]
                    if len(rows) > 1:
                        idxs.append(1)
                    if len(rows) > 2:
                        idxs.append(2)
                    rem = max(1, per_book_pages - len(idxs) - 1)
                    span_start = 3
                    span_end = len(rows) - 1
                    for j in range(rem):
                        pos = span_start + int((span_end - span_start) * (j + 1) / (rem + 1))
                        if pos not in idxs:
                            idxs.append(pos)
                    if (len(rows) - 1) not in idxs:
                        idxs.append(len(rows) - 1)
                    chosen = [rows[i] for i in sorted(set(idxs))[:per_book_pages]]
                for r in chosen:
                    pages_out.append({
                        "book": meta["title"],
                        "page": r["page_num"],
                        "snippet": r["text"].strip()[:per_page_budget],
                    })

        # Enforce total character ceiling gracefully while preserving page order
        total = 0
        trimmed: list[dict] = []
        for item in pages_out:
            rem_chars = max_chars - total
            if rem_chars <= 200:
                break
            snip = item["snippet"][:rem_chars]
            trimmed.append({**item, "snippet": snip})
            total += len(snip)
        return trimmed


_RAG_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "about", "what",
    "where", "when", "which", "who", "how", "why", "are", "was", "were", "can",
    "could", "would", "should", "have", "has", "had", "does", "did", "not", "all",
    "any", "your", "our", "their", "please", "tell", "give", "show", "find",
    "search", "look", "check", "read", "list", "explain", "describe", "summarize",
    "summary", "overview", "doc", "docs", "document", "documents", "file", "files",
    "pdf", "pdfs", "book", "books", "vault", "uploaded", "upload", "uploads",
    "image", "images", "photo", "photos", "picture", "pictures", "page", "pages",
    "there", "here", "inside", "content", "contents", "key", "takeaways", "exact",
    "citation", "citations", "points", "main", "brief", "briefly", "detail", "details",
}


def _best_passage(text: str, tokens: list[str], width: int = 720) -> str:
    """Parent-Child passage selector: scores overlapping child windows inside a
    matched page by keyword + char-ngram density and returns the highest-signal window."""
    clean = (text or "").strip()
    if len(clean) <= width:
        return clean
    low_tokens = [t.lower() for t in tokens if len(t) >= 2]
    if not low_tokens:
        return clean[:width].strip() + "..."
    step = max(180, width // 3)
    best_score = -1.0
    best_start = 0
    for start in range(0, max(1, len(clean) - width // 2), step):
        win = clean[start:start + width].lower()
        distinct = sum(1 for tok in low_tokens if tok in win)
        freq = sum(win.count(tok) for tok in low_tokens)
        score = distinct * 3.0 + min(freq, 12) * 0.6
        if score > best_score:
            best_score = score
            best_start = start
    if best_score <= 0:
        return _excerpt(clean, tokens, width=width)
    end = min(len(clean), best_start + width)
    piece = clean[best_start:end].strip()
    return ("..." if best_start > 0 else "") + piece + ("..." if end < len(clean) else "")


def _extract_docx_text(src: Path) -> str:
    """Extract clean readable text from a .docx archive using stdlib zipfile + ElementTree."""
    import xml.etree.ElementTree as ET
    import zipfile
    parts: list[str] = []
    try:
        with zipfile.ZipFile(src, "r") as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        for p in root.iter():
            if p.tag.endswith("}p"):
                texts = [t.text for t in p.iter() if t.tag.endswith("}t") and t.text]
                line = "".join(texts).strip()
                if line:
                    parts.append(line)
    except Exception:
        return ""
    return "\n".join(parts)


def _char_ngram_vec(text: str, dims: int = 256) -> dict[int, float]:
    """Fast zero-dependency hashed character 3/4-gram bag for semantic RRF reranking."""
    s = re.sub(r"\s+", " ", (text or "").lower()).strip()
    if not s:
        return {}
    counts: dict[int, float] = {}
    n_len = len(s)
    for n in (3, 4):
        for i in range(max(0, n_len - n + 1)):
            g = s[i:i + n]
            if " " in g and g.strip() != g:
                continue
            h = hash(g) % dims
            counts[h] = counts.get(h, 0.0) + 1.0
    norm = sum(v * v for v in counts.values()) ** 0.5
    if norm > 0:
        for k in list(counts):
            counts[k] /= norm
    return counts


def _cosine_sim(a: dict[int, float], b: dict[int, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


def _excerpt(text: str, tokens: list[str], width: int = 420) -> str:
    low = text.lower()
    pos = -1
    for t in tokens:
        idx = low.find(t.lower())
        if idx >= 0 and (pos < 0 or idx < pos):
            pos = idx
    if pos < 0:
        return text[:width].strip()
    start = max(0, pos - width // 3)
    end = min(len(text), start + width)
    piece = text[start:end].strip()
    return ("..." if start > 0 else "") + piece + ("..." if end < len(text) else "")


class VisionExplainer:
    """Explains textbook pages, diagrams, charts, or photos via Gemma 4 on
    Sarvam Token Factory. Keeps `SARVAM_API_KEY` inside the voice server."""

    def __init__(self, api_key: str, ledger: Ledger,
                 client: httpx.Client | None = None):
        self._key = api_key
        self.ledger = ledger
        self.client = client or httpx.Client(timeout=90)

    def explain(self, image_bytes: bytes, question: str,
                mime: str = "image/png", citation: str = "") -> str:
        return self.explain_many([(image_bytes, mime, citation)], question=question)

    def explain_many(self, images: list[tuple[bytes, str, str]],
                     question: str) -> str:
        """Inspect and compare 1 or more images together in a single Gemma 4 Vision call."""
        valid = [im for im in images if im and im[0]]
        if not valid:
            raise ValueError("No image provided.")
        self.ledger.check(VISION_RESERVE_INR)
        labels = [c for _, _, c in valid if c]
        prompt = question.strip() or "Explain these images or textbook pages clearly."
        if labels:
            cite_str = ", ".join(labels)
            prompt = f"[{cite_str}] {prompt}\nAlways mention the relevant file/page name ({cite_str})."
        content: list[dict] = [{"type": "text", "text": prompt}]
        for raw_bytes, mime, _ in valid[:6]:
            norm_bytes, norm_mime, _ = normalize_image_bytes(
                raw_bytes, "upload.png" if "png" in (mime or "") else "upload.jpg",
            )
            b64 = base64.b64encode(norm_bytes).decode("ascii")
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:{norm_mime};base64,{b64}"},
            })
        system = (
            "You are a clear medical & study voice tutor for Indian students. "
            "Explain or compare the image(s), diagram(s), bill(s), table(s), or "
            "textbook page(s) accurately in plain, easy-to-speak sentences without "
            "markdown bullets. Mention the exact book/file name and page number when given. "
            "Reply in the language of the question."
        )
        body = {
            "model": VISION_MODEL,
            "max_tokens": 1200,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
        }
        resp = self.client.post(
            VISION_API,
            headers={"Authorization": f"Bearer {self._key}"},
            json=body,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"Vision API returned {resp.status_code}: {resp.text[:200]}"
            )
        data = resp.json()
        usage = data.get("usage") or {}
        if usage:
            sent = int(usage.get("prompt_tokens") or 0)
            got = int(usage.get("completion_tokens") or 0)
            self.ledger.record(
                f"Vision ({VISION_MODEL})", f"{sent} in / {got} out ({len(valid)} img)",
                llm_cost(VISION_MODEL, sent, got),
            )
        choice = (data.get("choices") or [{}])[0]
        return ((choice.get("message") or {}).get("content") or "").strip()


# --- MCP tools (never receive SARVAM_API_KEY) --------------------------------

@mcp.tool
def list_books() -> str:
    """List all PDF and text books loaded into the local library, with page counts."""
    books = BookLibrary().list_books()
    if not books:
        return "No books are loaded yet. Ask the user to drop a PDF or pass a path to add_book."
    return "\n".join(
        f"- {b['title']} ({b['pages_total']} pages)" for b in books
    )


@mcp.tool
def add_book(file_path: str, title: str = "") -> str:
    """Index a local PDF or text textbook page by page for fast offline search and citations."""
    if not may_read(file_path):
        return NOT_YOURS
    try:
        info = BookLibrary().ingest_file(file_path, title=title or None)
    except Exception as exc:
        return f"Error loading book: {exc}"
    return (
        f"Indexed '{info['title']}': {info['pages_total']} pages "
        f"({info['text_pages']} with searchable text, {info['scanned_pages']} image/scanned)."
    )


@mcp.tool
def book_toc(book: str) -> str:
    """Quickly retrieve the Table of Contents or chapter list with page numbers
    for a loaded book (essential for 1,000+ page textbooks before calling read_book_page)."""
    hits = BookLibrary().find_toc(book)
    if not hits:
        return f"No Table of Contents found for '{book}'. Try search_books with a specific keyword."
    return "\n\n".join(f"[{h['book']} — Page {h['page']}]\n{h['text']}" for h in hits)


@mcp.tool
def search_books(query: str, book: str = "", top_k: int = 5) -> str:
    """Search indexed medical/study books and return matching passages with EXACT
    page numbers. Always cite the book name and page number in your spoken reply."""
    hits = BookLibrary().search(query, book=book, top_k=top_k)
    if not hits:
        return (
            "No matching text found in the indexed books. If the page is a diagram "
            "or scanned image, use explain_book_diagram(book, page, question)."
        )
    return "\n\n".join(
        f"[{h['book']} — Page {h['page']}]\n{h['snippet']}" for h in hits
    )


@mcp.tool
def read_book_page(book: str, page: int) -> str:
    """Read the full text of a specific page number from an indexed book."""
    found = BookLibrary().get_page(book, page)
    if not found:
        return f"Error: page {page} of '{book}' was not found. Call list_books first."
    if not found["text"]:
        return (
            f"[{found['book']} — Page {found['page']}] has no selectable text "
            f"(likely an illustration or scanned page). Call explain_book_diagram."
        )
    return f"[{found['book']} — Page {found['page']} of {found['pages_total']}]\n{found['text'][:4000]}"


@mcp.tool
def explain_book_diagram(book: str, page: int, question: str) -> str:
    """Render a specific PDF book page (figure, anatomy diagram, ECG, table, or
    scanned page) as an image and ask the vision model to explain it, citing the
    exact book name and page number."""
    lib = BookLibrary()
    try:
        png = lib.render_page_png(book, page)
    except Exception as exc:
        return f"Error rendering page {page} of '{book}': {exc}"
    server = os.environ.get("SARVAM_VOICE_SERVER", "http://127.0.0.1:8791")
    try:
        r = httpx.post(
            f"{server}/api/vision",
            content=png,
            headers={
                "X-Voice-Agent": "1",
                "X-Vision-Question": quote(question, safe=""),
                "X-Vision-Citation": quote(f"{book}, Page {page}", safe=""),
                "Content-Type": "image/png",
            },
            timeout=90,
        )
    except httpx.HTTPError as exc:
        return f"Error: could not reach vision endpoint ({type(exc).__name__})."
    if r.status_code != 200:
        return f"Error: vision failed ({r.status_code}): {r.text[:200]}"
    return f"[{book} — Page {page}]\n{r.json().get('answer', '')}"


@mcp.tool
def explain_image_file(image_path: str = "latest", question: str = "Describe and explain this image clearly.") -> str:
    """Inspect and explain an uploaded image, medical diagram, ECG, X-ray, bill, or photo
    using Gemma 4 Vision. Pass 'latest' (default) to automatically inspect the most
    recently uploaded image or file."""
    lib = BookLibrary()
    path_str = (image_path or "").strip()
    path: Path | None = None
    label = ""
    if not path_str or path_str.lower() == "latest":
        latest = lib.latest_upload("image") or lib.latest_upload()
        if not latest:
            return "No image or file has been uploaded yet. Ask the user to tap Upload."
        if latest["kind"] == "book" and Path(latest["path"]).suffix.lower() == ".pdf":
            return explain_book_diagram(latest["book_title"], 1, question)
        path = Path(latest["path"])
        label = latest["filename"]
    else:
        cand = Path(path_str).expanduser()
        if not may_read(cand):
            return NOT_YOURS
        if cand.is_file():
            path = cand
            label = cand.name
        else:
            latest = lib.latest_upload("image") or lib.latest_upload()
            if latest and Path(latest["path"]).is_file():
                path = Path(latest["path"])
                label = latest["filename"]
    if path is None or not path.is_file():
        return f"Error: image file not found: {image_path}"
    ext = path.suffix.lower()
    mime = {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
        ".webp": "image/webp", ".gif": "image/gif",
    }.get(ext, "image/jpeg")
    server = os.environ.get("SARVAM_VOICE_SERVER", "http://127.0.0.1:8791")
    try:
        r = httpx.post(
            f"{server}/api/vision",
            content=path.read_bytes(),
            headers={
                "X-Voice-Agent": "1",
                "X-Vision-Question": quote(question, safe=""),
                "X-Vision-Citation": quote(label, safe=""),
                "Content-Type": mime,
            },
            timeout=90,
        )
    except httpx.HTTPError as exc:
        return f"Error: could not reach vision endpoint ({type(exc).__name__})."
    if r.status_code != 200:
        return f"Error: vision failed ({r.status_code}): {r.text[:200]}"
    return f"[{label}]\n{r.json().get('answer', '')}"


@mcp.tool
def list_uploads(limit: int = 12) -> str:
    """List recently uploaded images, PDFs, notes, and books with their paths."""
    items = BookLibrary().recent_uploads(limit=limit)
    if not items:
        return "No files have been uploaded yet."
    return "\n".join(
        f"- [{u['kind']}] {u['filename']} (path: {u['path']}, added: {u['added_at']})"
        for u in items
    )


@mcp.tool
def explain_multiple_images(question: str = "Compare and explain these uploaded images clearly.",
                            count: int = 4, paths: list[str] | None = None) -> str:
    """Inspect and compare multiple uploaded images/diagrams/photos together in ONE
    Gemma 4 Vision call. Pass `paths` (optional) or leave empty to analyze the
    latest `count` uploaded images."""
    lib = BookLibrary()
    chosen: list[tuple[Path, str]] = []
    if paths:
        for p in paths[:6]:
            cp = Path(p).expanduser()
            if may_read(cp) and cp.is_file():
                chosen.append((cp, cp.name))
    else:
        for u in reversed(lib.recent_uploads(kind="image", limit=max(1, min(int(count), 6)))):
            cp = Path(u["path"])
            if cp.is_file():
                chosen.append((cp, u["filename"]))
    if not chosen:
        return "No uploaded images found. Ask the user to tap Upload and choose one or more images."
    server = os.environ.get("SARVAM_VOICE_SERVER", "http://127.0.0.1:8791")
    payload = {
        "question": question,
        "images": [
            {
                "name": name,
                "mime": "image/png" if p.suffix.lower() == ".png" else "image/jpeg",
                "b64": base64.b64encode(p.read_bytes()).decode("ascii"),
            }
            for p, name in chosen
        ],
    }
    try:
        r = httpx.post(
            f"{server}/api/vision/multi",
            json=payload,
            headers={"X-Voice-Agent": "1"},
            timeout=120,
        )
    except httpx.HTTPError as exc:
        return f"Error: could not reach vision endpoint ({type(exc).__name__})."
    if r.status_code != 200:
        return f"Error: vision failed ({r.status_code}): {r.text[:200]}"
    names = ", ".join(name for _, name in chosen)
    return f"[{names}]\n{r.json().get('answer', '')}"


@mcp.tool
def describe_latest_upload(question: str = "Describe and explain what this uploaded file is.") -> str:
    """Inspect and describe the most recently uploaded file (image, photo, bill, PDF, or
    text book). Call this whenever the user asks 'what is this file', 'describe this',
    or asks about something they just uploaded."""
    lib = BookLibrary()
    latest = lib.latest_upload()
    if not latest:
        books = lib.list_books()
        if not books:
            return "No file has been uploaded yet. Ask the user to tap Upload or Scan."
        b = books[0]
        p1 = lib.get_page(b["title"], 1)
        if p1 and p1["text"]:
            return f"[{b['title']} ({b['pages_total']} pages) — Page 1]\n{p1['text'][:3500]}"
        return explain_book_diagram(b["title"], 1, question)
    if latest["kind"] == "image":
        return explain_image_file(latest["path"], question)
    title = latest["book_title"] or Path(latest["filename"]).stem
    p1 = lib.get_page(title, 1)
    if p1 and p1["text"]:
        p2 = lib.get_page(title, 2)
        extra = f"\n\n[Page 2]\n{p2['text'][:1500]}" if (p2 and p2["text"]) else ""
        return (
            f"Uploaded file: {latest['filename']} ({p1['pages_total']} pages).\n"
            f"[Page 1]\n{p1['text'][:2500]}{extra}"
        )
    # Scanned / image-only PDF: render Page 1 and describe with Gemma 4 Vision!
    return explain_book_diagram(title, 1, question)


if __name__ == "__main__":
    mcp.run(show_banner=False)
