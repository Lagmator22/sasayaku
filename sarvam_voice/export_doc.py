"""Zero-dependency export engine for Markdown (.md), Word (.docx), and PDF (.pdf).

Produces clean, Unicode/Indic-safe documents for transcripts, drafts, and Vault
chats using only Python stdlib + Pillow (already bundled for image processing).
"""
from __future__ import annotations

import io
import os
import platform
import re
import textwrap
import zipfile
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

from sarvam_voice.ledger import IST


def safe_slug(title: str, fallback: str = "sasayaku-export") -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", (title or "").strip()).strip("-._")
    return (slug[:64] or fallback).lower()


def build_markdown(title: str, subtitle: str = "", sections: list[dict] | None = None,
                   body: str = "") -> str:
    stamp = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
    lines = [f"# {title or 'Sasayaku Export'}", ""]
    meta = [p for p in [subtitle.strip(), f"Exported {stamp}"] if p]
    if meta:
        lines.append(f"_{' · '.join(meta)}_")
        lines.append("")
        lines.append("---")
        lines.append("")
    if sections:
        for sec in sections:
            role = (sec.get("role") or sec.get("heading") or "").strip()
            ts = (sec.get("time") or "").strip()
            text = (sec.get("text") or "").strip()
            if not text:
                continue
            hdr = f"### {role}" + (f" ({ts})" if ts else "") if role else ""
            if hdr:
                lines.append(hdr)
            lines.append(text)
            lines.append("")
    elif body.strip():
        lines.append(body.strip())
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def build_docx(title: str, subtitle: str = "", sections: list[dict] | None = None,
               body: str = "") -> bytes:
    """Create a valid, styled OOXML .docx archive using stdlib zipfile (full UTF-8)."""
    stamp = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
    meta = " · ".join(p for p in [subtitle.strip(), f"Exported {stamp}"] if p)

    paras: list[str] = []

    def _p(text: str, *, bold: bool = False, italic: bool = False, size_hp: int = 22,
           color: str = "1F2937", space_before: int = 0, space_after: int = 120,
           border_bottom: bool = False) -> str:
        ppr_parts = [f'<w:spacing w:before="{space_before}" w:after="{space_after}"/>']
        if border_bottom:
            ppr_parts.append('<w:pBdr><w:bottom w:val="single" w:sz="6" w:space="6" w:color="D1D5DB"/></w:pBdr>')
        rpr_parts = [
            '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Nirmala UI"/>',
            f'<w:sz w:val="{size_hp}"/><w:szCs w:val="{size_hp}"/>',
            f'<w:color w:val="{color}"/>',
        ]
        if bold:
            rpr_parts.append("<w:b/>")
        if italic:
            rpr_parts.append("<w:i/>")
        # Preserve multi-line breaks within a paragraph
        runs = []
        raw_lines = (text or "").splitlines() or [""]
        for idx, ln in enumerate(raw_lines):
            if idx > 0:
                runs.append("<w:r><w:br/></w:r>")
            runs.append(
                f'<w:r><w:rPr>{"".join(rpr_parts)}</w:rPr>'
                f'<w:t xml:space="preserve">{xml_escape(ln)}</w:t></w:r>'
            )
        return f'<w:p><w:pPr>{"".join(ppr_parts)}</w:pPr>{"".join(runs)}</w:p>'

    paras.append(_p(title or "Sasayaku Export", bold=True, size_hp=36, color="111827", space_after=60))
    if meta:
        paras.append(_p(meta, italic=True, size_hp=18, color="6B7280", space_after=200, border_bottom=True))

    if sections:
        for sec in sections:
            role = (sec.get("role") or sec.get("heading") or "").strip()
            ts = (sec.get("time") or "").strip()
            text = (sec.get("text") or "").strip()
            if not text:
                continue
            if role:
                is_user = role.lower() in ("you", "user")
                hdr = role + (f"  ·  {ts}" if ts else "")
                paras.append(_p(
                    hdr, bold=True, size_hp=20,
                    color="B91C1C" if is_user else "1D4ED8",
                    space_before=160, space_after=40,
                ))
            paras.append(_p(text, size_hp=22, color="111827", space_after=140))
    elif body.strip():
        for block in body.strip().split("\n\n"):
            paras.append(_p(block.strip(), size_hp=22, color="111827", space_after=140))

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f'<w:body>{"".join(paras)}'
        '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440"/></w:sectPr>'
        "</w:body></w:document>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("word/document.xml", document_xml)
    return buf.getvalue()


def _pick_font(size: int, bold: bool = False):
    """Pick the best Unicode/Indic-capable TrueType font on macOS, Windows, or Linux."""
    from PIL import ImageFont

    sys_name = platform.system()
    candidates: list[str] = []
    if sys_name == "Windows":
        win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        names = (["NirmalaB.ttf", "segoeuib.ttf", "arialbd.ttf", "Nirmala.ttf", "segoeui.ttf", "arial.ttf"]
                 if bold else
                 ["Nirmala.ttf", "segoeui.ttf", "arial.ttf", "calibri.ttf"])
        candidates.extend(str(win_fonts / n) for n in names)
    elif sys_name == "Darwin":
        names = (
            [
                "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
                "/System/Library/Fonts/SFNS.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/Library/Fonts/Arial Unicode.ttf",
            ]
            if not bold else
            [
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
            ]
        )
        candidates.extend(names)
    else:
        candidates.extend([
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ])

    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def build_pdf(title: str, subtitle: str = "", sections: list[dict] | None = None,
              body: str = "") -> bytes:
    """Render a crisp, multi-page Unicode/Indic-safe PDF using Pillow."""
    from PIL import Image, ImageDraw

    W, H = 1240, 1754  # A4 at 150 DPI
    MX, MY = 100, 100
    MAX_W = W - 2 * MX

    f_title = _pick_font(42, bold=True)
    f_meta = _pick_font(22, bold=False)
    f_role = _pick_font(24, bold=True)
    f_body = _pick_font(25, bold=False)
    f_foot = _pick_font(18, bold=False)

    stamp = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
    meta = " · ".join(p for p in [subtitle.strip(), f"Exported {stamp}"] if p)

    pages: list[Image.Image] = []

    def _new_page() -> tuple[Image.Image, ImageDraw.ImageDraw, int]:
        im = Image.new("RGB", (W, H), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        pages.append(im)
        return im, dr, MY

    def _wrap(draw: ImageDraw.ImageDraw, txt: str, font) -> list[str]:
        out: list[str] = []
        for raw_ln in (txt or "").splitlines() or [""]:
            if not raw_ln.strip():
                out.append("")
                continue
            words = raw_ln.split(" ")
            cur = ""
            for w in words:
                cand = f"{cur} {w}".strip() if cur else w
                try:
                    width = draw.textlength(cand, font=font)
                except Exception:
                    width = len(cand) * 14
                if width <= MAX_W:
                    cur = cand
                else:
                    if cur:
                        out.append(cur)
                    # Break very long single tokens safely
                    if len(w) > 55:
                        parts = textwrap.wrap(w, width=52)
                        out.extend(parts[:-1])
                        cur = parts[-1] if parts else ""
                    else:
                        cur = w
            if cur:
                out.append(cur)
        return out

    img, draw, y = _new_page()

    # Header
    for ln in _wrap(draw, title or "Sasayaku Export", f_title):
        draw.text((MX, y), ln, fill=(17, 24, 39), font=f_title)
        y += 52
    if meta:
        draw.text((MX, y), meta, fill=(107, 114, 128), font=f_meta)
        y += 38
    draw.line([(MX, y), (W - MX, y)], fill=(209, 213, 219), width=2)
    y += 30

    blocks: list[tuple[str, str, bool]] = []
    if sections:
        for sec in sections:
            role = (sec.get("role") or sec.get("heading") or "").strip()
            ts = (sec.get("time") or "").strip()
            txt = (sec.get("text") or "").strip()
            if not txt:
                continue
            hdr = role + (f"  ·  {ts}" if ts else "") if role else ""
            blocks.append((hdr, txt, role.lower() in ("you", "user")))
    elif body.strip():
        blocks.append(("", body.strip(), False))

    for hdr, txt, is_user in blocks:
        lines = _wrap(draw, txt, f_body)
        needed = (38 if hdr else 0) + min(len(lines), 3) * 34 + 28
        if y + needed > H - MY - 40:
            img, draw, y = _new_page()
        if hdr:
            draw.text((MX, y), hdr, fill=(185, 28, 28) if is_user else (29, 78, 216), font=f_role)
            y += 36
        for ln in lines:
            if y + 36 > H - MY - 40:
                img, draw, y = _new_page()
            draw.text((MX, y), ln, fill=(31, 41, 55), font=f_body)
            y += 34
        y += 22

    # Page numbers
    total = len(pages)
    for idx, pimg in enumerate(pages, 1):
        pdraw = ImageDraw.Draw(pimg)
        pdraw.text((MX, H - 62), f"Sasayaku  ·  Page {idx} of {total}", fill=(156, 163, 175), font=f_foot)

    buf = io.BytesIO()
    if len(pages) == 1:
        pages[0].save(buf, format="PDF", resolution=150.0)
    else:
        pages[0].save(buf, format="PDF", resolution=150.0, save_all=True, append_images=pages[1:])
    return buf.getvalue()


def export_document(fmt: str, title: str, subtitle: str = "",
                    sections: list[dict] | None = None,
                    body: str = "") -> tuple[bytes, str, str]:
    """Return (bytes, mime_type, extension) for 'md', 'docx', or 'pdf'."""
    f = (fmt or "md").strip().lower().lstrip(".")
    if f == "docx":
        return (
            build_docx(title, subtitle=subtitle, sections=sections, body=body),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "docx",
        )
    if f == "pdf":
        return (
            build_pdf(title, subtitle=subtitle, sections=sections, body=body),
            "application/pdf",
            "pdf",
        )
    md = build_markdown(title, subtitle=subtitle, sections=sections, body=body)
    return md.encode("utf-8"), "text/markdown; charset=utf-8", "md"
