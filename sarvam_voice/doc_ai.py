"""Sarvam Document AI (Extract): read a utility bill photo/PDF, pull out the
amount and due date, speak them back, and wait for user confirmation before
creating a reminder.

Uses POST /doc-ai/v1/job/extract, GET /doc-ai/v1/job/{id}/status, and
GET /doc-ai/v1/job/{id}/results with the `api-subscription-key` header.
"""
from __future__ import annotations

import io
import json
import mimetypes
import time

import httpx

from sarvam_voice.ledger import Ledger, doc_ai_cost

API = "https://api.sarvam.ai/doc-ai/v1"
TERMINAL = {"completed", "partially_completed", "failed", "rejected"}

BILL_SCHEMA = {
    "type": "object",
    "properties": {
        "biller_name": {"type": "string", "description": "Name of the utility or biller"},
        "bill_type": {"type": "string", "description": "Kind of bill, e.g. electricity, water, internet, phone"},
        "amount_inr": {"type": "number", "description": "Total amount payable in INR"},
        "due_date": {"type": "string", "description": "Payment due date as YYYY-MM-DD"},
        "account_number": {"type": "string", "description": "Consumer or account number if shown"},
    },
}


class DocAIError(RuntimeError):
    pass


def _guess_mime(filename: str) -> str:
    mime, _ = mimetypes.guess_type(filename)
    return mime or "image/png"


class BillExtractor:
    def __init__(self, api_key: str, ledger: Ledger,
                 client: httpx.Client | None = None,
                 poll_interval: float = 2.0, timeout_s: float = 90.0):
        self._headers = {"api-subscription-key": api_key}
        self.ledger = ledger
        self.client = client or httpx.Client(timeout=60)
        self.poll_interval = poll_interval
        self.timeout_s = timeout_s

    def _check_status(self, response: httpx.Response, step: str) -> dict:
        if response.status_code not in (200, 201, 202):
            raise DocAIError(
                f"Sarvam Document AI {step} returned {response.status_code}: "
                f"{response.text[:200]}")
        return response.json()

    def extract(self, data: bytes, filename: str = "bill.png",
                language: str = "en-IN") -> dict:
        """Submit an Extract job for one bill image/PDF and return extracted fields."""
        if not data:
            raise DocAIError("The bill file is empty.")
        self.ledger.check(doc_ai_cost(1))
        mime = _guess_mime(filename)
        try:
            start = self.client.post(
                f"{API}/job/extract",
                headers=self._headers,
                files={"file": (filename, data, mime)},
                data={
                    "schema": json.dumps(BILL_SCHEMA),
                    "language": language,
                    "output_format": "json",
                },
            )
            job = self._check_status(start, "submit")
            job_id = job["job_id"]
            deadline = time.monotonic() + self.timeout_s
            status = job.get("status", "pending")
            pages = 1
            while status not in TERMINAL:
                if time.monotonic() > deadline:
                    raise DocAIError(f"Document AI job {job_id} timed out.")
                time.sleep(self.poll_interval)
                st_resp = self.client.get(
                    f"{API}/job/{job_id}/status", headers=self._headers)
                st = self._check_status(st_resp, "status")
                status = st.get("status", "")
                usage = st.get("usage") or {}
                pages = int(usage.get("pages_processed") or usage.get("pages_total") or 1)
            if status not in ("completed", "partially_completed"):
                raise DocAIError(f"Document AI job {job_id} ended with status {status}.")
            res_resp = self.client.get(
                f"{API}/job/{job_id}/results", headers=self._headers)
            body = self._check_status(res_resp, "results")
        except httpx.HTTPError as exc:
            raise DocAIError(f"Could not reach Sarvam Document AI ({type(exc).__name__}).") from exc

        self.ledger.record("Document AI (Extract)", f"{pages} page(s)", doc_ai_cost(pages))
        raw = body.get("result") if isinstance(body.get("result"), dict) else body
        return {
            "job_id": job_id,
            "biller_name": raw.get("biller_name"),
            "bill_type": raw.get("bill_type") or "bill",
            "amount_inr": raw.get("amount_inr"),
            "due_date": raw.get("due_date"),
            "account_number": raw.get("account_number"),
        }


def format_bill_confirmation(bill: dict, language: str = "en-IN") -> tuple[str, dict | None]:
    """Build a short spoken confirmation and a suggested reminder (NOT saved yet)."""
    biller = bill.get("biller_name") or bill.get("bill_type") or "your bill"
    amount = bill.get("amount_inr")
    due = bill.get("due_date")
    amt_str = (f"{int(amount)}" if isinstance(amount, (int, float)) and float(amount).is_integer()
               else f"{amount}") if amount is not None else "unknown amount"

    if language == "hi-IN":
        if due:
            text = (f"{biller} का बिल {amt_str} रुपये का है, जिसकी आख़िरी तारीख {due} है। "
                    f"क्या मैं इसके लिए रिमाइंडर सेट कर दूँ?")
        else:
            text = f"{biller} का बिल {amt_str} रुपये का है, लेकिन आख़िरी तारीख नहीं मिली।"
        rem_text = f"{biller} का {amt_str} रुपये का बिल भरना"
    else:
        if due:
            text = (f"Your {biller} bill is {amt_str} rupees, due on {due}. "
                    f"Should I set a reminder for it?")
        else:
            text = f"Your {biller} bill is {amt_str} rupees, but I could not find a due date."
        rem_text = f"Pay {biller} bill of Rs {amt_str}"

    suggested = {"text": rem_text, "when": f"{due} 09:00"} if due else None
    return text, suggested


def make_sample_bill_png(biller: str = "Kaveri Vidyut Nigam (Sample)",
                         amount: str = "Rs. 1,485.00",
                         due_date: str = "2026-12-30",
                         account: str = "SAMPLE-9901") -> bytes:
    """Create a made-up electricity bill PNG for testing (never a real bill)."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (900, 600), "white")
    draw = ImageDraw.Draw(img)
    try:
        title_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 34)
        body_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
    except OSError:
        title_font = ImageFont.load_default(size=32)
        body_font = ImageFont.load_default(size=22)

    draw.rectangle([30, 30, 870, 570], outline="#222222", width=3)
    draw.text((60, 55), biller, fill="#111111", font=title_font)
    draw.text((60, 105), "ELECTRICITY BILL (MADE-UP SAMPLE FOR TESTING)", fill="#444444", font=body_font)
    draw.line([(50, 150), (850, 150)], fill="#888888", width=2)

    rows = [
        ("Consumer Name:", "Asha Sharma (Sample)"),
        ("Account Number:", account),
        ("Bill Type:", "Electricity Bill"),
        ("Billing Period:", "2026-11-20 to 2026-12-19"),
        ("Total Amount Payable:", amount),
        ("Payment Due Date:", due_date),
    ]
    y = 185
    for label, val in rows:
        draw.text((60, y), label, fill="#333333", font=body_font)
        draw.text((380, y), val, fill="#000000", font=body_font)
        y += 55

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
